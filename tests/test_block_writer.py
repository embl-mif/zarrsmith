"""The write engine every writer uses: whole blocks, one memory budget, parallel tasks."""
from __future__ import annotations

import threading
import time
import warnings

import dask.array as da
import numpy as np
import pytest
import zarr

from zarrsmith.cli.__arguments import parse_memory_fraction
from zarrsmith.utils import block_writer, ngff
from zarrsmith.utils.block_writer import blocks_of, count_blocks, halve, run_tasks, write_slabs
from zarrsmith.utils.write_image_region import write_image_region


def _spy_writes(monkeypatch):
    writes = []
    real = block_writer.write_task_block

    def spy(target, region, values):
        writes.append(region)
        return real(target, region, values)

    monkeypatch.setattr(block_writer, "write_task_block", spy)
    return writes


def _in_one_block(region, block):
    return all(r.start // b == (r.stop - 1) // b for r, b in zip(region, block))


def test_grid_of_a_region_off_the_blocks():
    region, block = (slice(3, 21), slice(5, 9)), (8, 4)
    cells = list(blocks_of(region, block))
    assert len(cells) == count_blocks(region, block) == 3 * 2
    assert cells[0] == (slice(3, 8), slice(5, 8)) and cells[-1] == (slice(16, 21), slice(8, 9))
    assert sum((c[0].stop - c[0].start) * (c[1].stop - c[1].start) for c in cells) == 18 * 4
    assert all(_in_one_block(c, block) for c in cells)
    first, second = halve(region, block)  # on a grid line of the outer axis
    assert first == (slice(3, 16), slice(5, 9)) and second == (slice(16, 21), slice(5, 9))
    assert halve((slice(9, 15), slice(5, 8)), block) is None  # inside one block


@pytest.mark.parametrize("kind", ["dask", "numpy", "function"])
@pytest.mark.parametrize("budget_mb", [None, 0.05])
def test_region_off_the_grid_is_written_block_by_block(tmp_path, monkeypatch, kind, budget_mb):
    """Each write holds the part of one block, so no two tasks write one file, whatever the slabs."""
    if budget_mb is not None:
        monkeypatch.setattr(ngff, "_available_memory_mb", lambda: budget_mb)
    target = zarr.create_array(str(tmp_path / "a.zarr"), shape=(10, 100, 90), chunks=(2, 16, 16),
                               shards=(4, 32, 32), dtype="uint16", fill_value=7)
    region = (slice(1, 9), slice(10, 75), slice(3, 88))
    values = np.arange(8 * 65 * 85, dtype="uint16").reshape(8, 65, 85)
    source = {"dask": da.from_array(values, chunks=(3, 20, 25)), "numpy": values,
              "function": lambda part: values[tuple(slice(p.start - r.start, p.stop - r.start)
                                                    for p, r in zip(part, region))]}[kind]
    writes = _spy_writes(monkeypatch)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # a block over the tiny budget
        write_slabs(target, source, region, block=(4, 32, 32), num_workers=4)
    assert writes and all(_in_one_block(w, (4, 32, 32)) for w in writes)
    assert sum(np.prod([r.stop - r.start for r in w]) for w in writes) == values.size
    out = target[:]
    np.testing.assert_array_equal(out[region], values)
    outside = np.ones(out.shape, bool)
    outside[region] = False
    assert (out[outside] == 7).all()


def test_region_writer_writes_a_dask_array_in_slabs(tmp_path, monkeypatch):
    """write_image_region does not compute a dask array whole: under a small budget it is written
    slab by slab, in whole blocks."""
    import zarrsmith.microscope_manager as mm

    shape = (1, 1, 16, 128, 128)
    data = np.random.default_rng(0).integers(0, 1000, shape, dtype=np.uint16)
    writer = mm.ArrayManager(da.zeros(shape, dtype=np.uint16, chunks=(1, 1, 4, 32, 32)), {"axes": "tczyx"})
    writer.to_zarr(str(tmp_path / "o.zarr"), shards=(1, 1, 8, 64, 64), drop_singleton=False, progress=False)
    root = zarr.open_group(str(tmp_path / "o.zarr"), mode="r+")
    monkeypatch.setattr(ngff, "_available_memory_mb", lambda: 1.0)
    writes = _spy_writes(monkeypatch)
    slabs = []
    real_store = da.store

    def store_spy(source, target, **kwargs):
        slabs.append(target.shape)
        return real_store(source, target, **kwargs)

    monkeypatch.setattr(block_writer.da, "store", store_spy)
    write_image_region(root, "r+", da.from_array(data, chunks=(1, 1, 5, 50, 50)), level=0, aligned=True,
                       update_pyramid=False, num_workers=2)
    assert len(slabs) > 1  # several slabs, not one compute of the whole array
    assert all(_in_one_block(w, (1, 1, 8, 64, 64)) for w in writes)
    np.testing.assert_array_equal(root["0"][:], data)


class _HeldByTasks:
    """Stands for PeakMemory: the memory the running tasks hold is ``running[0]`` MB."""

    def __init__(self, running):
        self.running, self.peak = running, 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def current(self):
        self.peak = max(self.peak, self.running[0])
        return self.running[0] * 1024**2

    @property
    def used(self):
        return max(self.peak, self.running[0]) * 1024**2


@pytest.mark.parametrize("total_mb, expected", [(4.0, 2), (8.0, 4)])
def test_tasks_in_flight_follow_the_memory_budget(monkeypatch, total_mb, expected):
    """Half of the memory there was before the tasks: the free memory falls by what the running
    tasks hold (1 MB each), and that is not counted twice (half of 8 MB is four 1 MB tasks)."""
    running, most, lock = [0], [0], threading.Lock()
    monkeypatch.setattr(ngff, "_available_memory_mb", lambda: total_mb - running[0])
    monkeypatch.setattr(block_writer, "PeakMemory", lambda **kw: _HeldByTasks(running))
    monkeypatch.setattr(block_writer, "MEMORY_CHECK_INTERVAL", 0.0)

    def task(i):
        with lock:
            running[0] += 1
            most[0] = max(most[0], running[0])
        time.sleep(0.05)
        with lock:
            running[0] -= 1
        return i

    done = []
    run_tasks(range(12), task, task_bytes=1024**2, workers=8, on_result=lambda t, r: done.append(r))
    assert sorted(done) == list(range(12))
    assert most[0] == expected


def test_worker_processes_start_before_memory_is_measured():
    """Their start-up memory (the interpreter and its imports) is then not taken for the tasks'."""
    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor

    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=2, mp_context=context) as pool:
        block_writer._start_workers(pool, 2)
        assert len(pool._processes) == 2


@pytest.mark.parametrize("cap", ["blocks", "chunks"])
def test_slabs_are_capped_in_tasks(tmp_path, monkeypatch, cap):
    """With memory for the whole region, a slab still holds at most MAX_SLAB_BLOCKS blocks and reads
    at most MAX_SLAB_CHUNKS source chunks, so its dask graph stays small."""
    monkeypatch.setattr(ngff, "_available_memory_mb", lambda: 10.0**6)
    if cap == "blocks":
        monkeypatch.setattr(block_writer, "MAX_SLAB_BLOCKS", 4)
    else:
        monkeypatch.setattr(block_writer, "MAX_SLAB_CHUNKS", 8)
    target = zarr.create_array(str(tmp_path / "a.zarr"), shape=(16, 64, 64), chunks=(4, 16, 16),
                               dtype="uint16")
    values = np.arange(16 * 64 * 64, dtype="uint16").reshape(16, 64, 64)
    source = da.from_array(values, chunks=(1, 64, 64))  # plane by plane
    slabs = []
    real_store = da.store

    def store_spy(data, where, **kwargs):
        slabs.append(where.shape)
        return real_store(data, where, **kwargs)

    monkeypatch.setattr(block_writer.da, "store", store_spy)
    write_slabs(target, source, block=(4, 16, 16), num_workers=2)
    np.testing.assert_array_equal(target[:], values)
    assert len(slabs) > 1
    for shape in slabs:
        if cap == "blocks":
            assert count_blocks(tuple(slice(0, n) for n in shape), (4, 16, 16)) <= 4
        else:
            assert shape[0] <= 8  # one source chunk per plane


def test_task_that_runs_out_of_memory_runs_again_with_fewer(monkeypatch):
    monkeypatch.setattr(ngff, "_available_memory_mb", lambda: 10**6)
    running, lock, failed = [0], threading.Lock(), []

    def task(i):
        with lock:
            running[0] += 1
            crowded = running[0] > 2
        try:
            time.sleep(0.02)
            if crowded and i % 3 == 0:
                failed.append(i)
                raise MemoryError
            return i
        finally:
            with lock:
                running[0] -= 1

    done = []
    run_tasks(range(24), task, task_bytes=1, workers=8, on_result=lambda t, r: done.append(r))
    assert failed and sorted(done) == list(range(24))


def test_task_that_fails_alone_raises(monkeypatch):
    def task(i):
        raise MemoryError

    with pytest.raises(MemoryError):
        run_tasks(range(3), task, task_bytes=1, workers=2)


def test_memory_fraction_setting(monkeypatch):
    monkeypatch.delenv(ngff.MEMORY_FRACTION_ENV, raising=False)
    assert ngff.memory_fraction() == ngff.DEFAULT_MEMORY_FRACTION
    monkeypatch.setattr(ngff, "_available_memory_mb", lambda: 1000.0)
    ngff.set_memory_fraction(0.8)
    try:
        assert ngff.memory_fraction() == 0.8
        assert block_writer.memory_budget() == pytest.approx(800 * 1024**2)
    finally:
        ngff.set_memory_fraction(None)
    assert ngff.memory_fraction() == ngff.DEFAULT_MEMORY_FRACTION
    monkeypatch.setenv(ngff.MEMORY_FRACTION_ENV, "1.5")
    with pytest.raises(ValueError):
        ngff.memory_fraction()
    assert parse_memory_fraction("0.25") == 0.25
    with pytest.raises(Exception):
        parse_memory_fraction("0")


def test_zarr_manager_region_writers_take_threads_and_progress(tmp_path, monkeypatch):
    import zarrsmith.microscope_manager as mm

    shape = (1, 1, 4, 32, 32)
    writer = mm.ArrayManager(da.zeros(shape, dtype=np.uint16, chunks=(1, 1, 4, 16, 16)), {"axes": "tczyx"})
    writer.to_zarr(str(tmp_path / "o.zarr"), drop_singleton=False, progress=False)
    seen = []
    real = block_writer.write_slabs

    def spy(*args, **kwargs):
        seen.append((kwargs.get("num_workers"), kwargs.get("progress")))
        return real(*args, **kwargs)

    monkeypatch.setattr(block_writer, "write_slabs", spy)
    z = mm.ZarrManager(str(tmp_path / "o.zarr"), mode="r+")
    data = np.ones(shape, np.uint16)
    z.write_image_region(data, update_pyramid=False, num_workers=3, progress=True)
    assert seen == [(3, True)]


def test_one_check_for_the_memory_fraction(monkeypatch):
    """The option, the variable and set_memory_fraction reject the same values, naming their source."""
    import argparse

    with pytest.raises(argparse.ArgumentTypeError, match="--memory_fraction"):
        parse_memory_fraction("abc")
    monkeypatch.setenv(ngff.MEMORY_FRACTION_ENV, "0")
    with pytest.raises(ValueError, match=ngff.MEMORY_FRACTION_ENV):
        ngff.memory_fraction()
    with pytest.raises(ValueError, match="memory_fraction"):
        ngff.set_memory_fraction(2)


def test_fallback_budget_whatever_the_fraction(monkeypatch):
    """Without psutil and a cgroup limit the budget is the fallback, whatever the share asked."""
    import builtins

    real_import = builtins.__import__

    def no_psutil(name, *args, **kwargs):
        if name == "psutil":
            raise ImportError
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_psutil)
    monkeypatch.setattr(ngff, "_cgroup_available_bytes", lambda: None)
    for fraction in (0.5, 0.8):
        monkeypatch.setenv(ngff.MEMORY_FRACTION_ENV, str(fraction))
        assert block_writer.memory_budget() == pytest.approx(ngff.FALLBACK_MEMORY_BUDGET_MB * 1024**2)


def _killed_on_three(i):
    """A task of a worker process that is killed (as the kernel kills one out of memory) on task 3."""
    import os
    import signal

    if i == 3:
        os.kill(os.getpid(), signal.SIGKILL)
    time.sleep(0.05)
    return i


def test_worker_killed_while_working_stops_the_run():
    """No MemoryError is raised when a worker is killed: the run stops with what to change, so a
    pipeline can retry it, instead of carrying on or redoing the work elsewhere."""
    import multiprocessing

    with pytest.raises(block_writer.WorkerProcessDied, match="fewer workers"):
        run_tasks(range(6), _killed_on_three, task_bytes=1, workers=2, executor="process",
                  mp_context=multiprocessing.get_context("spawn"))


def test_workers_that_cannot_start_are_told_apart():
    class NoProcesses:
        def submit(self, *args):
            raise RuntimeError("cannot start a process from this interpreter")

    with pytest.raises(block_writer.WorkersUnavailable):
        block_writer._start_workers(NoProcesses(), 2)


@pytest.mark.parametrize("tty, notebook, expected", [(True, False, None), (False, False, 60.0),
                                                    (False, True, None)])
def test_progress_in_log_files_is_written_once_a_minute(monkeypatch, tty, notebook, expected):
    class Stream:
        def isatty(self):
            return tty

    bar_class = type("tqdm", (), {"__module__": "tqdm.notebook" if notebook else "tqdm.std"})
    monkeypatch.setattr(block_writer.sys, "stderr", Stream())
    assert block_writer._log_interval(bar_class) == expected


@pytest.mark.parametrize("value, expected", [("17179869184", 16 * 1024**3), ("16 GB", 16 * 1024**3),
                                             ("512MB", 512 * 1024**2), ("2.5G", int(2.5 * 1024**3)),
                                             ("1 GiB", 1024**3)])
def test_memory_limit_variable(monkeypatch, value, expected):
    monkeypatch.setenv(ngff.MEMORY_LIMIT_ENV, value)
    assert ngff.memory_limit_bytes() == expected


@pytest.mark.parametrize("value", ["abc", "0", "-1GB", "16 PB"])
def test_memory_limit_variable_refuses_what_is_not_a_size(monkeypatch, value):
    monkeypatch.setenv(ngff.MEMORY_LIMIT_ENV, value)
    with pytest.raises(ValueError, match=ngff.MEMORY_LIMIT_ENV):
        ngff.memory_limit_bytes()


def test_memory_limit_bounds_the_budget(monkeypatch):
    """Where nothing enforces a limit, the variable does: the budget keeps within it, less what the
    process already holds, even with far more memory free."""
    monkeypatch.setattr(ngff, "_cgroup_available_bytes", lambda: None)
    monkeypatch.setattr(ngff, "_process_tree_bytes", lambda: 200 * 1024**2)
    monkeypatch.delenv(ngff.MEMORY_FRACTION_ENV, raising=False)
    monkeypatch.setenv(ngff.MEMORY_LIMIT_ENV, "1 GB")
    assert ngff._available_memory_mb() == pytest.approx(1024 - 200)
    assert block_writer.memory_budget() == pytest.approx((1024 - 200) / 2 * 1024**2)
    monkeypatch.delenv(ngff.MEMORY_LIMIT_ENV)
    assert ngff._available_memory_mb() > 1024 - 200  # the machine's free memory again
