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
    real = block_writer.write_block

    def spy(target, region, values):
        writes.append(region)
        return real(target, region, values)

    monkeypatch.setattr(block_writer, "write_block", spy)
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


def test_tasks_in_flight_follow_the_memory_budget(monkeypatch):
    monkeypatch.setattr(ngff, "_available_memory_mb", lambda: 4.0)  # budget 2 MB: two 1 MB tasks
    running, most, lock = [0], [0], threading.Lock()

    def task(i):
        with lock:
            running[0] += 1
            most[0] = max(most[0], running[0])
        time.sleep(0.02)
        with lock:
            running[0] -= 1
        return i

    done = []
    run_tasks(range(12), task, task_bytes=1024**2, workers=8, on_result=lambda t, r: done.append(r))
    assert sorted(done) == list(range(12))
    assert most[0] == 2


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
