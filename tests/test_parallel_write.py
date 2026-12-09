from __future__ import annotations

import warnings

import dask
import dask.array as da
import numpy as np
import pandas as pd
import pytest
import zarr

import zarrsmith.microscope_manager as mm
from zarrsmith.cli.zarrsmith import convert_batch
from zarrsmith.utils import block_writer, ngff
from zarrsmith.utils.ngff import ZarrWriteConfig, _resolve_num_workers


def _manager(shape=(1, 2, 8, 128, 128), chunks=(1, 1, 2, 32, 32), source=None):
    data = np.arange(np.prod(shape), dtype="uint16").reshape(shape)
    arr = da.from_array(data, chunks=chunks) if source is None else source(data, chunks)
    metadata = {
        "axes": "tczyx",
        "scales": [(1.0, 1.0, 1.0)],
        "units": ("micrometer",) * 3,
        "time_increment": 1.0,
        "time_increment_unit": "second",
    }
    return mm.ArrayManager(arr, metadata, chunks=chunks), data


# --- worker resolution ---

def test_default_workers_is_fraction_of_cores_capped(monkeypatch):
    monkeypatch.setattr(ngff.os, "cpu_count", lambda: 24)
    assert _resolve_num_workers(ZarrWriteConfig()) == 8
    monkeypatch.setattr(ngff.os, "cpu_count", lambda: 4)
    assert _resolve_num_workers(ZarrWriteConfig()) == 2
    monkeypatch.setattr(ngff.os, "cpu_count", lambda: 1)
    assert _resolve_num_workers(ZarrWriteConfig()) == 1


def test_explicit_workers_and_validation():
    assert _resolve_num_workers(ZarrWriteConfig(num_workers=3)) == 3
    with pytest.raises(ValueError):
        _resolve_num_workers(ZarrWriteConfig(num_workers=0))


def test_threads_limited_by_task_block_memory(tmp_path, monkeypatch):
    """The engine, not the thread count, fits the work to memory: with room for two task blocks
    (each held twice, assembled and encoded) only two threads write, whatever num_workers asks."""
    monkeypatch.setattr(ngff, "_available_memory_mb", lambda: 8.0)  # budget 4 MB: 2 MB for threads
    target = zarr.create_array(str(tmp_path / "a.zarr"), shape=(8, 256, 256), chunks=(1, 256, 256),
                               dtype="uint16")  # task block: 1 x 256 x 256 x 2 bytes = 128 kB ...
    seen = []
    real_store = da.store

    def store_spy(source, where, **kwargs):
        seen.append(kwargs.get("num_workers"))
        return real_store(source, where, **kwargs)

    monkeypatch.setattr(block_writer.da, "store", store_spy)
    block_writer.write_slabs(target, da.ones((8, 256, 256), dtype="uint16", chunks=(1, 256, 256)),
                             block=(4, 256, 256), num_workers=8)  # ... grouped by 4: 512 kB
    assert seen and max(seen) <= 2
    assert (target[:] == 1).all()


# --- correctness ---

@pytest.mark.parametrize("zarr_format,ngff_version", [(3, "0.5"), (2, "0.4")])
def test_unsharded_parallel_write_roundtrip(tmp_path, zarr_format, ngff_version):
    mgr, data = _manager()
    out = tmp_path / "o.zarr"
    mgr.build_pyramid(num_levels=3, downscale_factor=(1, 2, 2))
    mgr.to_zarr(str(out), zarr_format=zarr_format, ngff_version=ngff_version,
                num_workers=4, drop_singleton=False)
    root = zarr.open_group(str(out), mode="r")
    assert np.array_equal(root["0"][:], data)
    assert root["1"].shape == (1, 2, 8, 64, 64)
    assert root["2"].shape == (1, 2, 8, 32, 32)


def test_sharded_parallel_write_is_correct_with_many_chunks_per_shard(tmp_path):
    mgr, data = _manager()
    out = tmp_path / "s.zarr"
    mgr.build_pyramid(num_levels=3, downscale_factor=(1, 2, 2))
    # 4x4 chunks per shard in y/x, so dask chunks != shards before alignment.
    mgr.to_zarr(str(out), zarr_format=3, ngff_version="0.5", drop_singleton=False,
                shards=(1, 1, 2, 64, 64), num_workers=8)
    root = zarr.open_group(str(out), mode="r")
    assert root["0"].shards == (1, 1, 2, 64, 64)
    assert root["0"].chunks == (1, 1, 2, 32, 32)
    assert np.array_equal(root["0"][:], data)


def test_sharded_write_does_not_use_a_lock(tmp_path, monkeypatch):
    """compute=False: the dask store tasks write whole shards, without a lock."""
    mgr, _ = _manager()
    locks = []
    real_store = da.store

    def spy(*a, **k):
        locks.append(k.get("lock"))
        return real_store(*a, **k)

    monkeypatch.setattr(ngff.da, "store", spy)
    tasks = mgr.to_zarr(str(tmp_path / "n.zarr"), zarr_format=3, ngff_version="0.5",
                        shards=(1, 1, 2, 64, 64), drop_singleton=False, compute=False)
    dask.compute(*tasks)
    assert locks and all(lock is False for lock in locks)


@pytest.mark.parametrize("budget_mb", [None, 0.3])
@pytest.mark.parametrize("zarr_format,ngff_version,shards", [(3, "0.5", (1, 1, 2, 64, 64)), (2, "0.4", None)])
def test_writes_are_whole_blocks(tmp_path, monkeypatch, zarr_format, ngff_version, shards, budget_mb):
    """Every write stores one whole shard (or whole chunks), so no two threads write the same
    file, whatever the slab size the memory allows."""
    if budget_mb is not None:  # slabs of a few blocks
        monkeypatch.setattr(ngff, "_available_memory_mb", lambda: budget_mb)
    mgr, data = _manager(shape=(1, 2, 8, 200, 136))  # sizes that are not multiples of the blocks
    writes = []
    real = block_writer.write_task_block

    def spy(target, region, values):
        writes.append((target.path, region, tuple(target.shards or target.chunks), target.shape))
        return real(target, region, values)

    monkeypatch.setattr(block_writer, "write_task_block", spy)
    out = tmp_path / "w.zarr"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # a block over the tiny budget
        mgr.to_zarr(str(out), zarr_format=zarr_format, ngff_version=ngff_version, drop_singleton=False,
                    shards=shards, num_workers=4, progress=False)
    assert writes
    for _, region, block, shape in writes:
        for r, b, n in zip(region, block, shape):
            assert r.start % b == 0 and (r.stop % b == 0 or r.stop == n)
    level0 = [w for w in writes if w[0].endswith("0")]
    covered = sum(int(np.prod([r.stop - r.start for r in w[1]])) for w in level0)
    assert covered == data.size  # every voxel of level 0 written exactly once
    np.testing.assert_array_equal(zarr.open_group(str(out), mode="r")["0"][:], data)


def test_pyramid_write_reads_source_once(tmp_path):
    reads = []

    def counting_source(data, chunks):
        def load(block_info=None):
            loc = block_info[None]["array-location"]
            reads.append(tuple(map(tuple, loc)))
            return data[tuple(slice(a, b) for a, b in loc)]

        return da.map_blocks(load, chunks=da.from_array(data, chunks=chunks).chunks,
                             dtype=data.dtype, meta=np.empty((0,) * data.ndim, data.dtype))

    mgr, _ = _manager(source=counting_source)
    total_blocks = int(np.prod(mgr.data[0].numblocks))
    mgr.build_pyramid(num_levels=3, downscale_factor=(1, 2, 2))
    reads.clear()
    mgr.to_zarr(str(tmp_path / "r.zarr"), zarr_format=3, ngff_version="0.5",
                drop_singleton=False)
    # Each source block is read once, not once per pyramid level.
    assert len(reads) == total_blocks


def _counting_source(reads):
    def source(data, chunks):
        def load(block_info=None):
            loc = block_info[None]["array-location"]
            reads.append(tuple(map(tuple, loc)))
            return data[tuple(slice(a, b) for a, b in loc)]

        return da.map_blocks(load, chunks=da.from_array(data, chunks=chunks).chunks,
                             dtype=data.dtype, meta=np.empty((0,) * data.ndim, data.dtype))

    return source


def test_misaligned_source_is_read_once_when_it_fits(tmp_path):
    """Source chunks that straddle the shards are read once: the level fits in one slab."""
    reads = []
    mgr, data = _manager(shape=(1, 2, 9, 130, 120), chunks=(1, 1, 3, 48, 40), source=_counting_source(reads))
    n_chunks = int(np.prod(mgr.data[0].numblocks))
    out = tmp_path / "m.zarr"
    mgr.to_zarr(str(out), zarr_format=3, ngff_version="0.5", chunks=(1, 1, 2, 32, 32),
                shards=(1, 1, 4, 64, 64), drop_singleton=False, progress=False)
    assert len(reads) == n_chunks
    np.testing.assert_array_equal(zarr.open_group(str(out), mode="r")["0"][:], data)


def test_slabs_follow_the_free_memory(tmp_path, monkeypatch):
    """With little memory the level is cut into slabs of whole shards, outer axes first:
    only the source chunks on the slab borders are read again, and the data are the same."""
    reads = []
    mgr, data = _manager(shape=(1, 2, 8, 128, 128), chunks=(1, 1, 3, 128, 128), source=_counting_source(reads))
    n_chunks = int(np.prod(mgr.data[0].numblocks))
    slabs = []
    real_store = ngff.da.store
    monkeypatch.setattr(ngff.da, "store", lambda src, dst, **k: slabs.append(dst.shape) or real_store(src, dst, **k))
    # 1.5 MB of budget (32 KB per plane): the first slab (half of it) must cut a channel along z.
    monkeypatch.setattr(ngff, "_available_memory_mb", lambda: 3.0)
    out = tmp_path / "f.zarr"
    mgr.to_zarr(str(out), zarr_format=3, ngff_version="0.5", chunks=(1, 1, 2, 64, 64),
                shards=(1, 1, 2, 128, 128), drop_singleton=False, progress=False, num_workers=4)
    assert len(slabs) > 1
    assert all(s[-2:] == (128, 128) for s in slabs)  # cut along c and z only
    assert n_chunks < len(reads) < 2 * n_chunks
    np.testing.assert_array_equal(zarr.open_group(str(out), mode="r")["0"][:], data)


@pytest.mark.parametrize("version", [1, 2])
def test_free_memory_respects_the_cgroup_limit(tmp_path, monkeypatch, version):
    """Under a Slurm job (or a container) the memory left under its limit counts, not the machine's."""
    gib = 1024**3
    if version == 2:
        (tmp_path / "proc").write_text("0::/system.slice/slurm/job_1/step_0\n")
        job = tmp_path / "cg" / "system.slice" / "slurm" / "job_1"
        names = ("memory.max", "memory.current", "inactive_file")
    else:
        (tmp_path / "proc").write_text("5:cpu,cpuacct:/slurm/uid_1/job_1\n4:memory:/slurm/uid_1/job_1/step_0\n")
        job = tmp_path / "cg" / "memory" / "slurm" / "uid_1" / "job_1"
        names = ("memory.limit_in_bytes", "memory.usage_in_bytes", "total_inactive_file")
    step = job / "step_0"
    step.mkdir(parents=True)
    (step / names[0]).write_text("max\n" if version == 2 else f"{1 << 62}\n")  # the step: no limit
    (step / names[1]).write_text(f"{3 * gib}\n")
    (job / names[0]).write_text(f"{8 * gib}\n")  # the job: --mem=8G, 4 GiB used, 1 GiB of it cache
    (job / names[1]).write_text(f"{4 * gib}\n")
    (job / "memory.stat").write_text(f"anon {3 * gib}\n{names[2]} {gib}\n")
    monkeypatch.setattr(ngff, "_PROC_CGROUP", str(tmp_path / "proc"))
    monkeypatch.setattr(ngff, "_CGROUP_ROOT", str(tmp_path / "cg"))
    assert ngff._cgroup_available_bytes() == 5 * gib
    assert ngff._available_memory_mb() <= 5 * 1024


def test_free_memory_without_cgroup_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(ngff, "_PROC_CGROUP", str(tmp_path / "missing"))
    assert ngff._cgroup_available_bytes() is None
    assert ngff._available_memory_mb() > 0


def test_slab_that_runs_out_of_memory_is_halved(tmp_path, monkeypatch):
    mgr, data = _manager()
    real_store = ngff.da.store
    sizes = []

    def store(src, dst, **k):
        sizes.append(int(np.prod(dst.shape)))
        if sizes[-1] > data.size // 4:
            raise MemoryError
        return real_store(src, dst, **k)

    monkeypatch.setattr(ngff.da, "store", store)
    out = tmp_path / "h.zarr"
    mgr.to_zarr(str(out), zarr_format=3, ngff_version="0.5", shards=(1, 1, 2, 64, 64),
                drop_singleton=False, progress=False)
    assert sizes[0] > data.size // 4 and sizes[-1] <= data.size // 4
    np.testing.assert_array_equal(zarr.open_group(str(out), mode="r")["0"][:], data)


@pytest.mark.parametrize("zarr_format,ngff_version,method",
                         [(3, "0.5", "mean"), (2, "0.4", "mean"), (3, "0.5", "nearest")])
def test_built_pyramid_is_written_from_level0_on_disk(tmp_path, monkeypatch, zarr_format, ngff_version, method):
    """Levels from build_pyramid: level 0 is written alone, the others are built from it on disk
    (as the fusion does), with the data and metadata of a one-pass write of every level."""
    from zarrsmith.utils import populate_pyramid as pp
    from zarrsmith.utils.pyramid import PYRAMID_FACTORS_KEY

    mgr, _ = _manager(shape=(1, 2, 9, 101, 67), chunks=(1, 1, 4, 32, 32))
    mgr.build_pyramid(num_levels=3, downscale_factor=2, method=method)
    kwargs = dict(zarr_format=zarr_format, ngff_version=ngff_version, drop_singleton=False, progress=False)

    built = []
    real = pp._write_level
    monkeypatch.setattr(pp, "_write_level", lambda src, dst, *a, **k: built.append(dst.path) or real(src, dst, *a, **k))
    mgr.to_zarr(str(tmp_path / "new.zarr"), **kwargs)
    assert built == ["1", "2"]

    built.clear()  # the same levels without the marker: every level written by dask, as before
    mgr.metadata.pop(PYRAMID_FACTORS_KEY)
    mgr.to_zarr(str(tmp_path / "old.zarr"), **kwargs)
    assert built == []

    new, old = (zarr.open_group(str(tmp_path / f"{n}.zarr"), mode="r") for n in ("new", "old"))
    for level in "012":
        assert np.array_equal(new[level][:], old[level][:])
    multiscales = lambda g: (g.attrs.get("ome") or g.attrs.asdict())["multiscales"][0]
    assert multiscales(new) == multiscales(old)


def test_compute_false_returns_tasks_without_writing(tmp_path):
    mgr, data = _manager()
    out = tmp_path / "d.zarr"
    from zarrsmith.utils.to_zarr import to_zarr

    tasks = to_zarr(str(out), mgr.data, mgr.metadata,
                    config=ZarrWriteConfig(compute=False, drop_singleton=False))
    assert len(tasks) == len(mgr.data)
    assert not np.any(zarr.open_group(str(out), mode="r")["0"][:])
    dask.compute(*tasks)
    assert np.array_equal(zarr.open_group(str(out), mode="r")["0"][:], data)


# --- CLI batch ---

def test_batch_csv_num_workers_column(tmp_path):
    mgr, _ = _manager(shape=(1, 2, 4, 64, 64), chunks=(1, 1, 2, 32, 32))
    src = tmp_path / "src.zarr"
    mgr.to_zarr(str(src), zarr_format=3, ngff_version="0.5", drop_singleton=False)
    csv = tmp_path / "b.csv"
    pd.DataFrame([{"input": str(src), "microscope": "zarr", "output": str(tmp_path / "o.zarr"),
                   "chunk_size": "1 1 2 32 32", "num_levels": 1, "num_workers": 2}]).to_csv(csv, index=False)

    class Args:
        input_file = str(csv)

    convert_batch(Args())
    assert zarr.open_group(str(tmp_path / "o.zarr"), mode="r")["0"].shape[-2:] == (64, 64)
