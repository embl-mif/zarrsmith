"""blend="none": every voxel copied from one tile, for label images."""
from __future__ import annotations

import numpy as np
import pytest

from zarrsmith.mosaic_manager import Tile, fuse_tiles
from zarrsmith.mosaic_manager import fusion

# Above 2**24: a float32 round trip would change them.
A, B = 3_000_000_001, 3_000_000_002


def _fused(tmp_path, name, tiles, **kw):
    zm = fuse_tiles(tiles, tmp_path / f"{name}.zarr", progress=False, **kw)
    return zm, zm.data[0].compute()


def _two_tiles():
    """Two label tiles of 24 voxels along x, overlapping by 8 (x 16..24)."""
    a = np.full((4, 16, 24), A, np.uint32)
    b = np.full((4, 16, 24), B, np.uint32)
    return [Tile(a, (0, 0, 0), (1, 1, 1), "nuclei"), Tile(b, (0, 0, 16), (1, 1, 1), "nuclei")]


def test_none_cuts_the_overlap_in_the_middle_and_keeps_the_values(tmp_path):
    _, out = _fused(tmp_path, "cut", _two_tiles(), blend="none")
    assert out.dtype == np.uint32
    labels = out  # the single channel is dropped: zyx
    assert labels.shape == (4, 16, 40)
    assert (labels[..., :20] == A).all()  # overlap 16..24: middle at 20
    assert (labels[..., 20:] == B).all()


def test_none_is_independent_of_the_regions(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    tiles = [Tile(rng.integers(1, 2**31, size=(6, 40, 40), dtype=np.uint32), (0, 32 * iy, 32 * ix),
                  (1, 1, 1), "nuclei") for iy in range(2) for ix in range(2)]
    kw = dict(blend="none", chunks=(1, 6, 16, 16))
    _, whole = _fused(tmp_path, "whole", tiles, **kw)
    monkeypatch.setattr(fusion, "_REGION_3D", (16, 16))
    monkeypatch.setattr(fusion, "_REGION_VOXELS", 16 * 16 * 2)
    _, small = _fused(tmp_path, "small", tiles, **kw)
    np.testing.assert_array_equal(whole, small)
    # every voxel comes from one tile, unchanged
    assert np.isin(whole, np.concatenate([t.data.ravel() for t in tiles])).all()


def test_none_downsamples_by_sampling_not_averaging(tmp_path):
    rng = np.random.default_rng(1)
    data = rng.integers(1, 1000, size=(4, 32, 32), dtype=np.uint32)
    _, out = _fused(tmp_path, "ds", [Tile(data, (0, 0, 0), (1, 1, 1), "nuclei")], blend="none", ds=(1, 2, 2))
    np.testing.assert_array_equal(out, data[:, ::2, ::2])


def test_fused_labels_are_written_as_a_label_image(tmp_path):
    zm, out = _fused(tmp_path, "labels", _two_tiles(), blend="none", data_type="label", levels=2)
    assert zm.metadata["data_type"] == "label"
    assert fusion.display_windows(tmp_path / "labels.zarr") == []
    coarse = np.unique(zm.data[1].compute())
    assert set(coarse) <= {A, B}


def test_labels_refuse_blending_and_float_dtypes(tmp_path):
    with pytest.raises(ValueError, match="blend='none'"):
        fuse_tiles(_two_tiles(), tmp_path / "a.zarr", blend="sigmoid", data_type="label", progress=False)
    # without a blend, labels get "none": copied, never mixed
    zm = fuse_tiles(_two_tiles(), tmp_path / "c.zarr", data_type="label", progress=False)
    assert zm.metadata["data_type"] == "label"
    with pytest.raises(ValueError, match="integer dtype"):
        fuse_tiles(_two_tiles(), tmp_path / "b.zarr", blend="none", data_type="label",
                   out_dtype="float32", progress=False)


def test_label_channels_are_written_one_at_a_time(tmp_path):
    """Each region holds one channel: write_label_region writes it with ``c``."""
    nuclei = np.full((4, 16, 24), A, np.uint32)
    cells = np.full((4, 16, 24), B, np.uint32)
    tiles = [Tile(nuclei, (0, 0, 0), (1, 1, 1), "nuclei"), Tile(cells, (0, 0, 0), (1, 1, 1), "cells")]
    zm, out = _fused(tmp_path, "channels", tiles, data_type="label")
    assert zm.metadata["data_type"] == "label"
    assert out.shape == (2, 4, 16, 24)
    values = sorted(int(v) for c in range(2) for v in np.unique(out[c]))
    assert values == [A, B]  # one id per channel, each channel whole


def test_output_is_opened_once_not_once_per_region(tmp_path, monkeypatch):
    """Opening the output reads its metadata: a fusion writes thousands of regions, so it is opened
    once per process, and forgotten after the fusion (the output is moved into place next)."""
    monkeypatch.setattr(fusion, "_REGION_3D", (16, 16))
    monkeypatch.setattr(fusion, "_REGION_VOXELS", 16 * 16 * 4)
    regions, opens, writing = [0], [0], [False]
    real_write, real_open = fusion._write_fused_region, fusion.zarr.open_group

    def write(*args, **kwargs):
        regions[0] += 1
        writing[0] = True
        try:
            return real_write(*args, **kwargs)
        finally:
            writing[0] = False

    def open_group(*args, **kwargs):
        if writing[0]:  # opened to write a region
            opens[0] += 1
        return real_open(*args, **kwargs)

    monkeypatch.setattr(fusion, "_write_fused_region", write)
    monkeypatch.setattr(fusion.zarr, "open_group", open_group)
    _, out = _fused(tmp_path, "once", _two_tiles(), blend="none", chunks=(1, 4, 16, 16),
                    shards=(1, 4, 16, 16), workers=1)
    assert regions[0] > 2
    assert opens[0] == 1
    assert not fusion._OPEN_OUTPUTS
    assert (out[..., :20] == A).all() and (out[..., 20:] == B).all()


class _PicklableArray(np.ndarray):
    """Tile data the fusion may send to worker processes (as Luxendo and Opera tiles are)."""
    picklable = True


@pytest.mark.parametrize("error, falls_back", [("unavailable", True), ("died", False)])
def test_threads_take_over_only_when_workers_cannot_start(tmp_path, monkeypatch, error, falls_back):
    """Workers that cannot be started: threads fuse instead. A worker that dies while fusing (most
    often out of memory): the fusion stops, as threads would redo every region and likely fail too."""
    from zarrsmith.utils import block_writer

    tiles = [Tile(t.data.view(_PicklableArray), t.origin, t.voxel_size, t.channel) for t in _two_tiles()]
    real, executors = fusion._fuse_level0, []
    raised = block_writer.WorkersUnavailable if error == "unavailable" else block_writer.WorkerProcessDied

    def fuse(*args, executor, **kwargs):
        executors.append(executor)
        if executor == "process":
            raise raised("worker trouble")
        return real(*args, executor=executor, **kwargs)

    monkeypatch.setattr(fusion, "_fuse_level0", fuse)
    if falls_back:
        _, out = _fused(tmp_path, "fallback", tiles, blend="none", workers=2)
        assert executors == ["process", "thread"]
        assert (out[..., :20] == A).all()
    else:
        with pytest.raises(block_writer.WorkerProcessDied):
            _fused(tmp_path, "died", tiles, blend="none", workers=2)
        assert executors == ["process"]
