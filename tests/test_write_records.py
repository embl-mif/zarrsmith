"""Write records of images written by parallel jobs (``allocate --track_writes``): regions recorded by
ZarrSmith's region writer or by ``record_region``, ``write_status``, and ``zarrsmith pyramid`` refusing
an incomplete level 0. Small images only."""
from __future__ import annotations

import numpy as np
import pytest
import zarr

from zarrsmith.cli.zarrsmith import main
from zarrsmith.microscope_manager import ZarrManager
from zarrsmith.mosaic_manager.fusion import default_jobs_path
from zarrsmith.utils.allocate import allocate_zarr
from zarrsmith.utils.write_records import record_region, records_folder, track_writes, tracking, write_status

FORMATS = [2, 3]


def _allocate(path, zarr_format, *, track=True, size=(3, 4, 40, 50)):
    """A tzyx uint16 image, two levels, write blocks (1, 4, 16, 16): a 3 x 4 grid, cut at the y and x edges."""
    kwargs = {"chunk_size": (1, 4, 16, 16)}
    kwargs["shards"] = (1, 4, 16, 16) if zarr_format == 3 else None
    return allocate_zarr(path, template=None, size=size, axes="tzyx", zarr_format=zarr_format, num_levels=2,
                         dtype="uint16", track_writes=track, **kwargs)


def _blocks(shape=(40, 50), block=16):
    return [(y0, min(y0 + block, shape[0]), x0, min(x0 + block, shape[1]))
            for y0 in range(0, shape[0], block) for x0 in range(0, shape[1], block)]


@pytest.mark.parametrize("zarr_format", FORMATS)
def test_region_writer_records_until_level0_is_complete(tmp_path, zarr_format):
    out = tmp_path / "prob.ome.zarr"
    _allocate(out, zarr_format)
    assert tracking(out)["block"] == [1, 4, 16, 16]
    assert write_status(out) == ["timepoint 0: nothing written", "timepoint 1: nothing written",
                                 "timepoint 2: nothing written"]

    z = ZarrManager(str(out), mode="r+")
    blocks = _blocks()
    for t in range(3):
        for i, (y0, y1, x0, x1) in enumerate(blocks):
            if t == 1 and i == len(blocks) - 1:
                continue  # a tile that failed: the last block, cut by both edges
            tile = np.full((1, 4, y1 - y0, x1 - x0), t + 1, dtype=np.uint16)
            z.write_image_region(tile, t=slice(t, t + 1), y=slice(y0, y1), x=slice(x0, x1))

    missing = write_status(out)
    assert missing == ["timepoint 1: 1 of 12 write blocks missing: z=0:4, y=32:40, x=48:50"]

    y0, y1, x0, x1 = blocks[-1]
    z.write_image_region(np.full((1, 4, y1 - y0, x1 - x0), 2, dtype=np.uint16),
                         t=slice(1, 2), y=slice(y0, y1), x=slice(x0, x1))
    assert write_status(out) == []


@pytest.mark.parametrize("zarr_format", FORMATS)
def test_direct_writers_record_regions_and_retries_replace_them(tmp_path, zarr_format):
    """A writer that writes the zarr array itself (e.g. ilastik) records with record_region: one
    record per region, the same file when the region is written again."""
    out = tmp_path / "prob.ome.zarr"
    root = _allocate(out, zarr_format)
    level0 = root["0"]
    for y0, y1, x0, x1 in _blocks():
        level0[0:3, :, y0:y1, x0:x1] = 7  # every timepoint of the tile at once
        record_region(out, {"t": (0, 3), "y": (y0, y1), "x": (x0, x1)})
    assert write_status(out) == []
    n = len(list(records_folder(out).glob("r*.json")))
    record_region(out, {"t": (0, 3), "y": (0, 16), "x": (0, 16)})  # a retried job
    assert len(list(records_folder(out).glob("r*.json"))) == n == len(_blocks())


def test_untracked_images_record_nothing(tmp_path):
    out = tmp_path / "prob.ome.zarr"
    _allocate(out, 3, track=False)
    assert tracking(out) is None
    assert record_region(out, {"t": 0}) is None
    ZarrManager(str(out), mode="r+").write_image_region(np.ones((1, 4, 16, 16), np.uint16), t=slice(0, 1),
                                                        y=slice(0, 16), x=slice(0, 16))
    assert not records_folder(out).exists()
    with pytest.raises(ValueError, match="not tracked"):
        write_status(out)


def test_only_the_expected_timepoints_must_be_written(tmp_path):
    out = tmp_path / "prob.ome.zarr"
    _allocate(out, 3, track=[1])
    for y0, y1, x0, x1 in _blocks():
        record_region(out, {"t": 1, "y": (y0, y1), "x": (x0, x1)})
    assert write_status(out) == []
    with pytest.raises(ValueError, match="within"):
        track_writes(out, timepoints=[5])


def test_partial_blocks_do_not_count_and_regions_are_checked(tmp_path):
    out = tmp_path / "prob.ome.zarr"
    _allocate(out, 3, track=[0])
    record_region(out, {"t": 0, "y": (0, 8), "x": (0, 50)})  # half a block row: nothing whole
    assert write_status(out) == ["timepoint 0: nothing written"]
    with pytest.raises(ValueError, match="outside"):
        record_region(out, {"y": (30, 41)})
    with pytest.raises(ValueError, match="Unknown axes"):
        record_region(out, {"c": 0})


def test_track_writes_clears_earlier_records(tmp_path):
    out = tmp_path / "prob.ome.zarr"
    _allocate(out, 3, track=[0])
    record_region(out, {"t": 0})
    assert write_status(out) == []
    track_writes(out, timepoints=[0])
    assert write_status(out) == ["timepoint 0: nothing written"]


def test_fusion_and_region_records_share_the_folder(tmp_path):
    out = tmp_path / "fused.ome.zarr"
    assert default_jobs_path(out) == records_folder(out) == tmp_path / "fused.write_regions"


def test_cli_allocate_track_writes_and_pyramid_refusal(tmp_path, capsys):
    out = tmp_path / "prob.ome.zarr"
    main(["allocate", "-z", str(out), "--axes", "tzyx", "--size", "2", "4", "32", "32", "--chunk_size", "1", "4",
          "16", "16", "--shards", "1", "4", "16", "16", "-nl", "2", "--track_writes", "1"])
    assert tracking(out)["timepoints"] == [1]
    with pytest.warns(UserWarning, match="timepoint 1: nothing written"):  # built, with a warning
        main(["pyramid", "-z", str(out)])
    assert tracking(out)  # kept until level 0 is complete

    z = ZarrManager(str(out), mode="r+")
    for y0 in (0, 16):
        for x0 in (0, 16):
            z.write_image_region(np.full((1, 4, 16, 16), 3, np.uint16), t=slice(1, 2), y=slice(y0, y0 + 16),
                                 x=slice(x0, x0 + 16))
    main(["pyramid", "-z", str(out)])
    assert tracking(out) is None and not records_folder(out).exists()  # complete: removed
    level1 = zarr.open_group(str(out), mode="r")["1"]
    assert level1.shape == (2, 2, 16, 16)  # z is halved too
    assert int(np.asarray(level1[1]).min()) == 3


def test_selections_share_one_reading():
    """Integers (negative ones from the end) and slices mean the same along an axis everywhere."""
    from zarrsmith.utils.region import selection_bounds

    assert selection_bounds(-1, 10) == (9, 10, 1)
    assert selection_bounds(3, 10) == (3, 4, 1)
    assert selection_bounds(slice(2, 50), 10) == (2, 10, 1)
    with pytest.raises(TypeError):
        selection_bounds([1, 2], 10)
