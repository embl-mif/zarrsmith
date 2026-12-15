"""``zarrsmith check`` and :func:`zarrsmith.utils.check.check_image`: whether an OME-Zarr image can be read
as it is, from its metadata only. Every image here is tiny (at most 2 x 8 x 32 x 48 voxels)."""
from __future__ import annotations

import json

import numpy as np
import pytest
import zarr

import zarrsmith.microscope_manager as mm
from zarrsmith.cli import zarrsmith as cli
from zarrsmith.utils.check import CONVERT, REFUSE, USE, check_image
from zarrsmith.utils.hcs import HCS_KEY, arrange_fields


def _image(path, *, chunks=(1, 4, 16, 16), levels=2, data_type="intensity", channel_names=("GFP", "DAPI")):
    """A 2-channel czyx image (or zyx labels) with ``levels`` levels."""
    if data_type == "label":
        data = np.zeros((8, 32, 48), np.uint32)
        data[2:6, 4:12, 4:12] = 7
        md = {"axes": "zyx", "scales": [(2.0, 0.5, 0.5)], "data_type": "label"}
        chunks = chunks[1:]
    else:
        data = (np.arange(2 * 8 * 32 * 48) % 251).astype(np.uint16).reshape(2, 8, 32, 48)
        md = {"axes": "czyx", "scales": [(2.0, 0.5, 0.5)], "channel_names": list(channel_names)}
    m = mm.ArrayManager(data, md, chunks=chunks)
    if levels > 1:
        m.build_pyramid(num_levels=levels, downscale_factor=(1, 2, 2))
    m.to_zarr(str(path), progress=False)
    return path


def _cli(argv):
    """Run ``zarrsmith check`` and return its exit status."""
    try:
        cli.main(["check", *argv])
    except SystemExit as e:
        return e.code
    return 0


def test_a_readable_image_is_used_as_it_is(tmp_path, capsys):
    path = _image(tmp_path / "img.ome.zarr")
    check = check_image(path, levels=[0, 1], channels=["DAPI", 0], tile_size={"y": 16, "x": 16})
    assert check.verdict == USE and check.usable
    assert check.reasons == [] and check.warnings == []
    assert check.layout["axes"] == "czyx"
    assert check.layout["levels"] == 2
    assert check.layout["shapes"][0] == [2, 8, 32, 48]
    assert check.layout["chunks"][0] == [1, 4, 16, 16]
    assert check.layout["channel_names"] == ["GFP", "DAPI"]

    report = tmp_path / "check.json"
    assert _cli(["-i", str(path), "-lv", "0", "1", "-ch", "DAPI", "-ts", "y=16;x=16", "-r", str(report)]) == 0
    out = capsys.readouterr().out
    assert "use: ZarrSmith reads it as it is" in out and "channels GFP, DAPI" in out
    saved = json.loads(report.read_text())
    assert saved["verdict"] == "use" and saved["shapes"][0] == [2, 8, 32, 48]


def test_a_missing_level_or_channel_is_refused(tmp_path, capsys):
    path = _image(tmp_path / "img.ome.zarr")
    check = check_image(path, levels=[0, 3], channels=[5, "Cy5"])
    assert check.verdict == REFUSE
    assert any("no resolution level 3" in r and "levels 0 to 1" in r for r in check.reasons)
    assert any("5" in r and "out of range" in r for r in check.reasons)
    assert any("Cy5" in r for r in check.reasons)

    assert _cli(["-i", str(path), "-ch", "7"]) == 4
    assert "cannot be used" in capsys.readouterr().err


def test_a_group_without_multiscales_or_not_zarr_needs_conversion(tmp_path, capsys):
    plain = tmp_path / "plain.zarr"
    zarr.open_group(str(plain), mode="w").create_array("0", shape=(4, 4), dtype="uint8")
    check = check_image(plain)
    assert check.verdict == CONVERT and check.reasons == ["no OME-NGFF multiscales metadata"]
    assert check.layout == {}

    empty = tmp_path / "not_zarr"
    empty.mkdir()
    assert check_image(empty).verdict == CONVERT

    report = tmp_path / "plain.json"
    assert _cli(["-i", str(plain), "-r", str(report)]) == 3
    assert "convert:" in capsys.readouterr().out
    assert json.loads(report.read_text())["verdict"] == "convert"


def test_labels_are_refused(tmp_path):
    path = _image(tmp_path / "labels.ome.zarr", data_type="label", levels=1)
    check = check_image(path)
    assert check.verdict == REFUSE
    assert "a label image" in check.reasons[0]


def test_a_plate_or_well_is_refused_with_an_image_inside(tmp_path):
    fields = tmp_path / "fields"
    fields.mkdir()
    for well, row, column in [("A1", 1, 1), ("B2", 2, 2)]:
        field = _image(fields / f"expt_{well}_field0.ome.zarr", levels=1)
        zarr.open_group(str(field), mode="r+").attrs[HCS_KEY] = {
            "plate": "expt", "plate_format": [8, 12], "well": well, "row": row, "column": column,
            "field": f"{well}_field0", "field_index": 0}
    plate = tmp_path / "expt.ome.zarr"
    arrange_fields([fields], plate, layout="plate")
    check = check_image(plate)
    assert check.verdict == REFUSE
    assert "an OME-Zarr plate" in check.reasons[0] and f"{plate}/A/01/0" in check.reasons[0]

    check = check_image(plate / "A" / "01")
    assert check.verdict == REFUSE and "an OME-Zarr well" in check.reasons[0]
    assert check_image(plate / "A" / "01" / "0").verdict == USE


@pytest.mark.parametrize("tile_size, warned", [(None, False), (16, False), ({"x": 8}, True)])
def test_chunks_larger_than_the_tiles_are_a_warning(tmp_path, tile_size, warned):
    path = _image(tmp_path / "img.ome.zarr", levels=1)
    check = check_image(path, tile_size=tile_size)
    assert check.verdict == USE
    assert bool(check.warnings) == warned
    if warned:
        assert "16 voxels along x" in check.warnings[0] and "the tiles (8)" in check.warnings[0]
