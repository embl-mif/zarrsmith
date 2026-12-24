from __future__ import annotations

import numpy as np
import pytest

h5py = pytest.importorskip("h5py")  # zarrsmith[dev]: writes the test stacks
pytest.importorskip("micro_reader")  # zarrsmith[readers]: reads them

from zarrsmith.mosaic_manager import MicroReaderMosaicManager

from ._luxendo import centred, write_stack

#: Luxendo channel numbers of the test dyes: each dye and illumination side is its own channel
_DYES = ("GFP", "RFP", "DAPI")


def _channel_number(desc: str) -> int:
    """``GFP-L`` -> 0, ``GFP-R`` -> 1, ``RFP-L`` -> 2, ..."""
    dye, side = (desc[:-2], desc[-1]) if desc[-2:] in ("-L", "-R") else (desc, "")
    return 2 * (_DYES.index(dye) if dye in _DYES else len(_DYES)) + (side == "R")


def _write_tile(folder, name, desc, stack, tx, ty, tz, shape=(4, 8, 6), value=1, time_point=0, stamp=None):
    """One stack file of a light-sheet with one camera (``bottom``); ``time_point=None`` leaves
    it out of the JSON."""
    info = {
        "channel": str(_channel_number(desc)),
        "channel_description": desc,
        "stack": stack,
        "stack_description": "brain",
        **({} if time_point is None else {"time_point": str(time_point)}),
        "objective": "bottom",
        "camera": "bottom",
        "voxel_size_um": {"width": 2.0, "height": 2.0, "depth": 3.0},
        "image_size_vx": {"width": shape[2], "height": shape[1], "depth": shape[0]},
        "affine_to_sample": [
            centred(shape),
            {"matrix": [[2.0, 0, 0], [0, 2.0, 0], [0, 0, -3.0]], "translation": [tx, ty, tz]},
        ],
    }
    write_stack(folder, name, np.full(shape, value, np.uint16), info, stamp=stamp)


def test_luxendo_scan(tmp_path):
    raw = tmp_path / "raw"
    _write_tile(raw / "stack_1-x00-y00_ch_GFP-L", "Cam_bottom_00000", "GFP-L", "1-x00-y00", 0.0, 0.0, 30.0)
    # a stack acquired again: the take stamped last (_R_1) is used
    _write_tile(raw / "stack_2-x00-y00_ch_GFP-R", "Cam_bottom_00000", "GFP-R", "2-x00-y00", 100.0, 0.0, 30.0, value=5,
                stamp="2026-05-29T11:09:57.657+00:00")
    _write_tile(raw / "stack_2-x00-y00_ch_GFP-R", "Cam_bottom_00000_R_1", "GFP-R", "2-x00-y00", 10.0, 0.0, 30.0,
                value=7, stamp="2026-05-29T11:12:30.581+00:00")
    # files that are not tiles
    with h5py.File(raw / "main_raw.lux.h5", "w") as f:
        f["x"] = 1

    with pytest.warns(Warning, match="left out"):  # micro-reader says which take it does not read
        m = MicroReaderMosaicManager(tmp_path, layout="luxendo", progress=False)
    assert len(m.tiles) == 2
    assert m.channels == ["GFP"] and m.groups == ["L", "R"]

    left, right = m.tiles
    assert right.attrs["path"].endswith("Cam_bottom_00000_R_1.lux.h5")
    assert right.data[0, 0, 0] == 7
    assert left.shape == (4, 8, 6) and left.dtype == np.uint16
    assert left.voxel_size == (3.0, 2.0, 2.0)
    # tile centred on the translation in x/y; z = translation / signed plane step * plane size
    assert left.origin == pytest.approx((-30.0, -7.0, -5.0))
    assert right.origin[2] == pytest.approx(5.0)
    assert left.attrs["grid"] == (0, 0)

    zm = m.fuse(tmp_path / "f.zarr", blend="midline", chunks=(1, 4, 8, 8), progress=False, drop_singleton=False)
    assert zm.metadata["channel_names"] == ["GFP"]
    # as for zarrsmith convert, a single channel axis is dropped by default
    assert m.fuse(tmp_path / "g.zarr", progress=False).metadata["axes"] == "zyx"
    m.close()


def test_timepoints_of_the_layouts(tmp_path):
    # (a) numbered acquisitions of the same stack in one folder
    a = tmp_path / "a" / "raw" / "stack_1-x00-y00_GFP-L"
    _write_tile(a, "Cam_bottom_00000", "GFP-L", "1-x00-y00", 0.0, 0.0, 0.0, time_point=0)
    _write_tile(a, "Cam_bottom_00001", "GFP-L", "1-x00-y00", 0.0, 0.0, 0.0, time_point=1)
    assert MicroReaderMosaicManager(tmp_path / "a", layout="luxendo", progress=False).timepoints == [0, 1]

    # (b) one folder per timepoint: the JSON timepoints differ
    for tp in (0, 1):
        _write_tile(tmp_path / "b" / "raw" / f"stack_1-x00-y00_GFP-L_tp{tp}", "Cam_bottom_00000", "GFP-L",
                    "1-x00-y00", 0.0, 0.0, 0.0, time_point=tp)
    assert MicroReaderMosaicManager(tmp_path / "b", layout="luxendo", progress=False).timepoints == [0, 1]

    # a retake is still one timepoint
    c = tmp_path / "c" / "raw" / "stack_1-x00-y00_GFP-L"
    _write_tile(c, "Cam_bottom_00000", "GFP-L", "1-x00-y00", 0.0, 0.0, 0.0, time_point=3,
                stamp="2026-05-29T11:09:57+00:00")
    _write_tile(c, "Cam_bottom_00000_R_1", "GFP-L", "1-x00-y00", 0.0, 0.0, 0.0, time_point=3,
                stamp="2026-05-29T11:12:30+00:00")
    with pytest.warns(Warning, match="left out"):
        m = MicroReaderMosaicManager(tmp_path / "c", layout="luxendo", progress=False)
    assert len(m.tiles) == 1 and m.tiles[0].timepoint == 3 and m.timepoints == [3]


def test_files_without_a_time_point_or_a_later_take_are_refused(tmp_path):
    """A stack file's place comes from its JSON only: without a time point it is refused, and
    so are two takes of one stack whose JSON do not say which was acquired later."""
    from micro_reader import MicroReaderError

    a = tmp_path / "a" / "raw" / "stack_1-x00-y00_GFP-L"
    _write_tile(a, "Cam_bottom_00000", "GFP-L", "1-x00-y00", 0.0, 0.0, 0.0, time_point=None)
    with pytest.raises(MicroReaderError, match="time_point"):
        MicroReaderMosaicManager(tmp_path / "a", layout="luxendo", progress=False)

    c = tmp_path / "c" / "raw" / "stack_1-x00-y00_GFP-L"
    _write_tile(c, "Cam_bottom_00000", "GFP-L", "1-x00-y00", 0.0, 0.0, 0.0)
    _write_tile(c, "Cam_bottom_00000_R_1", "GFP-L", "1-x00-y00", 0.0, 0.0, 0.0)
    with pytest.raises(MicroReaderError, match="time stamp"):
        MicroReaderMosaicManager(tmp_path / "c", layout="luxendo", progress=False)


def test_opera_reader_refuses_luxendo_data(tmp_path):
    from zarrsmith.mosaic_manager import MicroReaderMosaicManager, WrongReaderError, detect_microscope

    _write_tile(tmp_path / "raw" / "stack_1-x00-y00_ch_GFP-L", "Cam_bottom_00000", "GFP-L", "1-x00-y00", 0.0, 0.0, 30.0)
    assert detect_microscope(tmp_path) == "luxendo"
    assert detect_microscope(tmp_path / "raw" / "stack_1-x00-y00_ch_GFP-L") == "luxendo"
    with pytest.raises(WrongReaderError, match="looks like Luxendo data.*microscope .micro-reader.") as e:
        MicroReaderMosaicManager(tmp_path, layout="opera")
    assert e.value.detected == "micro-reader"
    assert MicroReaderMosaicManager(tmp_path, layout="luxendo").tiles
