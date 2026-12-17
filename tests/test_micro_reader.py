"""Readers built on micro-reader: MicroReaderMosaicManager (any tiled format), MicroReaderManager
(any image) and the picklable arrays they share, on small files written when the tests run."""
from __future__ import annotations

import multiprocessing
import pickle
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pytest

tifffile = pytest.importorskip("tifffile")
micro_reader = pytest.importorskip("micro_reader")  # zarrsmith[readers]

import zarrsmith.microscope_manager as mm
from zarrsmith.cli import zarrsmith as cli
from zarrsmith.mosaic_manager import (MicroReaderMosaicManager, MicroReaderTileArray, MOSAIC_READERS,
                                      WrongReaderError, check_reader, detect_microscope)
from zarrsmith.utils import micro_reader as mru
from zarrsmith.utils.axes import UNRECORDED_SCALE_KEY

NZ, NY, NX = 2, 8, 10
PIXEL = 0.5
#: stage position (x, y) of the centre of every tile, um: tile 1 overlaps tile 0 by 2 um along x
CENTRES = [(100.0, 50.0), (103.0, 50.0)]


def tile_value(series: int, z: int) -> int:
    return 100 * (series + 1) + z + 1


@pytest.fixture
def ome_tiles(tmp_path):
    """Two tiles of one channel, 2 planes each, as the series of one OME-TIFF with stage positions."""
    path = tmp_path / "tiles.ome.tif"
    with tifffile.TiffWriter(path, ome=True) as tw:
        for k, (x, y) in enumerate(CENTRES):
            data = np.stack([np.full((NY, NX), tile_value(k, z), np.uint16) for z in range(NZ)])
            tw.write(data, metadata={
                "axes": "ZYX", "PhysicalSizeX": PIXEL, "PhysicalSizeY": PIXEL, "PhysicalSizeZ": 2.0,
                "Plane": {"PositionX": [x] * NZ, "PositionY": [y] * NZ, "PositionZ": [0.0, 2.0],
                          "PositionXUnit": ["µm"] * NZ, "PositionYUnit": ["µm"] * NZ, "PositionZUnit": ["µm"] * NZ},
                "Channel": {"Name": ["GFP"]}})
    yield path
    mru.close_file(path, {"tiles": "separate", "plates": True})


@pytest.fixture
def plain_tiff(tmp_path):
    """A TIFF without any pixel size or position."""
    path = tmp_path / "plain.tif"
    tifffile.imwrite(path, np.arange(3 * 4 * 5, dtype=np.uint8).reshape(3, 4, 5))
    return path


# ---------------------------------------------------------------------------
# MicroReaderMosaicManager
# ---------------------------------------------------------------------------

def test_tiles_at_their_stage_positions(ome_tiles):
    m = MicroReaderMosaicManager(ome_tiles)
    assert len(m.tiles) == 2 and m.channels == ["GFP"] and m.timepoints == [0]
    assert m.fields == ["field0"]  # overlapping: one field
    a, b = m.tiles
    assert [t.attrs["stack"] for t in m.tiles] == ["series0", "series1"]
    assert a.voxel_size == pytest.approx((2.0, PIXEL, PIXEL))
    # the position is the centre of the first pixel: the centre of the tile minus half its size
    assert a.origin[1:] == pytest.approx((50.0 - (NY - 1) / 2 * PIXEL, 100.0 - (NX - 1) / 2 * PIXEL))
    assert np.subtract(b.origin, a.origin) == pytest.approx((0.0, 0.0, 3.0))
    assert isinstance(a.data, MicroReaderTileArray) and a.data.picklable
    assert a.attrs["coordinate_system"] == "stage" and a.attrs["index"] == {"series": 0}
    assert np.asarray(b.data[:]).max(axis=(1, 2)).tolist() == [tile_value(1, z) for z in range(NZ)]


def test_scene_index_selects_a_series(ome_tiles):
    m = MicroReaderMosaicManager(ome_tiles, scene_index=1)
    assert [t.attrs["index"] for t in m.tiles] == [{"series": 1}]
    with pytest.raises(ValueError, match=r"Invalid scene index 5.*\[0, 1\]"):
        MicroReaderMosaicManager(ome_tiles, scene_index=5)


@pytest.mark.parametrize("workers", [1, 2])
def test_fuse(ome_tiles, tmp_path, workers):
    m = MicroReaderMosaicManager(ome_tiles)
    out = m.fuse(tmp_path / "fused.ome.zarr", blend="max", levels=1, workers=workers, progress=False)
    data = np.asarray(out.data[0])
    assert data.shape[-3:] == (NZ, NY, NX + 6)  # the second tile starts 3 um = 6 pixels further
    data = data.reshape(NZ, NY, NX + 6)
    for z in range(NZ):
        assert data[z, 0, 0] == tile_value(0, z)
        assert data[z, 0, -1] == tile_value(1, z)


def _read_tile(data):
    return np.asarray(data[:]).max(axis=(1, 2)).tolist()


@pytest.mark.skipif("fork" not in multiprocessing.get_all_start_methods(), reason="no fork on this platform")
def test_forked_workers_read_after_the_parent(ome_tiles):
    """The parent has read (micro-reader's threads exist): forked workers open the file again
    instead of reading through threads they do not have, which would hang."""
    tiles = MicroReaderMosaicManager(ome_tiles).tiles
    assert _read_tile(tiles[0].data) == [tile_value(0, z) for z in range(NZ)]
    context = multiprocessing.get_context("fork")
    with ProcessPoolExecutor(2, mp_context=context) as pool:
        results = [f.result(timeout=60) for f in [pool.submit(_read_tile, t.data) for t in tiles * 2]]
    assert results == [[tile_value(k, z) for z in range(NZ)] for k in (0, 1)] * 2


def _same_tiles(a, b):
    """Two readers give the same tiles: ids, geometry, names and pixels."""
    key = lambda t: (t.attrs["stack"], t.channel, t.group, t.timepoint, t.field, t.origin, t.voxel_size, t.shape)
    assert [key(t) for t in a.tiles] == [key(t) for t in b.tiles]
    assert a.fields == b.fields and a.channels == b.channels
    for s, t in zip(a.tiles, b.tiles):
        np.testing.assert_array_equal(s.data[:], t.data[:])


def test_harmony_exports_are_read_as_by_the_opera_reader(tmp_path):
    """Harmony's calibration, flat-field, failed planes, plate layout and names: as `opera`."""
    from tests.test_opera_mosaic import write_export
    from zarrsmith.mosaic_manager import OperaMosaicManager

    root = write_export(tmp_path / "plate", timepoints=(1, 2))
    for flatfield in (True, False):
        m = MicroReaderMosaicManager(root, flatfield=flatfield, progress=False)
        ref = OperaMosaicManager(root, flatfield=flatfield, progress=False)
        _same_tiles(m, ref)
        assert set(m.flatfields) == set(ref.flatfields)
        m.close(), ref.close()


def test_old_harmony_index_is_placed_as_micro_reader_says(tmp_path):
    """An index whose resolution is in every <Image> (older Harmony), which the Opera details
    cannot read: micro-reader's own placement, one coordinate system per well."""
    from tests.test_opera_mosaic import write_export

    root = write_export(tmp_path / "plate")
    index = root / "Images" / "Index.xml"
    resolution = '<ImageResolutionX Unit="m">1E-06</ImageResolutionX><ImageResolutionY Unit="m">1E-06</ImageResolutionY>'
    text = index.read_text(encoding="utf-8").replace(resolution, "").replace("</Image>", resolution + "</Image>")
    index.write_text(text, encoding="utf-8")
    m = MicroReaderMosaicManager(index)
    assert m.layout is None
    assert {t.attrs["coordinate_system"] for t in m.tiles} == {"well-A1", "well-B1"}
    assert all(f.startswith(("A1_field", "B1_field")) for f in m.fields)
    assert {t.attrs["stack"] for t in m.tiles if t.attrs["well"] == "B1"} == {"B1-field0"}
    assert m.channels == ["EGFP", "Brightfield"]
    m.close()


def test_czi_files_are_read_as_by_the_zeiss_reader(tmp_path):
    """Placement from the directory, per timepoint, scene fields and names: as `zeiss`."""
    pyczi = pytest.importorskip("pylibCZIrw.czi")
    from tests.test_zeiss_mosaic import _add_scene_names, _write_metadata, plane_value
    from zarrsmith.mosaic_manager import ZeissMosaicManager

    path = tmp_path / "drift.czi"
    where = {(0, 0): (0, 0), (0, 1): (3, 2), (1, 0): (12, 0), (1, 1): (10, 5)}  # (m, t) -> (x, y)
    with pyczi.create_czi(str(path), exist_ok=True) as f:
        for (mi, t), location in where.items():
            for c in range(2):
                f.write(np.full((16, 16, 1), plane_value(0, mi, t, c, 0), np.uint16), plane={"T": t, "C": c, "Z": 0},
                        scene=0, location=location)
        _write_metadata(f)
    _add_scene_names(path, ["TR1"])
    m = MicroReaderMosaicManager(path)
    assert m.options["plates"] is False and m.fields == ["scene0_TR1"]
    _same_tiles(m, ZeissMosaicManager(path))
    _same_tiles(MicroReaderMosaicManager(path, scene_index=0), ZeissMosaicManager(path, scene_index=0))


def test_whole_images_without_position_point_to_convert(plain_tiff):
    """No tiles (e.g. a cellSens VSI, stored stitched): convert it, with the reader of the file."""
    with pytest.raises(ValueError, match=r"holds no tiles to fuse.*zarrsmith convert -m opera"):
        MicroReaderMosaicManager(plain_tiff)  # a plain .tif: the convert reader of TIFF files


def test_detection_and_reader_checks(ome_tiles, tmp_path):
    assert MOSAIC_READERS["micro-reader"] is MicroReaderMosaicManager
    assert detect_microscope(tmp_path / "scan.lif") == "micro-reader"
    assert detect_microscope(ome_tiles) == "micro-reader"
    assert detect_microscope(tmp_path) is None  # a folder: never guessed
    with pytest.raises(WrongReaderError):
        check_reader(MOSAIC_READERS["luxendo"], tmp_path / "scan.nd2")
    check_reader(MicroReaderMosaicManager, tmp_path / "scan.czi")  # reads any layout...


LUX_SHAPE = (3, 8, 6)  # z, y, x
COS = 0.70710677  # the stage's 45 degree turn of a MuVi SPIM, as Luxendo writes it


def _write_lux(folder, name, data, stack, channel, desc, camera, stage, time_point=0, mirrored=False,
               turned=False, muvi=False, voxel=(2.0, 0.5, 0.5)):
    """A raw Luxendo stack as the microscope writes it, which micro-reader reads: Data, its
    JSON in a ``metadata`` dataset and next to it; ``stage`` the (x, y, z) translation."""
    import h5py
    import json

    z, y, x = data.shape
    affines = [{"matrix": np.eye(3).tolist(), "translation": [-(x - 1) / 2, -(y - 1) / 2, 0.0]},
               {"matrix": [[-voxel[2] if mirrored else voxel[2], 0.0, 0.0], [0.0, voxel[1], 0.0],
                           [0.0, 0.0, voxel[0]]], "translation": list(stage)}]
    if turned:
        affines.append({"matrix": [[COS, 0.0, COS], [0.0, 1.0, 0.0], [-COS, 0.0, COS]],
                        "translation": [-6.7071075, 0.0, 125.67826]})
    place = {"time_point": str(time_point), "channel": str(channel), "channel_description": desc,
             "stack": stack, "stack_description": "sample", "objective": camera, "camera": camera}
    info = {**place, "voxel_size_um": {"width": voxel[2], "height": voxel[1], "depth": voxel[0]},
            "image_size_vx": {"width": x, "height": y, "depth": z}, "affine_to_sample": affines}
    acquisition = {**place}
    if muvi:
        info["detection_directions"] = [[COS, 0.0, COS] if camera == "left" else [-COS, 0.0, -COS]]
        acquisition.update(microscope_type="MuVi-SPIM",
                           stage_positions=[{"type": "rotation", "start_deg": 45.0 if turned else 0.0}])
    info["acquisition"] = [acquisition]
    meta = {"processingInformation": info}
    folder.mkdir(parents=True, exist_ok=True)
    with h5py.File(folder / f"{name}.lux.h5", "w") as f:
        f.create_dataset("Data", data=data).attrs["element_size_um"] = np.array(voxel, np.float32)
        f["metadata"] = json.dumps(meta)
    (folder / f"{name}.json").write_text(json.dumps(meta))


def _same_tiles(m, ref):
    """``m``'s tiles are ``ref``'s: placement, labels and pixels."""
    def key(t):
        return (t.attrs["stack"], t.channel, t.group, t.camera, t.timepoint)

    ours, theirs = sorted(m.tiles, key=key), sorted(ref.tiles, key=key)
    assert [key(t) for t in ours] == [key(t) for t in theirs]
    for a, b in zip(ours, theirs):
        np.testing.assert_allclose(a.origin, b.origin, atol=1e-4)
        np.testing.assert_allclose(a.voxel_size, b.voxel_size, rtol=1e-6)
        assert (a.flip, a.field, a.shape) == (b.flip, b.field, b.shape)
        for k in ("rotation_deg", "microscope", "grid", "channel_description", "path"):
            assert a.attrs.get(k) == b.attrs.get(k), k
        if b.attrs.get("detection_direction") is not None:
            assert a.attrs.get("detection_direction") == pytest.approx(b.attrs["detection_direction"], abs=1e-6)
        np.testing.assert_array_equal(a.data[:], b.data[:])


def _read_by_micro_reader(m):
    """Skip when the installed micro-reader cannot read Luxendo grids (released before
    micro-reader issue #40 points 1-2): its acquisitions are then read by zarrsmith."""
    if m.delegate is not None:
        pytest.skip("this micro-reader does not read raw Luxendo acquisitions as zarrsmith places them")


def test_muvi_grids_read_with_micro_reader_as_by_the_luxendo_reader(tmp_path):
    """A MuVi grid (stack 0 in two tiles, stack 2 alone; two cameras, the right one
    mirrored; the stage turned by 45 degrees): micro-reader places it in the sample frame,
    the tiles are put back in the stage frame, with the cameras' detection directions."""
    pytest.importorskip("h5py")
    from zarrsmith.mosaic_manager import LuxendoMosaicManager

    rng = np.random.default_rng(0)
    stages = {"0-x00-y00": (100.0, 40.0, -20.0), "0-x01-y00": (102.5, 40.0, -20.0), "2": (500.0, 10.0, 4.0)}
    for stack, stage in stages.items():
        for camera in ("left", "right"):
            for number, desc in ((0, "GFP"), (2, "DAPI")):
                _write_lux(tmp_path / "raw" / f"stack_{stack}_channel_{number}-{desc}_obj_{camera}",
                           f"Cam_{camera}_00000", rng.integers(1, 4000, LUX_SHAPE).astype(np.uint16),
                           stack, number, desc, camera, stage, mirrored=camera == "right", turned=True, muvi=True)
    m = MicroReaderMosaicManager(tmp_path, progress=False)
    _read_by_micro_reader(m)
    ref = LuxendoMosaicManager(tmp_path, progress=False)
    assert len(m.tiles) == 12 and m.fields == ["field0", "field2"]
    assert sorted({round(t.attrs["detection_direction"][0], 6) for t in m.tiles}) == [-1.0, 1.0]
    _same_tiles(m, ref)
    m.close()
    assert m._open_files == []


def test_illumination_sides_and_timepoints_read_with_micro_reader(tmp_path):
    """Two illumination sides (``GFP-L``, ``GFP-R``: one channel, two groups), two
    timepoints and two tiles that touch: one field, as with the Luxendo reader."""
    pytest.importorskip("h5py")
    from zarrsmith.mosaic_manager import LuxendoMosaicManager

    rng = np.random.default_rng(1)
    for k, x in enumerate((0.0, 2.5)):
        for number, side in ((0, "L"), (1, "R")):
            for t in range(2):
                _write_lux(tmp_path / "raw" / f"stack_1-x0{k}-y00_channel_{number}-GFP-{side}_obj_bottom",
                           f"Cam_bottom_{t:05d}", rng.integers(1, 4000, LUX_SHAPE).astype(np.uint16),
                           f"1-x0{k}-y00", number, f"GFP-{side}", "bottom", (x, 0.0, 30.0), time_point=t)
    m = MicroReaderMosaicManager(tmp_path, progress=False)
    _read_by_micro_reader(m)
    ref = LuxendoMosaicManager(tmp_path, progress=False)
    assert (m.channels, m.groups, m.timepoints, m.fields) == (["GFP"], ["L", "R"], [0, 1], ["field0"])
    _same_tiles(m, ref)
    m.close()


def test_luxendo_acquisitions_with_too_many_files_are_read_by_zarrsmith(tmp_path, monkeypatch):
    """micro-reader keeps every file of the acquisition open: past the process's limit,
    the Luxendo reader (which opens one file per read) reads it."""
    pytest.importorskip("h5py")
    from zarrsmith.mosaic_manager import LuxendoMosaicManager
    from zarrsmith.mosaic_manager import luxendo_mosaic_manager as lmm

    _write_lux(tmp_path / "raw" / "stack_1_channel_0-GFP_obj_bottom", "Cam_bottom_00000",
               np.ones(LUX_SHAPE, np.uint16), "1", 0, "GFP", "bottom", (0.0, 0.0, 30.0))
    monkeypatch.setattr(lmm, "_fits_open_files", lambda n: False)
    m = MicroReaderMosaicManager(tmp_path, progress=False)
    assert isinstance(m.delegate, LuxendoMosaicManager) and len(m.tiles) == 1
    m.close()


def test_luxendo_acquisitions_micro_reader_cannot_read_are_read_by_zarrsmith(tmp_path):
    """Stacks whose files hold no ``metadata`` (micro-reader refuses them, as its releases
    before #40 points 1-2 refuse grids): the zarrsmith reader scans them, and the tiles are the same."""
    pytest.importorskip("h5py")
    from tests.test_luxendo_mosaic import _write_tile
    from zarrsmith.mosaic_manager import LuxendoMosaicManager

    raw = tmp_path / "raw"
    for k, x in enumerate((0.0, 8.0)):  # two tiles of one stack (x00, x01), two illumination sides
        for side in "LR":
            _write_tile(raw / f"stack_1-x0{k}-y00_ch_GFP-{side}", "Cam_bottom_00000", f"GFP-{side}", f"1-x0{k}-y00",
                        x, 0.0, 30.0, value=10 * k + (side == "R") + 1)
    m = MicroReaderMosaicManager(tmp_path)
    assert isinstance(m.delegate, LuxendoMosaicManager)
    ref = LuxendoMosaicManager(tmp_path, progress=False)
    assert [(t.attrs["stack"], t.channel, t.group, t.origin, t.voxel_size, t.field) for t in m.tiles] == \
        [(t.attrs["stack"], t.channel, t.group, t.origin, t.voxel_size, t.field) for t in ref.tiles]
    for a, b in zip(m.tiles, ref.tiles):
        np.testing.assert_array_equal(a.data[:], b.data[:])
    out = m.fuse(tmp_path / "f.ome.zarr", blend="max", progress=False)
    np.testing.assert_array_equal(np.asarray(out.data[0]),
                                  np.asarray(ref.fuse(tmp_path / "g.ome.zarr", blend="max", progress=False).data[0]))
    m.close()
    assert m._open_files == []


def test_the_luxendo_tile_reader_reads_with_micro_reader(tmp_path):
    """The ``luxendo`` reader of ``zarrsmith fuse`` and napari: micro-reader, the tiles of the
    Luxendo reader; it reads Luxendo acquisitions only."""
    pytest.importorskip("h5py")
    from zarrsmith.mosaic_manager import LuxendoMicroReaderMosaicManager, LuxendoMosaicManager, reader_options

    reader = MOSAIC_READERS["luxendo"]
    assert reader is LuxendoMicroReaderMosaicManager
    # the CLI's and napari's options: scene_index and flatfield are not Luxendo's
    assert reader_options(reader, flatfield=True, scene_index=1, progress=False) == {"progress": False}
    rng = np.random.default_rng(2)
    for k, x in enumerate((0.0, 2.5)):
        _write_lux(tmp_path / "raw" / f"stack_1-x0{k}-y00_channel_0-GFP_obj_bottom", "Cam_bottom_00000",
                   rng.integers(1, 4000, LUX_SHAPE).astype(np.uint16), f"1-x0{k}-y00", 0, "GFP", "bottom",
                   (x, 0.0, 30.0))
    m = reader(tmp_path, progress=False)
    _read_by_micro_reader(m)
    _same_tiles(m, LuxendoMosaicManager(tmp_path, progress=False))
    m.close()
    with pytest.raises(WrongReaderError):
        reader(tmp_path / "scan.czi")


def test_the_luxendo_tile_reader_without_micro_reader_reads_with_h5py(tmp_path, monkeypatch):
    pytest.importorskip("h5py")
    from zarrsmith.mosaic_manager import LuxendoMosaicManager
    from zarrsmith.mosaic_manager import luxendo_mosaic_manager as lmm

    def missing(module):
        raise ImportError(f"{module} is not installed")

    _write_lux(tmp_path / "raw" / "stack_1_channel_0-GFP_obj_bottom", "Cam_bottom_00000",
               np.ones(LUX_SHAPE, np.uint16), "1", 0, "GFP", "bottom", (0.0, 0.0, 30.0))
    monkeypatch.setattr(lmm, "require", missing)
    m = MOSAIC_READERS["luxendo"](tmp_path, progress=False)
    assert isinstance(m.delegate, LuxendoMosaicManager) and len(m.tiles) == 1
    m.close()


def test_ome_zarr_folders_point_to_their_reader(tmp_path):
    """micro-reader does not read OME-Zarr stores: the napari widget switches its microscope
    on this error."""
    import zarr

    zarr.open_group(tmp_path / "a.ome.zarr", mode="w")
    with pytest.raises(WrongReaderError, match="ZarrMosaicManager") as e:
        MicroReaderMosaicManager(tmp_path)
    assert e.value.detected == "zarr"


def test_command_line_fuse(ome_tiles, tmp_path):
    out = tmp_path / "cli.ome.zarr"
    assert cli.mosaic_convert(ome_tiles, out, blend="max") is True
    assert np.asarray(mm.ZarrManager(out).data[0]).shape[-1] == NX + 6


# ---------------------------------------------------------------------------
# the arrays and the files open in this process
# ---------------------------------------------------------------------------

def test_tile_array_opens_its_file_again(ome_tiles):
    data = MicroReaderMosaicManager(ome_tiles).tiles[1].data
    copy = pickle.loads(pickle.dumps(data))
    mru.close_file(data.path, data.options)  # as in a new process: nothing open
    np.testing.assert_array_equal(copy[:], np.stack([np.full((NY, NX), tile_value(1, z)) for z in range(NZ)]))


def test_close_closes_the_file_of_the_reader(ome_tiles):
    m = MicroReaderMosaicManager(ome_tiles)
    key = mru._key(ome_tiles, m.options)
    assert key in mru._files
    m.close()
    assert key not in mru._files


def test_image_index_must_name_one_image(ome_tiles):
    with pytest.raises(ValueError, match="2 images"):
        mru.image_of(ome_tiles, {"tiles": "separate", "plates": True}, {})


# ---------------------------------------------------------------------------
# MicroReaderManager
# ---------------------------------------------------------------------------

def test_manager_reads_every_image_of_a_file(ome_tiles):
    m = mm.MicroReaderManager(ome_tiles)
    assert len(m.scenes) == 2
    assert m.metadata["axes"] == "tczyx"
    assert m.data[0].shape == (1, 1, NZ, NY, NX)
    assert m.metadata["scales"][0] == pytest.approx((2.0, PIXEL, PIXEL))
    assert m.metadata["channel_names"] == ["GFP"]
    assert m.metadata[UNRECORDED_SCALE_KEY] == ()
    translation = m.metadata["translations"][0]
    assert (translation["y"], translation["x"]) == pytest.approx((50.0 - 1.75, 100.0 - 2.25))
    m.read(scene_index=1)
    assert int(m.data[0].max().compute()) == tile_value(1, NZ - 1)
    with pytest.raises(ValueError, match="Invalid scene index"):
        m.read(scene_index=2)
    m.close()


def test_manager_graph_is_picklable(ome_tiles):
    m = mm.MicroReaderManager(ome_tiles, scene_index=1)
    copy = pickle.loads(pickle.dumps(m.data[0]))
    np.testing.assert_array_equal(copy.compute(), m.data[0].compute())


def test_manager_marks_what_the_file_does_not_record(plain_tiff):
    m = mm.MicroReaderManager(plain_tiff)
    assert m.metadata["scales"][0] == (1.0, 1.0, 1.0)
    assert set(m.metadata[UNRECORDED_SCALE_KEY]) == {"z", "y", "x"}
    assert m.metadata["translations"] is None
    np.testing.assert_array_equal(np.asarray(m.data[0]).ravel(), np.arange(60))
    m.close()


def test_manager_places_tiles_on_one_canvas(tmp_path):
    """A CZI tile scan, as one image per scene (micro-reader's tiles="mosaic")."""
    pyczi = pytest.importorskip("pylibCZIrw.czi")
    path = tmp_path / "scan.czi"
    with pyczi.create_czi(str(path), exist_ok=True) as f:
        for m, x in enumerate([0, 12]):
            f.write(np.full((16, 16, 1), m + 1, np.uint16), plane={"T": 0, "C": 0, "Z": 0}, scene=0, location=(x, 0))
    m = mm.MicroReaderManager(path)
    assert m.options["tiles"] == "mosaic"
    data = np.asarray(m.data[0])
    assert data.shape == (1, 1, 1, 16, 28)
    assert data[0, 0, 0, 5, 0] == 1 and data[0, 0, 0, 5, -1] == 2
    m.close()


def test_convert_detection_and_command_line(ome_tiles, tmp_path):
    assert mm.READERS["micro-reader"] is mm.MicroReaderManager
    assert mm.detect_reader(tmp_path / "cells.nd2") == (mm.MicroReaderManager, "micro-reader")
    assert mm.detect_reader(tmp_path / "x.czi")[1] == "zeiss"  # the dedicated readers first
    out = tmp_path / "converted.ome.zarr"
    cli.zarr_convert(ome_tiles, out, microscope="micro-reader", scene_index=1)
    z = mm.ZarrManager(out)
    assert int(np.asarray(z.data[0]).max()) == tile_value(1, NZ - 1)


def test_the_microscopes_micro_reader_reads_go_to_it_first(ome_tiles):
    for name, own in (("luxendo", mm.LuxendoManager), ("opera", mm.OperaManager), ("viventis", mm.ViventisManager),
                      ("zeiss", mm.ZeissManager), ("evident", mm.EvidentManager)):
        assert mm.READERS[name].own is own, name
    assert mm.READERS["scape"] is mm.ScapeManager and mm.READERS["zarr"] is mm.ZarrManager
    reader, name = mm.detect_reader(ome_tiles)  # an OME-TIFF: the convert reader of TIFF files
    assert (reader, name) == (mm.READERS["opera"], "opera")
    m = reader(ome_tiles, scene_index=1)
    assert isinstance(m, mm.MicroReaderManager) and m.scene_index == 1
    assert int(np.asarray(m.data[0]).max()) == tile_value(1, NZ - 1)


def test_the_own_reader_reads_what_micro_reader_cannot(monkeypatch):
    from zarrsmith.microscope_manager import readers

    calls = []

    class Own:  # a reader without scenes
        def __init__(self, path, chunks=None):
            calls.append((path, chunks))

    class Scenes:  # a reader with scenes, and an option micro-reader has not
        def __init__(self, path, scene_index=0, scene_name=None, chunks=None):
            calls.append((path, scene_index, scene_name))

    def refuse(*args, **kwargs):
        raise micro_reader.UnsupportedFormatError("not this one")

    monkeypatch.setattr(readers, "MicroReaderManager", refuse)
    assert isinstance(readers.MicroReaderFirst(Own)("a.tif", scene_index=0, chunks=(1, 1, 1, 8, 8)), Own)
    assert isinstance(readers.MicroReaderFirst(Scenes)("b.czi", scene_index=2), Scenes)
    assert calls == [("a.tif", (1, 1, 1, 8, 8)), ("b.czi", 2, None)]

    monkeypatch.setattr(readers, "MicroReaderManager", lambda *a, **k: pytest.fail("micro-reader was asked"))
    readers.MicroReaderFirst(Scenes)("c.czi", scene_name="P1")  # an option only the own reader takes
    assert calls[-1] == ("c.czi", 0, "P1")


# ---------------------------------------------------------------------------
# MicroReaderManager: what the dedicated readers read and micro-reader does not
# ---------------------------------------------------------------------------

def _same_metadata(a, b, keys=("scales", "translations", "channel_names", "channel_colors", "time_increment",
                               "time_increment_unit", "downsampling_method", "dtype", "axes")):
    for k in keys:
        assert a.metadata.get(k) == pytest.approx(b.metadata.get(k)) if isinstance(a.metadata.get(k), float) \
            else a.metadata.get(k) == b.metadata.get(k), (k, a.metadata.get(k), b.metadata.get(k))
    assert [tuple(x.shape) for x in a.data] == [tuple(x.shape) for x in b.data]
    np.testing.assert_array_equal(np.asarray(a.data[-1]), np.asarray(b.data[-1]))


HARMONY_OME = """<?xml version="1.0" encoding="UTF-8"?>
<OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06">
<Instrument ID="Instrument:0"><Microscope Manufacturer="Revvity" Model="Phenix"/></Instrument>
<Image ID="Image:0" Name="A1_F1"><Pixels ID="Pixels:0" DimensionOrder="XYZCT" Type="uint16"
 SizeX="16" SizeY="12" SizeZ="3" SizeC="2" SizeT="1" PhysicalSizeX="0.5" PhysicalSizeY="0.5" PhysicalSizeZ="2"
 PhysicalSizeXUnit="&#181;m" PhysicalSizeYUnit="&#181;m" PhysicalSizeZUnit="&#181;m">
<Channel ID="Channel:0:0" Name="Alexa 488" Color="16711935" SamplesPerPixel="1"/>
<Channel ID="Channel:0:1" Name="DAPI" Color="6750207" SamplesPerPixel="1"/>
<TiffData IFD="0" PlaneCount="6"/></Pixels></Image></OME>"""


@pytest.fixture
def harmony_stitched(tmp_path):
    """A stitched image as Harmony writes it: OME-TIFF with a 2 x 2 binned level in sub-IFDs."""
    path = tmp_path / "A1_F1.ome.tiff"
    full = (np.arange(2 * 3 * 12 * 16, dtype=np.uint16).reshape(2, 3, 12, 16) * 7) % 4000
    half = full.reshape(2, 3, 6, 2, 8, 2).mean(axis=(3, 5)).round().astype(np.uint16)
    with tifffile.TiffWriter(path) as tw:
        tw.write(full.reshape(6, 12, 16), subifds=1, description=HARMONY_OME, metadata=None,
                 photometric="minisblack")
        tw.write(half.reshape(6, 6, 8), subfiletype=1, metadata=None, photometric="minisblack")
    return path


def test_harmony_stitched_image_as_the_opera_reader(harmony_stitched):
    """Binned level, its position (NGFF 0.6, from 0 without the raw index), Harmony's colours."""
    m, ref = mm.MicroReaderManager(harmony_stitched), mm.OperaManager(str(harmony_stitched))
    assert len(m.data) == 2 and m.metadata["downsampling_method"] == "mean"
    assert m.metadata["channel_colors"] == ["00FF00", "0066FF"]  # OME's RGBA, without an index.xml
    _same_metadata(m, ref)
    m.close()


def test_harmony_stitched_colours_from_the_index(harmony_stitched):
    """Harmony's OME-XML loses the red of every colour; the index.xml next to it has them, as for `opera`."""
    entries = "".join(f'<Entry ChannelID="{n}"><ChannelName>{name}</ChannelName><ChannelColor>{color}</ChannelColor></Entry>'
                      for n, (name, color) in enumerate((("Alexa 488", "#FFC100"), ("DAPI", "#0066FF")), 1))
    harmony_stitched.with_name("index.xml").write_text(
        '<EvaluationInputData xmlns="http://www.perkinelmer.com/Operette/OperetteV6"><Maps><Map>'
        f'{entries}</Map></Maps><Images><Image/></Images></EvaluationInputData>')
    m, ref = mm.MicroReaderManager(harmony_stitched), mm.OperaManager(str(harmony_stitched))
    assert m.metadata["channel_colors"] == ["FFC100", "0066FF"]
    _same_metadata(m, ref)
    m.close()


def test_other_ome_tiffs_keep_the_specified_colours(harmony_stitched, tmp_path):
    other = tmp_path / "other.ome.tiff"
    other.write_bytes(harmony_stitched.read_bytes().replace(b'Manufacturer="Revvity"', b'Manufacturer="Acme123"'))
    m = mm.MicroReaderManager(other)
    assert m.metadata["channel_colors"] == ["00FF00", "0066FF"]  # OME's RGBA
    m.close()


def test_czi_scenes_as_the_zeiss_reader(tmp_path):
    """Position in ZEN's pixel frame (the focus as z), the interval of the experiment, scenes."""
    pyczi = pytest.importorskip("pylibCZIrw.czi")
    pytest.importorskip("bioio")
    from tests.test_zeiss_mosaic import _add_scene_names, _write_metadata, plane_value

    path = tmp_path / "scan.czi"
    with pyczi.create_czi(str(path), exist_ok=True) as f:
        for scene, tiles in {0: [(0, 0), (12, 0)], 1: [(100, 50)]}.items():
            for location in tiles:
                for t in range(2):
                    f.write(np.full((16, 16, 1), plane_value(scene, 0, t, 0, 0), np.uint16),
                            plane={"T": t, "C": 0, "Z": 0}, scene=scene, location=location)
        _write_metadata(f)
    _add_scene_names(path, ["TR1", "P1"])
    for scene in (0, 1):
        m, ref = mm.MicroReaderManager(path, scene_index=scene), mm.ZeissManager(path, scene_index=scene)
        assert m.scenes == list(ref.scenes)
        _same_metadata(m, ref, keys=("translations", "channel_names", "time_increment", "dtype"))
        assert m.metadata["scales"][0] == pytest.approx(ref.metadata["scales"][0])
        m.close()


def test_czi_position_is_micro_readers_when_it_gives_every_axis(tmp_path, monkeypatch):
    """micro-reader after 0.7.2 gives the stage reading with the focus as z; with 0.7.2 (no z,
    or nothing for a scene stitched in ZEN) the position is ZeissManager's, else micro-reader's."""
    from types import SimpleNamespace

    from zarrsmith.microscope_manager import micro_reader_manager as mrm
    from zarrsmith.utils import czi

    asked = []
    monkeypatch.setattr(czi, "scene_position", lambda path, rank, scale: asked.append(rank) or None)
    scene = SimpleNamespace(index={"series": 3})
    m = SimpleNamespace(path=tmp_path / "scan.czi", file=SimpleNamespace(images=[SimpleNamespace(index={"series": 1}),
                                                                                  scene]), image=scene)
    full = {"z": 7.0, "y": 2.0, "x": 3.0}
    assert mrm.CziDetails().position(m, full, (1.0, 0.5, 0.5)) == full
    assert asked == []
    assert mrm.CziDetails().position(m, {"y": 2.0, "x": 3.0}, (1.0, 0.5, 0.5)) == {"y": 2.0, "x": 3.0}  # no aicspylibczi
    assert asked == [1]  # the second scene of the file
    monkeypatch.setattr(czi, "scene_position", lambda path, rank, scale: {"z": 1.0, "y": 0.0, "x": 0.0})
    assert mrm.CziDetails().position(m, None, (1.0, 0.5, 0.5)) == {"z": 1.0, "y": 0.0, "x": 0.0}


def test_tiles_at_the_position_of_each_timepoint():
    """micro-reader after 0.7.2 gives where each timepoint of a tile lies when the stage moved;
    every timepoint is at metadata.position otherwise (and with micro-reader 0.7.2)."""
    from types import SimpleNamespace

    from zarrsmith.mosaic_manager.micro_reader_mosaic_manager import timepoint_positions

    Q = micro_reader.Quantity
    md = SimpleNamespace(position={"x": Q(10.0, "micrometer"), "y": Q(20.0, "micrometer"), "z": Q(1.0, "micrometer")})
    still = {"x": 10.0, "y": 20.0, "z": 1.0}
    assert timepoint_positions(SimpleNamespace(metadata=md))(1) == still  # micro-reader 0.7.2
    assert timepoint_positions(SimpleNamespace(metadata=md, plane_positions=lambda: None))(1) == still
    moved = SimpleNamespace(axes="tcz", at=lambda t: {"x": Q(10.0 + t, "micrometer"), "y": Q(0.02, "millimeter"),
                                                      "z": Q(float("nan"), "micrometer")})
    at = timepoint_positions(SimpleNamespace(metadata=md, plane_positions=lambda: moved))
    assert at(0) == pytest.approx(still)
    assert at(2) == pytest.approx({"x": 12.0, "y": 20.0, "z": 1.0})  # a coordinate not recorded: the first's


def test_the_file_cache_lets_go_of_the_least_recently_read_files(tmp_path, monkeypatch):
    """A process keeps at most MAX_CACHED_FILES files: every one keeps member files open
    (e.g. the TIFFs of a Harmony plate), within the process's limit of open files."""
    from collections import OrderedDict
    from types import SimpleNamespace

    class File:
        def __init__(self, path):
            self.path = path

        def select(self, **index):
            return [(self.path, tuple(index.items()))]

    fake = SimpleNamespace(open=lambda path, **options: File(path), set_decode_threads=lambda n: None)
    monkeypatch.setattr(mru, "require", lambda name: fake)
    monkeypatch.setattr(mru, "MAX_CACHED_FILES", 2)
    monkeypatch.setattr(mru, "_files", OrderedDict())
    monkeypatch.setattr(mru, "_images", {})
    a, b, c = (tmp_path / name for name in "abc")
    file_a = mru.open_file(a)
    mru.image_of(a, None, {"series": 0})
    mru.open_file(b)
    mru.image_of(a, None, {"series": 0})  # a is read again: b is the least recently read
    mru.image_of(b, None, {"series": 1})
    mru.open_file(a)
    mru.open_file(c)
    assert list(mru._files) == [mru._key(a, {}), mru._key(c, {})]
    assert [k[:2] for k in mru._images] == [mru._key(a, {})]  # b's images went with it
    assert mru.open_file(a) is file_a  # read: c is the least recently read now
    mru.open_file(b)
    assert list(mru._files) == [mru._key(a, {}), mru._key(b, {})]


def test_format_details_are_chosen_from_the_path(tmp_path):
    from zarrsmith.microscope_manager import micro_reader_manager as mrm

    position = tmp_path / "Position 3_Settings 1"
    position.mkdir()
    (position / "ome-tiff.companion.ome").write_text("<OME/>")
    (position / "t0001_GFP.tif").write_bytes(b"")
    assert type(mrm.details_for(tmp_path / "a.czi")) is mrm.CziDetails
    assert type(mrm.details_for(tmp_path / "a.vsi")) is mrm.VsiDetails
    assert type(mrm.details_for(tmp_path / "a.ome.tiff")) is mrm.HarmonyStitchedDetails
    assert type(mrm.details_for(position)) is mrm.ViventisDetails
    assert type(mrm.details_for(position / "ome-tiff.companion.ome")) is mrm.ViventisDetails
    assert type(mrm.details_for(tmp_path / "a.nd2")) is mrm.FormatDetails


def test_viventis_and_vsi_details(tmp_path, monkeypatch):
    """Viventis: the stage position of the position folder; VSI: cellSens' position (read with
    slideio, as EvidentManager does), and no slide photograph among the scenes."""
    import json
    from types import SimpleNamespace

    from zarrsmith.microscope_manager import evident_manager, micro_reader_manager as mrm

    position = tmp_path / "Position 3_Settings 1"
    position.mkdir()
    (tmp_path / "Settings").mkdir()
    (tmp_path / "Settings" / "STAGE_PositionSettings.json").write_text(json.dumps(
        [{"PositionX": 8988.5, "PositionY": 198.5, "PositionZ": -1049.0, "Name": "Position 3"}]))
    m = SimpleNamespace(path=position / "ome-tiff.companion.ome")
    assert mrm.ViventisDetails().position(m, None, (1.0, 1.0, 1.0)) == {"z": -1049.0, "y": 198.5, "x": 8988.5}

    asked = []
    monkeypatch.setattr(evident_manager, "vsi_stage_position",
                        lambda path, scene: asked.append((path, scene)) or {"z": 5.0, "y": 1.0, "x": 2.0})
    stage = {"x": micro_reader.Quantity(2.0, "millimeter"), "y": micro_reader.Quantity(-3.0, "micrometer")}
    m = SimpleNamespace(path=tmp_path / "slide.vsi", scene_index=1,
                        image=SimpleNamespace(metadata=SimpleNamespace(stage_position=stage)))
    # slideio installed: its position, with the stage z of a multi-tile acquisition
    assert mrm.VsiDetails().position(m, None, (1.0, 1.0, 1.0)) == {"z": 5.0, "y": 1.0, "x": 2.0}
    assert asked == [(tmp_path / "slide.vsi", 1)]

    def no_slideio(path, scene):
        raise ImportError("slideio")

    # without slideio: micro-reader's stage_position (after 0.7.2), else micro-reader's position
    monkeypatch.setattr(evident_manager, "vsi_stage_position", no_slideio)
    assert mrm.VsiDetails().position(m, None, (1.0, 1.0, 1.0)) == pytest.approx({"y": -3.0, "x": 2000.0})
    m.image.metadata = SimpleNamespace()  # micro-reader 0.7.2
    assert mrm.VsiDetails().position(m, None, (1.0, 1.0, 1.0)) is None
    images = [SimpleNamespace(name="001 C405"), SimpleNamespace(name="002 C405"), SimpleNamespace(name="macro")]
    assert [im.name for im in mrm.VsiDetails().images(m, images)] == ["001 C405", "002 C405"]
