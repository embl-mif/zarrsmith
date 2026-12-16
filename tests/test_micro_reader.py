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


def test_luxendo_acquisitions_are_read_by_zarrsmith(tmp_path):
    """micro-reader has no Luxendo positions and refuses stacks split into tiles: the
    zarrsmith reader scans them, and the tiles are the same."""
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
                        lambda path, scene: asked.append((path, scene)) or {"y": 1.0, "x": 2.0})
    m = SimpleNamespace(path=tmp_path / "slide.vsi", scene_index=1)
    assert mrm.VsiDetails().position(m, None, (1.0, 1.0, 1.0)) == {"y": 1.0, "x": 2.0}
    assert asked == [(tmp_path / "slide.vsi", 1)]
    images = [SimpleNamespace(name="001 C405"), SimpleNamespace(name="002 C405"), SimpleNamespace(name="macro")]
    assert [im.name for im in mrm.VsiDetails().images(m, images)] == ["001 C405", "002 C405"]
