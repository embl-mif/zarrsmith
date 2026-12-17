"""Zeiss readers on real (small) CZI files, written by pylibCZIrw when the tests run."""
from __future__ import annotations

import pickle
import struct
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import zarrsmith.microscope_manager as mm
from zarrsmith.cli import zarrsmith as cli
from zarrsmith.mosaic_manager import (LuxendoMosaicManager, MicroReaderMosaicManager, MicroReaderTileArray,
                                      TiffStackArray, WrongReaderError, ZeissMosaicManager, detect_microscope)
from zarrsmith.mosaic_manager import zeiss_mosaic_manager as zeiss
from zarrsmith.utils.czi import CziSubblock, read_directory, read_metadata_xml, read_subblock_metadata

pytest.importorskip("micro_reader")  # zarrsmith[readers]: the tiles' pixels
pytest.importorskip("aicspylibczi")  # ZeissManager
pytest.importorskip("bioio")
pyczi = pytest.importorskip("pylibCZIrw.czi")

SIZE = 16  # pixels of a tile
OVERLAP_X = 12  # x of the second tile of scene 0
LAYOUT = {0: [(0, 0), (OVERLAP_X, 0)], 1: [(100, 50)]}  # scene -> pixel position (x, y) of its tiles


def plane_value(scene, m, t, c, z):
    """Every pixel of a plane has this value, so a test can tell which plane it read."""
    return 1000 * (scene + 1) + 100 * m + 10 * t + 2 * c + z + 1


def _write_metadata(f):
    f.write_metadata("test", channel_names={0: "A", 1: "B"}, scale_x=2e-7, scale_y=2e-7, scale_z=1e-6)


def _add_scene_names(path, names):
    """Name the scenes, as ZEN does: bioio-czi needs it and pylibCZIrw does not write it.

    The metadata is rewritten as a new segment at the end of the file, and the file
    header (``MetadataPosition``, at byte 92) points to it.
    """
    with open(path, "r+b") as f:
        f.seek(92)
        position = struct.unpack("<q", f.read(8))[0]
        f.seek(position + 32)
        size = struct.unpack("<i", f.read(4))[0]
        f.seek(position + 32 + 256)
        xml = f.read(size).decode("utf-8")
        scenes = "".join(f'<Scene Index="{i}" Name="{n}"/>' for i, n in enumerate(names))
        xml = xml.replace("<Dimensions>", f"<Dimensions><S><Scenes>{scenes}</Scenes></S>", 1).encode("utf-8")
        data = struct.pack("<ii", len(xml), 0) + bytes(248) + xml
        allocated = len(data) + (-len(data) % 32)
        end = f.seek(0, 2)
        new = end + (-end % 32)  # segments start on 32 bytes
        f.seek(new)
        f.write(b"ZISRAWMETADATA\0\0" + struct.pack("<qq", allocated, len(data)) + data.ljust(allocated, b"\0"))
        f.seek(92)
        f.write(struct.pack("<q", new))


@pytest.fixture(scope="module")
def czi_path(tmp_path_factory):
    """2 timepoints, 2 channels, 2 planes; scene 0 has 2 overlapping tiles, scene 1 has one."""
    path = tmp_path_factory.mktemp("zeiss") / "tile_scan.czi"
    with pyczi.create_czi(str(path), exist_ok=True) as f:
        for t in range(2):
            for scene, positions in LAYOUT.items():
                for m, location in enumerate(positions):
                    for c in range(2):
                        for z in range(2):
                            plane = np.full((SIZE, SIZE, 1), plane_value(scene, m, t, c, z), np.uint16)
                            f.write(plane, plane={"T": t, "C": c, "Z": z}, scene=scene, location=location)
        _write_metadata(f)
    _add_scene_names(path, ["TR1", "P1"])
    return path


@pytest.fixture(scope="module")
def single_path(tmp_path_factory):
    """One image without tiles: 2 channels, 2 planes."""
    path = tmp_path_factory.mktemp("zeiss") / "single.czi"
    with pyczi.create_czi(str(path), exist_ok=True) as f:
        for c in range(2):
            for z in range(2):
                plane = np.full((SIZE, SIZE, 1), plane_value(0, 0, 0, c, z), np.uint16)
                f.write(plane, plane={"T": 0, "C": c, "Z": z}, scene=0)
        _write_metadata(f)
    _add_scene_names(path, ["P1"])
    return path


# ---------------------------------------------------------------------------
# reader
# ---------------------------------------------------------------------------

def test_czi_is_detected_and_refused_by_other_readers(czi_path):
    assert detect_microscope(czi_path) == "zeiss"
    with pytest.raises(WrongReaderError) as e:
        LuxendoMosaicManager(czi_path)
    assert e.value.detected == "zeiss"


def test_tiles_of_every_scene_timepoint_and_channel(czi_path):
    mosaic = ZeissMosaicManager(czi_path)
    assert len(mosaic.tiles) == 3 * 2 * 2
    assert mosaic.channels == ["A", "B"]
    assert mosaic.timepoints == [0, 1]
    assert mosaic.fields == ["scene0_TR1", "scene1_P1"]  # one field per scene, in acquisition order
    assert {t.attrs["stack"] for t in mosaic.field_tiles("scene0_TR1")} == {"scene0_TR1-m00", "scene0_TR1-m01"}
    assert len(mosaic.positions) == 3 * 2
    t = mosaic.select(channel="B", timepoint=1, stack="scene0_TR1-m01")[0]
    assert mosaic.tile_id(t) == "B/scene0_TR1-m01"
    assert t.shape == (2, SIZE, SIZE)
    assert t.dtype == np.uint16
    assert t.voxel_size == pytest.approx((1.0, 0.2, 0.2))
    assert t.origin[1:] == pytest.approx((0.0, OVERLAP_X * 0.2))


def test_tiles_read_their_own_planes(czi_path):
    mosaic = ZeissMosaicManager(czi_path)
    for tile in mosaic.tiles:
        a = tile.attrs
        c = mosaic.channels.index(tile.channel)
        expected = [plane_value(a["scene"], a["mosaic_index"], tile.timepoint, c, z) for z in range(2)]
        assert np.asarray(tile.data[:]).max(axis=(1, 2)).tolist() == expected
        assert np.asarray(tile.data[1, 2:4, 3:6]).shape == (2, 3)


def test_tile_data_is_picklable_and_displayed_per_plane(czi_path):
    mosaic = ZeissMosaicManager(czi_path)
    t = mosaic.tiles[0]
    assert isinstance(t.data, MicroReaderTileArray) and t.data.picklable
    assert t.attrs["index"] == {"series": 0, "tile": 0}
    copy = pickle.loads(pickle.dumps(t.data))
    np.testing.assert_array_equal(copy[:], t.data[:])
    assert mosaic._lazy(t).chunksize == (1, SIZE, SIZE)


def test_legacy_zeiss_reader_is_a_micro_reader_mosaic(czi_path):
    """The `zeiss` reader is kept, on micro-reader; it reads CZI files only."""
    assert issubclass(ZeissMosaicManager, MicroReaderMosaicManager)
    assert not ZeissMosaicManager.reads_any_layout
    mosaic = ZeissMosaicManager(czi_path)
    assert mosaic.file.format == "czi"
    mosaic.close()
    assert mosaic._open_files == []


def test_missing_plane_is_read_as_zeros(tmp_path):
    path = tmp_path / "gap.czi"
    with pyczi.create_czi(str(path), exist_ok=True) as f:
        for m, location in enumerate(LAYOUT[0]):
            for z in range(2):
                if (m, z) != (1, 1):  # the second plane of the second tile was not written
                    f.write(np.full((SIZE, SIZE, 1), plane_value(0, m, 0, 0, z), np.uint16),
                            plane={"T": 0, "C": 0, "Z": z}, scene=0, location=location)
        _write_metadata(f)
    tile = ZeissMosaicManager(path).select(mosaic_index=1)[0]
    assert tile.data[0].max() == plane_value(0, 1, 0, 0, 0)
    assert tile.data[1].max() == 0


@pytest.mark.parametrize("read_at_once", [4096, 1])  # the XML in the first read, or longer than it
def test_subblock_metadata_is_read_directly(czi_path, monkeypatch, read_at_once):
    """The metadata XML of every plane, as aicspylibczi gives it, without reading the pixels."""
    from aicspylibczi import CziFile

    from zarrsmith.utils import czi

    monkeypatch.setattr(czi, "_METADATA_READ", read_at_once)
    subblocks = read_directory(czi_path)
    direct = {tuple(sorted(s.coords.items())): xml
              for s, xml in zip(subblocks, read_subblock_metadata(czi_path, subblocks, threads=4))}
    with open(czi_path, "rb") as f:
        library = {tuple(sorted((k, v) for k, v in dict(d).items() if k not in ("X", "Y"))): xml
                   for d, xml in CziFile(f).read_subblock_metadata()}
    assert len(direct) == len(subblocks)
    assert direct == {k: library[k] for k in direct}


def test_focus_positions_do_not_read_whole_subblocks(czi_path, monkeypatch):
    """aicspylibczi reads a whole subblock to give its metadata: 20 minutes for an 81-timepoint mosaic
    on a network drive. The planes are read directly; their FocusPosition places the tiles in z."""
    from aicspylibczi import CziFile

    def refuse(*args, **kwargs):
        raise AssertionError("read through aicspylibczi")

    monkeypatch.setattr(CziFile, "read_subblock_metadata", refuse)
    real = zeiss.read_subblock_metadata
    calls = []

    def with_focus(path, subblocks, *a, **k):
        calls.append(len(subblocks))
        return [f"<METADATA><Tags><FocusPosition>{10.0 + i}</FocusPosition></Tags></METADATA>{xml}"
                for i, xml in enumerate(real(path, subblocks, *a, **k))]

    monkeypatch.setattr(zeiss, "read_subblock_metadata", with_focus)
    mosaic = ZeissMosaicManager(czi_path)
    assert calls == [3 * 2]  # plane 0 of channel 0 of every tile and timepoint, in one call
    assert sorted({t.origin[0] for t in mosaic.tiles}) == [10.0 + i for i in range(6)]


def _write_scan(path, dtype=np.uint16, compression=None):
    """Two tiles of one scene, 2 channels, 2 planes, in which both bytes of a 16-bit pixel
    vary (so that hi-lo packing matters); returns ``{(m, c, z): plane}``."""
    limit = 256 if dtype == np.uint8 else 2**16
    expected = {}
    with pyczi.create_czi(str(path), exist_ok=True, compression_options=compression) as f:
        for m, location in enumerate(LAYOUT[0]):
            for c in range(2):
                for z in range(2):
                    values = (np.arange(SIZE * SIZE) * 251 + 7 * m + 11 * c + 13 * z) % limit
                    plane = values.astype(dtype).reshape(SIZE, SIZE, 1)
                    f.write(plane, plane={"T": 0, "C": c, "Z": z}, scene=0, location=location)
                    expected[m, c, z] = plane[..., 0]
        _write_metadata(f)
    return expected


@pytest.mark.parametrize("dtype, compression, mode", [
    (np.uint16, None, 0),
    (np.uint8, None, 0),
    (np.float32, None, 0),
    (np.uint16, "zstd0:ExplicitLevel=1", 5),
    (np.uint16, "zstd1:ExplicitLevel=1", 6),
    (np.uint8, "zstd1:ExplicitLevel=1", 6),
    (np.uint16, "zstd1:ExplicitLevel=1;PreProcess=HiLoByteUnpack", 6),
])
def test_planes_are_read_with_micro_reader(tmp_path, dtype, compression, mode):
    """The pixels written, and those of aicspylibczi, whatever the compression."""
    from aicspylibczi import CziFile

    path = tmp_path / "scan.czi"
    expected = _write_scan(path, dtype, compression)
    assert {s.compression for s in read_directory(path)} == {mode}
    with open(path, "rb") as f:
        library = {k: CziFile(f).read_image(S=0, M=k[0], T=0, C=k[1], Z=k[2])[0].reshape(SIZE, SIZE) for k in expected}
    mosaic = ZeissMosaicManager(path)
    for tile in mosaic.tiles:
        m, c = tile.attrs["mosaic_index"], mosaic.channels.index(tile.channel)
        planes = np.asarray(pickle.loads(pickle.dumps(tile.data))[:])
        assert planes.dtype == dtype
        for z in range(2):
            np.testing.assert_array_equal(planes[z], expected[m, c, z])
            np.testing.assert_array_equal(planes[z], library[m, c, z])
        assert tile.data[0].flags.writeable  # like the planes of aicspylibczi


def test_hi_lo_packing_is_exercised(tmp_path):
    """The file of the hi-lo case above does pack the bytes: its zstd header says so."""
    path = tmp_path / "scan.czi"
    _write_scan(path, compression="zstd1:ExplicitLevel=1;PreProcess=HiLoByteUnpack")
    s = read_directory(path)[0]
    with open(path, "rb") as f:
        f.seek(s.position + 32)
        metadata = struct.unpack("<i", f.read(4))[0]
        f.seek(s.metadata_offset + metadata)
        assert f.read(3) == b"\x03\x01\x01"


def _patch_entries(path, offset, value):
    """Write the 32-bit ``value`` at ``offset`` in every directory entry of the file (7 dimensions each)."""
    with open(path, "r+b") as f:
        f.seek(84)
        directory = struct.unpack("<q", f.read(8))[0]
        f.seek(directory + 32)
        count = struct.unpack("<i", f.read(4))[0]
        for i in range(count):
            f.seek(directory + 160 + i * (32 + 7 * 20) + offset)
            f.write(struct.pack("<i", value))


def test_directory_gives_every_tile_and_its_box(tmp_path):
    path = tmp_path / "scan.czi"
    _write_scan(path)
    subblocks = read_directory(path)
    assert len(subblocks) == 2 * 2 * 2 and all(s.level0 for s in subblocks)
    assert {(s.coords["M"], s.x, s.y, s.width, s.height) for s in subblocks} == \
        {(m, x, y, SIZE, SIZE) for m, (x, y) in enumerate(LAYOUT[0])}
    assert {tuple(sorted(s.coords)) for s in subblocks} == {("C", "M", "S", "T", "Z")}
    xmls = read_subblock_metadata(path, subblocks[:3])
    assert len(xmls) == 3 and all(isinstance(x, str) for x in xmls)
    assert read_metadata_xml(path).tag == "ImageDocument"


@pytest.mark.parametrize("offset, value", [
    (14, 1),  # in another part of a split file
    (22, 1),  # a pyramid level
    (32 + 16, SIZE // 2),  # X (the first dimension) stored smaller than it covers: a pyramid level
])
def test_pyramid_levels_and_other_parts_are_not_tiles(tmp_path, offset, value):
    path = tmp_path / "scan.czi"
    _write_scan(path)
    _patch_entries(path, offset, value)
    assert not any(s.level0 for s in read_directory(path))


def test_not_a_czi_file_is_refused(tmp_path):
    path = tmp_path / "scan.czi"
    path.write_bytes(b"\0" * 128)
    with pytest.raises(ValueError, match="not a CZI file"):
        read_directory(path)


def test_tile_array_slicing(czi_path):
    """numpy-style slicing: ints, slices with steps, index arrays, Ellipsis."""
    tile = ZeissMosaicManager(czi_path).select(channel="B", timepoint=1, stack="scene0_TR1-m01")[0]
    whole = np.asarray(tile.data[:])
    for key in [(1,), (slice(None), 3), (0, slice(2, 9, 3), slice(None, None, -2)), (Ellipsis, 4),
                ([1, 0], slice(1, 5)), (slice(5, 2),), (-1, -1, -1)]:
        np.testing.assert_array_equal(np.asarray(tile.data[key]), whole[key])
    with pytest.raises(IndexError):
        tile.data[2]


def test_tile_array_planes_and_transform(czi_path):
    """A view picks planes of the image (``None``: zeros) and corrects whole planes, then crops."""
    first = ZeissMosaicManager(czi_path).select(channel="A", timepoint=0, stack="scene0_TR1-m00")[0].data
    view = MicroReaderTileArray(first.path, first.options, first.index, first.t, first.c, (3, SIZE, SIZE),
                                np.uint16, planes=[1, None, 0], transform=lambda p: p * 2.0 + 0.4)
    data = np.asarray(view[:, 1:3])
    assert data.shape == (3, 2, SIZE)
    assert data[0].max() == 2 * plane_value(0, 0, 0, 0, 1)
    assert data[1].max() == 0  # missing: not transformed
    assert data[2].min() == 2 * plane_value(0, 0, 0, 0, 0)
    view.prefetch(2)  # read ahead, whole and corrected; the next read of plane 2 uses it
    assert view._ready is not None and view._ready[0] == 2
    np.testing.assert_array_equal(view[2, 4:6], np.full((2, SIZE), 2 * plane_value(0, 0, 0, 0, 0)))
    assert view._ready is None
    with pytest.raises(ValueError, match="does not match"):
        MicroReaderTileArray(first.path, first.options, first.index, 0, 0, (2, SIZE, SIZE), np.uint16, planes=[0])


def test_scene_index_loads_one_scene(czi_path):
    assert ZeissMosaicManager(czi_path, scene_index=1).fields == ["scene1_P1"]
    with pytest.raises(ValueError, match=r"Invalid scene index 7.*\[0, 1\]"):
        ZeissMosaicManager(czi_path, scene_index=7)


@pytest.mark.parametrize("scene_index", [None, 0])
def test_file_without_tiles_is_one_tile_per_channel(single_path, scene_index):
    mosaic = ZeissMosaicManager(single_path, scene_index=scene_index)
    assert [(t.channel, t.field, t.attrs["stack"]) for t in mosaic.tiles] ==         [("A", "scene0_P1", "scene0_P1-m00"), ("B", "scene0_P1", "scene0_P1-m00")]
    assert mosaic.tiles[1].data[1].max() == plane_value(0, 0, 0, 1, 1)


@pytest.mark.parametrize("scene_index", [None, 0])
def test_file_without_scenes_or_tiles(tmp_path, monkeypatch, scene_index):
    """No S and no M dimension, as a single Airyscan image."""
    path = tmp_path / "plain.czi"
    with pyczi.create_czi(str(path), exist_ok=True) as f:
        f.write(np.full((SIZE, SIZE, 1), 7, np.uint16), plane={"T": 0, "C": 0, "Z": 0}, location=(30, 20))
        _write_metadata(f)
    plain = [s._replace(coords={k: v for k, v in s.coords.items() if k not in "SM"}) for s in read_directory(path)]
    monkeypatch.setattr(zeiss, "read_directory", lambda p: plain)  # pylibCZIrw always writes S and M
    mosaic = ZeissMosaicManager(path, scene_index=scene_index)
    tile, = mosaic.tiles
    assert tile.attrs["stack"] == "m00"
    assert tile.origin[1:] == pytest.approx((20 * 0.2, 30 * 0.2))
    assert tile.data[:].min() == 7
    out = tmp_path / "fused.ome.zarr"
    mosaic.fuse(out, levels=1, workers=1)
    assert np.asarray(mm.ZarrManager(out).data[0]).squeeze().shape == (SIZE, SIZE)


def test_plane_stored_in_pieces_is_one_box():
    """Subblocks of one plane without an M index: the box covers them all."""
    piece = CziSubblock({"C": 0, "Z": 0}, 10, 5, 8, 8, 1, 0, True, 0, 0)
    stacks = zeiss.czi_stacks([piece, piece._replace(x=18, y=3)])
    box = stacks[None, 0, 0, 0]["boxes"][0]
    assert (box.x, box.y, box.width, box.height) == (10, 3, 16, 10)


def test_folder_is_refused(tmp_path):
    with pytest.raises(FileNotFoundError, match=r"one \.czi file"):
        ZeissMosaicManager(tmp_path)


def test_names_from_the_metadata():
    md = ET.fromstring(
        "<ImageDocument><Metadata><Information><Image><Dimensions>"
        "<Channels><Channel Id='Channel:0' Name='AF488'/><Channel Id='Channel:1' Name='AF488'/><Channel Id='Channel:2'/>"
        "</Channels>"
        "<S><Scenes><Scene Index='0' Name='Tile Region 1'/><Scene Index='1' Name='P1'/><Scene Index='2'/></Scenes></S>"
        "</Dimensions></Image></Information></Metadata></ImageDocument>")
    assert zeiss.channel_names(md, [0, 1, 2, 3]) == {0: "AF488 (C0)", 1: "AF488 (C1)", 2: "Channel:2", 3: "C3"}
    names = zeiss.scene_names(md)
    assert names == {0: "Tile Region 1", 1: "P1", 2: None}
    assert [zeiss.field_name(s, n) for s, n in names.items()] == ["scene0_Tile_Region_1", "scene1_P1", "scene2"]


def test_z_origin_is_the_focus_position_of_the_tile(monkeypatch):
    xml = "<METADATA><Tags><StageXPosition>1</StageXPosition><FocusPosition>+0000012.5000</FocusPosition></Tags></METADATA>"
    stacks = {(0, 1, 2, 0): {"boxes": {0: "m1"}}, (0, 2, 2, 0): {"boxes": {0: "m2"}},
              (0, 1, 2, 1): {"boxes": {0: "other channel"}}, (0, 3, 2, 0): {"boxes": {1: "other plane"}}}
    asked = []
    monkeypatch.setattr(zeiss, "read_subblock_metadata",
                        lambda path, subblocks: asked.extend(subblocks) or [xml if s == "m1" else "<METADATA />"
                                                                            for s in subblocks])
    assert zeiss.focus_positions("f.czi", stacks, 0, 0) == {(0, 1, 2): 12.5}
    assert asked == ["m1", "m2"]  # one subblock per tile: plane 0 of channel 0


def test_planes_in_their_own_boxes_or_in_one_box():
    """micro-reader after 0.7.2 reads each plane of a tile that moved in its own box, as
    large as the largest; 0.7.2 and before one box around them all."""
    def box(x, y, width=100, height=80):
        return CziSubblock({}, x, y, width, height, 1, 0, True, 0, 0)

    moved = {(0, 0, 0, 0): {"boxes": {0: box(0, 0)}}, (0, 0, 1, 0): {"boxes": {0: box(-2, 3)}}}
    assert zeiss.reads_planes_in_own_boxes(SimpleNamespace(shape=(2, 1, 1, 80, 100)), moved)
    assert not zeiss.reads_planes_in_own_boxes(SimpleNamespace(shape=(2, 1, 1, 83, 102)), moved)
    still = {(0, 0, t, 0): {"boxes": {0: box(5, 5)}} for t in range(2)}
    assert not zeiss.reads_planes_in_own_boxes(SimpleNamespace(shape=(2, 1, 1, 80, 100)), still)
    assert not zeiss.reads_planes_in_own_boxes(SimpleNamespace(shape=(1, 1, 1, 80, 100)), {})


def test_tiles_that_move_between_timepoints(tmp_path):
    """Each timepoint of a tile that moved reads its own pixels, whether micro-reader gives
    the tile one box for every timepoint (0.7.2) or one for each (later)."""
    path = tmp_path / "drift.czi"
    where = {(0, 0): (0, 0), (0, 1): (3, 2), (1, 0): (OVERLAP_X, 0), (1, 1): (OVERLAP_X - 2, 5)}  # (m, t) -> (x, y)
    with pyczi.create_czi(str(path), exist_ok=True) as f:
        for (m, t), location in where.items():
            plane = np.arange(SIZE * SIZE, dtype=np.uint16).reshape(SIZE, SIZE, 1) + plane_value(0, m, t, 0, 0)
            f.write(plane, plane={"T": t, "C": 0, "Z": 0}, scene=0, location=location)
        _write_metadata(f)
    mosaic = ZeissMosaicManager(path)
    for tile in mosaic.tiles:
        m, t = tile.attrs["mosaic_index"], tile.timepoint
        x, y = where[m, t]
        assert tile.shape == (1, SIZE, SIZE)
        assert tile.origin[1:] == pytest.approx((y * 0.2, x * 0.2))
        expected = np.arange(SIZE * SIZE).reshape(SIZE, SIZE) + plane_value(0, m, t, 0, 0)
        np.testing.assert_array_equal(tile.data[0], expected)


def test_scenes_of_one_tile_are_accepted(tmp_path):
    """One image per scene (single positions, or ZEN's Stitching): M is 0 in every scene."""
    path = tmp_path / "stitched.czi"
    with pyczi.create_czi(str(path), exist_ok=True) as f:
        for scene, location in enumerate([(0, 0), (100, 50)]):
            f.write(np.full((SIZE, SIZE, 1), scene + 1, np.uint16), plane={"T": 0, "C": 0, "Z": 0}, scene=scene,
                    location=location)
        _write_metadata(f)
    assert {s.coords.get("M", 0) for s in read_directory(path)} == {0}
    for reader in (ZeissMosaicManager, MicroReaderMosaicManager):
        mosaic = reader(path)
        assert mosaic.fields == ["scene0", "scene1"]
        assert [int(t.data[:].min()) for t in mosaic.tiles] == [1, 2]
        assert mosaic.tiles[1].origin[1:] == pytest.approx((50 * 0.2, 100 * 0.2))


def test_plane_stacks_share_their_reading_code(tmp_path):
    """The base class moved out of TiffStackArray: a missing plane still reads as zeros."""
    data = TiffStackArray([None, None], (2, 3, 4), np.uint16)
    assert data[:].shape == (2, 3, 4) and data[1].max() == 0
    assert pickle.loads(pickle.dumps(data)).shape == (2, 3, 4)


# ---------------------------------------------------------------------------
# fusion
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("workers", [1, 2])
def test_fuse_timelapse_of_one_scene(czi_path, tmp_path, workers):
    mosaic = ZeissMosaicManager(czi_path)
    out = tmp_path / "fused.ome.zarr"
    mosaic.fuse(out, field="scene0_TR1", blend="max", levels=1, workers=workers)

    z = mm.ZarrManager(out)
    assert z.metadata["axes"] == "tczyx"
    data = np.asarray(z.data[0])
    assert data.shape == (2, 2, 2, SIZE, OVERLAP_X + SIZE)
    for t in range(2):
        for c in range(2):
            for k in range(2):
                assert data[t, c, k, 5, 0] == plane_value(0, 0, t, c, k)
                assert data[t, c, k, 5, -1] == plane_value(0, 1, t, c, k)


def test_command_line_scene_index_and_auto_detection(czi_path, tmp_path):
    out = tmp_path / "scene1.ome.zarr"
    assert cli.mosaic_convert(czi_path, out, scene_index=1, timepoints=[1]) is True
    data = np.asarray(mm.ZarrManager(out).data[0])
    assert data.squeeze()[0, 0, 0, 0] == plane_value(1, 0, 1, 0, 0)


# ---------------------------------------------------------------------------
# ZeissManager: opens a real file, unlike a mocked reader
# ---------------------------------------------------------------------------

def test_zeiss_manager_opens_a_czi_file(single_path):
    m = mm.ZeissManager(single_path)
    assert m.data[0].shape == (1, 2, 2, SIZE, SIZE)
    assert m.chunks == (1, 1, 1, SIZE, SIZE)  # one chunk per plane
    assert list(m.scenes) == ["P1"]
    assert np.asarray(m.data[0][0, 1, 1]).max() == plane_value(0, 0, 0, 1, 1)
    assert m.metadata["scales"][0] == pytest.approx((1.0, 0.2, 0.2))


def test_zeiss_manager_stitches_every_scene_of_a_tile_scan(czi_path):
    m = mm.ZeissManager(czi_path)
    assert list(m.scenes) == ["TR1", "P1"]
    assert m.data[0].shape == (2, 2, 2, SIZE, OVERLAP_X + SIZE)
    assert np.asarray(m.data[0][1, 1, 0, 5, 0]) == plane_value(0, 0, 1, 1, 0)
    assert np.asarray(m.data[0][1, 1, 0, 5, -1]) == plane_value(0, 1, 1, 1, 0)
    m.chunks = None
    m.read(scene_index=1)
    assert m.data[0].shape == (2, 2, 2, SIZE, SIZE)
    assert np.asarray(m.data[0][0, 0, 1]).max() == plane_value(1, 0, 0, 0, 1)


@pytest.mark.parametrize("scene_index, width", [(None, OVERLAP_X + SIZE), (0, OVERLAP_X + SIZE), (1, SIZE)])
def test_convert_defaults_to_the_first_scene(czi_path, tmp_path, scene_index, width):
    out = tmp_path / "converted.ome.zarr"
    cli.zarr_convert(czi_path, out, microscope="zeiss", scene_index=scene_index)
    assert mm.ZarrManager(out).data[0].shape[-1] == width


def test_convert_a_file_with_one_scene(single_path, tmp_path):
    out = tmp_path / "converted.ome.zarr"
    cli.zarr_convert(single_path, out, microscope="zeiss")
    assert mm.ZarrManager(out).data[0].shape[-2:] == (SIZE, SIZE)


@pytest.fixture
def converter(monkeypatch):
    pytest.importorskip("napari")
    from napari.components import ViewerModel
    from qtpy.QtWidgets import QApplication

    from zarrsmith.napari import _convert_widget as convert_module

    QApplication.instance() or QApplication([])
    # The plugin redirects stdout/stderr into its log box; undo that after the test.
    monkeypatch.setattr(sys, "stdout", sys.stdout)
    monkeypatch.setattr(sys, "stderr", sys.stderr)
    viewer = ViewerModel()
    monkeypatch.setattr(convert_module, "current_viewer", lambda: viewer)
    widget = convert_module.convert_widget()
    widget.viewer = viewer
    yield widget
    widget.close()


def test_converter_follows_the_scene(converter, czi_path, tmp_path):
    load, convert = converter.visualize_widget, converter.convert_widget
    load.file_format.value = "zeiss"
    load.input_path.value = czi_path
    assert load.scene_index.max == 1  # this file has 2 scenes
    assert convert.x_range.max == OVERLAP_X + SIZE - 1

    load()
    assert converter.viewer.layers[0].data.shape[-1] == OVERLAP_X + SIZE

    typed = tmp_path / "mine.zarr"
    convert.output_path.value = typed
    load.scene_index.value = 1
    assert convert.x_range.max == SIZE - 1
    assert convert.x_range.value == (0, SIZE - 1)  # not the crop of the other scene
    assert f"x {SIZE} x {SIZE} px" in converter.output_label.text()
    assert Path(convert.output_path.value) == typed

    load()
    layer = next(l for l in converter.viewer.layers if l.name not in ("XY-ROI", "Zrange"))
    assert layer.data.shape[-1] == SIZE
    assert np.asarray(layer.data[0][0, 0]).max() == plane_value(1, 0, 0, 0, 0)

    load.scene_index.value = 0
    assert convert.x_range.max == OVERLAP_X + SIZE - 1


def test_converter_output_follows_the_scene_until_typed(converter, czi_path, single_path, tmp_path):
    load, convert = converter.visualize_widget, converter.convert_widget
    load.file_format.value = "zeiss"
    load.input_path.value = czi_path
    assert Path(convert.output_path.value) == czi_path.parent / "tile_scan_TR1.zarr"
    load.scene_index.value = 1
    assert Path(convert.output_path.value) == czi_path.parent / "tile_scan_P1.zarr"

    typed = tmp_path / "mine.zarr"
    convert.output_path.value = typed
    load.scene_index.value = 0
    assert Path(convert.output_path.value) == typed

    load.input_path.value = single_path  # one scene: no tag; a new file names its output again
    assert Path(convert.output_path.value) == single_path.parent / "single.zarr"


def test_converter_scene_is_limited_to_the_new_file(converter, czi_path, single_path):
    load, convert = converter.visualize_widget, converter.convert_widget
    load.file_format.value = "zeiss"
    load.input_path.value = czi_path
    load.scene_index.value = 1
    load.input_path.value = single_path  # has no scene 1
    assert load.scene_index.value == 0 and load.scene_index.max == 0
    assert convert.x_range.max == SIZE - 1


def test_zeiss_interval_is_in_seconds_whatever_unit_zen_displays(single_path):
    m = mm.ZeissManager(single_path)
    md = ET.fromstring(
        "<ImageDocument><Metadata>"
        "<Scaling><Items><Distance Id='X'><Value>2e-7</Value></Distance><Distance Id='Y'><Value>2e-7</Value></Distance>"
        "<Distance Id='Z'><Value>1e-6</Value></Distance></Items></Scaling>"
        "<TimeSeriesSetup IsActivated='true'><Interval><TimeSpan><Value>60</Value><DefaultUnitFormat>min</DefaultUnitFormat></TimeSpan>"
        "</Interval></TimeSeriesSetup></Metadata></ImageDocument>")
    m._image = SimpleNamespace(metadata=md, channel_names=["A", "B"])
    parsed = m._parse_metadata()
    assert parsed["time_increment"] == 60
    assert parsed["time_increment_unit"] == "second"
