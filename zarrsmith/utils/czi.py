"""Helpers for Zeiss CZI files, shared by the Zeiss readers: metadata, and the subblock directory."""
from __future__ import annotations

import re
import struct
import warnings
from typing import Dict, List, NamedTuple, Optional, Sequence

import numpy as np

from .units import to_micrometers


def czi_has_distance(czi_metadata, axis: str) -> bool:
    """Whether the CZI metadata records the voxel size along ``axis``."""
    node = czi_metadata.find(f"./Metadata/Scaling/Items/Distance[@Id='{axis}']/Value")
    return node is not None and bool(node.text)


def czi_distance(czi_metadata, axis: str, default: Optional[float] = None) -> float:
    """Voxel size along ``axis`` in micrometers (CZI stores meters)."""
    node = czi_metadata.find(f"./Metadata/Scaling/Items/Distance[@Id='{axis}']/Value")
    if node is None or not node.text:
        if default is None:
            raise ValueError(f"CZI metadata has no voxel size for axis {axis}.")
        warnings.warn(f"CZI metadata has no voxel size for axis {axis}; assuming {default}.", stacklevel=3)
        return default
    (um,), _ = to_micrometers((float(node.text),), ("meter",))
    return um


def czi_interval(czi_metadata) -> float:
    """Time between timepoints of the experiment in seconds: the interval of its activated
    ``TimeSeriesSetup``, 1 without one. Every ZEN experiment has a ``TimeSeriesSetup``; one
    without a time series has it ``IsActivated="false"``, often with 0 or a stale interval.
    ``DefaultUnitFormat`` is only the unit ZEN displays it in (60 and ``min`` for 1 minute)."""
    for setup in czi_metadata.iter("TimeSeriesSetup"):
        if (setup.get("IsActivated") or "").strip().lower() != "true":
            continue
        try:
            interval = float(setup.findtext("Interval/TimeSpan/Value") or 0)
        except ValueError:
            continue
        if interval > 0:
            return interval
    return 1.0


#: Focus (stage z) position of a subblock, in its metadata.
FOCUS_POSITION = re.compile(r"<FocusPosition>([^<]*)<")
#: Stage x position of a subblock, in its metadata (none in the first scene of a file stitched in ZEN).
STAGE_X_POSITION = re.compile(r"<StageXPosition>[^<]*\d")


def _scene_centre(path, scene: int) -> Optional[Dict[str, float]]:
    """Stage position (µm) of the centre of scene ``scene`` (its ``Index``) in the XML of the CZI
    at ``path``: ``Positions/Position``, else ``CenterPosition`` (``x,y``), which a scene
    stitched in ZEN keeps. ``None`` without either."""
    try:
        root = read_metadata_xml(path)
    except (OSError, ValueError, SyntaxError, struct.error):  # SyntaxError: unreadable XML
        return None
    for node in root.iterfind("Metadata/Information/Image/Dimensions/S/Scenes/Scene"):
        if node.get("Index") != str(scene):
            continue
        given = node.find("Positions/Position")
        if given is not None:
            values = (given.get("X"), given.get("Y"))
        else:
            values = tuple((node.findtext("CenterPosition") or "").split(","))
        try:
            x, y = (float(v) for v in values)
        except (TypeError, ValueError):
            return None
        return {"y": y, "x": x}
    return None


def scene_position(path, scene_index: int, voxel_zyx: Sequence[float]) -> Optional[Dict[str, float]]:
    """Position (µm) of voxel ``[0, 0, 0]`` of scene ``scene_index`` of a CZI file, or ``None``.

    ``y`` and ``x`` are the corner of the scene's bounding box in the pixel frame of the
    file (the stage position, rounded to a pixel) times the voxel size. This is the frame
    :class:`~zarrsmith.mosaic_manager.ZeissMosaicManager` places its tiles in, so a scene
    read as one image and the fusion of its tiles land at the same position. A file
    stitched in ZEN (*Stitching*) moved that frame to start at its first scene, whose
    subblocks lost their stage position (a scene of one tile keeps it, but is moved too):
    the corner of each of its scenes is the stage position of the scene's centre in the
    XML (``CenterPosition``), less half the scene. ``z`` is the smallest ``FocusPosition`` of
    the first plane of the scene at its first timepoint, less one z step per plane that
    plane lies below the first plane of the file (a plane missing in a stitched scene).
    ``scene_index`` counts the scenes in file order, as bioio does.
    """
    try:
        from aicspylibczi import CziFile

        with open(path, "rb") as f:
            czi = CziFile(f)
            boxes = czi.get_all_scene_bounding_boxes()
            scenes = sorted(boxes)
            if not 0 <= scene_index < len(scenes):
                return None
            scene = scenes[scene_index]
            box = boxes[scene]
            position = {"y": box.y * float(voxel_zyx[1]), "x": box.x * float(voxel_zyx[2])}
            dims = czi.get_dims_shape()

            def first_plane(scene):
                """The first plane of ``scene``, and the XML of its subblocks."""
                ranges = next((r for r in dims if r.get("S", (0, 1))[0] <= scene < r.get("S", (0, 1))[1]), {})
                selection = {axis: ranges[axis][0] for axis in ("Z", "C", "T") if axis in ranges}
                if "S" in ranges:
                    selection["S"] = scene
                return selection, [xml for d, xml in czi.read_subblock_metadata(**selection) if dict(d).get("H", 0) == 0]

            selection, first = first_plane(scene)
            focus = [float(found.group(1)) for xml in first for found in [FOCUS_POSITION.search(xml)] if found]
            # planes above the scene's first, in the file (a plane missing in a stitched scene)
            below = selection.get("Z", 0) - min((r["Z"][0] for r in dims if "Z" in r), default=0)
            opening = first if scene == scenes[0] else first_plane(scenes[0])[1]
        if opening and not any(STAGE_X_POSITION.search(xml) for xml in opening):  # stitched in ZEN
            centre = _scene_centre(path, scene)
            if centre is not None:
                position = {"y": centre["y"] - box.h / 2 * float(voxel_zyx[1]),
                            "x": centre["x"] - box.w / 2 * float(voxel_zyx[2])}
    except Exception as e:  # a missing or unreadable position must not stop the conversion
        warnings.warn(f"Could not read the position of scene {scene_index} of {path}: {e}", stacklevel=2)
        return None
    if focus:
        position["z"] = min(focus) - below * float(voxel_zyx[0])
    return position


# The subblock directory. It says where every plane of every tile is, in the pixel frame of
# the file, so the tiles of a mosaic are found and placed from it alone; their pixels are
# read with micro-reader. Each subblock also carries a small XML document with the stage
# position it was taken at (``FocusPosition``), read only for the subblocks asked for.

#: Size of the header of every segment of the file (id, allocated size, used size).
_SEGMENT_HEADER = 32
#: Part of the file header before ``SubBlockDirectoryPosition``, after the segment header.
_DIRECTORY_POSITION = 52
#: Part of the file header before ``MetadataPosition``, after the segment header.
_METADATA_POSITION = 60
#: Fields of the directory segment before its entries.
_DIRECTORY_HEADER = 128
#: Fields of the metadata segment before its XML (its size, the attachment size, spare bytes).
_METADATA_HEADER = 256
#: Smallest size of the fixed part of a subblock segment (sizes, directory entry, padding).
_SUBBLOCK_HEADER = 256
#: Sizes at the start of a subblock segment: metadata, attachment, data.
_SUBBLOCK_SIZES = struct.Struct("<iiq")
#: Directory entry: schema, pixel type, file position, file part, compression, pyramid
#: type, spare bytes, number of dimensions.
_ENTRY = struct.Struct("<2siqiiB5xi")
#: Dimension of a directory entry: name, start, size, start coordinate, stored size.
_DIMENSION = struct.Struct("<4siifi")

#: Pixel types (as in the directory) that hold one value per pixel.
PIXEL_DTYPES = {0: np.dtype(np.uint8), 1: np.dtype(np.uint16), 2: np.dtype(np.float32), 12: np.dtype(np.uint32)}


class CziSubblock(NamedTuple):
    """One entry of the subblock directory of a CZI file (see :func:`read_directory`)."""

    coords: Dict[str, int]  # start of every dimension but X and Y, e.g. {"S": 0, "M": 3, "T": 1, "C": 2, "Z": 0}
    x: int  # position of the first pixel, in the pixel frame of the file
    y: int
    width: int
    height: int
    pixel_type: int
    compression: int
    level0: bool  # stored at full size, in the first part of the file: not a pyramid level
    position: int  # of its subblock segment
    metadata_offset: int  # of its XML metadata, which comes right before its pixels


def _file_header(f) -> bytes:
    f.seek(0)
    header = f.read(_SEGMENT_HEADER + _METADATA_POSITION + 8)
    if not header.startswith(b"ZISRAWFILE"):
        raise ValueError(f"{getattr(f, 'name', 'the file')} is not a CZI file.")
    return header


def read_directory(path) -> List[CziSubblock]:
    """Every subblock of the CZI file at ``path``, in directory order. Only the directory is read."""
    with open(path, "rb") as f:
        header = _file_header(f)
        directory = struct.unpack_from("<q", header, _SEGMENT_HEADER + _DIRECTORY_POSITION)[0]
        f.seek(directory)
        segment = f.read(_SEGMENT_HEADER + _DIRECTORY_HEADER)
        if not segment.startswith(b"ZISRAWDIRECTORY"):
            raise ValueError(f"{path}: no subblock directory at byte {directory} (a truncated copy?).")
        allocated = struct.unpack_from("<q", segment, 16)[0]
        count = struct.unpack_from("<i", segment, _SEGMENT_HEADER)[0]
        entries = f.read(allocated - _DIRECTORY_HEADER)

    out: List[CziSubblock] = []
    start = 0
    for _ in range(count):
        schema, pixel, position, part, compression, pyramid, n_dims = _ENTRY.unpack_from(entries, start)
        if schema != b"DV":
            raise ValueError(f"{path}: unknown subblock directory entry {schema!r}.")
        stop = start + _ENTRY.size + n_dims * _DIMENSION.size
        coords, box, whole = {}, {}, True
        for name, first, size, _, stored in _DIMENSION.iter_unpack(entries[start + _ENTRY.size : stop]):
            name = name.rstrip(b"\0").decode("cp1252")
            if name in ("X", "Y"):
                box[name] = (first, size)
                whole = whole and size == stored
            else:
                coords[name] = first
        entry_size = stop - start
        start = stop
        out.append(CziSubblock(
            coords=coords, x=box["X"][0], y=box["Y"][0], width=box["X"][1], height=box["Y"][1],
            pixel_type=pixel, compression=compression, level0=whole and pyramid == 0 and part == 0,
            position=position, metadata_offset=position + _SEGMENT_HEADER + max(_SUBBLOCK_HEADER, 16 + entry_size),
        ))
    return out


#: Bytes read at once for the metadata of a subblock: its header and, almost always, all of its XML.
_METADATA_READ = 4096
#: Metadata reads in flight: on a network file system each read waits for the storage, mostly
#: the same time whatever its size, so many run at once.
METADATA_READ_THREADS = 32


def read_subblock_metadata(path, subblocks: Sequence[CziSubblock], threads: int = METADATA_READ_THREADS) -> List[str]:
    """The XML metadata of every subblock of ``subblocks`` (``""`` for one without), in order.

    One small read per subblock, in ``threads`` threads. aicspylibczi's
    ``read_subblock_metadata`` reads the whole subblock, pixels included, through many
    reads: about 15 s per 240 tiles on a network drive, so 20 minutes for the first plane
    of every tile of an 81-timepoint mosaic, against seconds here.
    """
    import threading
    from concurrent.futures import ThreadPoolExecutor

    local = threading.local()
    handles = []

    def read(s: CziSubblock) -> str:
        handle = getattr(local, "handle", None)
        if handle is None:
            handle = local.handle = open(path, "rb", buffering=0)  # unbuffered: no read-ahead
            handles.append(handle)
        start = s.position + _SEGMENT_HEADER  # the sizes, then the directory entry, then the XML
        head = s.metadata_offset - start
        handle.seek(start)
        raw = handle.read(head + _METADATA_READ)
        size = max(_SUBBLOCK_SIZES.unpack_from(raw)[0], 0)
        if head + size > len(raw):
            handle.seek(start)
            raw = handle.read(head + size)
        return raw[head:head + size].decode("utf-8", errors="replace")

    try:
        with ThreadPoolExecutor(max(1, int(threads))) as pool:
            return list(pool.map(read, subblocks))
    finally:
        for handle in handles:
            handle.close()


def read_metadata_xml(path):
    """The XML metadata of the CZI file at ``path`` (its ``ImageDocument`` element)."""
    import xml.etree.ElementTree as ET

    with open(path, "rb") as f:
        header = _file_header(f)
        position = struct.unpack_from("<q", header, _SEGMENT_HEADER + _METADATA_POSITION)[0]
        f.seek(position)
        segment = f.read(_SEGMENT_HEADER + 4)
        if not segment.startswith(b"ZISRAWMETADATA"):
            raise ValueError(f"{path}: no metadata at byte {position} (a truncated copy?).")
        size = struct.unpack_from("<i", segment, _SEGMENT_HEADER)[0]
        f.seek(position + _SEGMENT_HEADER + _METADATA_HEADER)
        xml = f.read(size)
    return ET.fromstring(xml.decode("utf-8", errors="replace").rstrip("\0"))
