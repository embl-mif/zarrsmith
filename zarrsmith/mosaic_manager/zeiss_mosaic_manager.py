from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..utils.axes import UNRECORDED_SCALE_KEY
from ..utils.czi import FOCUS_POSITION as _FOCUS
from ..utils.czi import (PIXEL_DTYPES, CziSubblock, czi_distance, czi_has_distance, read_directory,
                         read_metadata_xml, read_subblock_metadata)
from ..utils.micro_reader import MicroReaderTileArray
from .micro_reader_mosaic_manager import (MicroReaderMosaicManager, micrometres, records_positions_per_timepoint,
                                          unique_names)
from .tile import Tile

logger = logging.getLogger("zarrsmith")


def scene_names(czi_metadata) -> Dict[int, str]:
    """``{scene index: name}`` of a CZI file (names may be missing)."""
    return {int(s.get("Index")): s.get("Name")
            for s in czi_metadata.findall(".//Dimensions/S/Scenes/Scene") if s.get("Index") is not None}


def channel_names(czi_metadata, indices) -> Dict[int, str]:
    """``{channel index: name}`` for ``indices``, unique so that channels are not fused together."""
    found = czi_metadata.findall(".//Information/Image/Dimensions/Channels/Channel")
    return unique_names({c: (found[c].get("Name") or found[c].get("Id")) if c < len(found) else None
                         for c in indices})


def field_name(scene: int, name: Optional[str]) -> str:
    """``scene0_TR1``: the index keeps the acquisition order and spaces are not allowed
    in field names, which the command line and batch CSV separate with spaces."""
    return f"scene{scene}_{re.sub(r'[^A-Za-z0-9._-]+', '_', name)}" if name else f"scene{scene}"




def czi_stacks(subblocks: Sequence[CziSubblock]) -> Dict[Tuple, dict]:
    """``{(scene, m, t, c): {"coords": ..., "boxes": {z: subblock}}}``, from the directory of the file."""
    stacks: Dict[Tuple, dict] = {}
    for s in subblocks:
        d = s.coords
        if d.get("H", 0) != 0:  # phases are not supported: the first one is used
            continue
        key = (d.get("S"), d.get("M", 0), d.get("T", 0), d.get("C", 0))
        stack = stacks.setdefault(key, {"coords": {k: v for k, v in d.items() if k != "Z"}, "boxes": {}})
        z = d.get("Z", 0)
        stack["boxes"][z] = _union(stack["boxes"][z], s) if z in stack["boxes"] else s
    return stacks


def _union(a: CziSubblock, b: CziSubblock) -> CziSubblock:
    """``a`` with the box of both: a plane of one image stored in several pieces (no ``M``)."""
    x, y = min(a.x, b.x), min(a.y, b.y)
    return a._replace(x=x, y=y, width=max(a.x + a.width, b.x + b.width) - x,
                      height=max(a.y + a.height, b.y + b.height) - y)


def reads_planes_in_own_boxes(image, stacks: Dict[Tuple, dict]) -> bool:
    """Whether micro-reader reads each plane of a tile in its own box (after 0.7.2, for a
    tile whose stage moved between timepoints), not in one box around all of its planes
    (0.7.2 and before). Its image is then smaller than the union of the planes' boxes:
    one box around them all is at least as large.

    ``stacks`` are the tile's ``{(scene, m, t, c): {"boxes": {z: subblock}}}`` of :func:`czi_stacks`.
    """
    boxes = [b for s in stacks.values() for b in s["boxes"].values()]
    if not boxes:
        return False
    height = max(b.y + b.height for b in boxes) - min(b.y for b in boxes)
    width = max(b.x + b.width for b in boxes) - min(b.x for b in boxes)
    ny, nx = (int(n) for n in tuple(image.shape)[-2:])
    return ny < height or nx < width


def stage_corner(image) -> Optional[Tuple[float, float]]:
    """``(y, x)`` µm of the corner of micro-reader's ``image`` (``image.origin`` in the pixel
    frame of the file): micro-reader's stage reading, the more exact (issue #40 of
    micro-reader, point 5), or ``None`` when it records none. It costs no read, unlike
    ``Image.plane_positions()`` (one small read per timepoint and tile: 9 minutes for the
    58,191 tiles of a 586 GB tile scan on a network drive). ``image.metadata`` is cheap
    once micro-reader parses the file's XML once (micro-reader PR #52); before, it parsed
    the 40 MB XML of that scan again for every image (0.7 s per image)."""
    position = image.metadata.position
    if not {"y", "x"} <= set(position):
        return None
    return micrometres(position["y"]), micrometres(position["x"])


def focus_positions(path, stacks: Dict[Tuple, dict], z: int, c: int) -> Dict[Tuple, float]:
    """``{(scene, m, t): focus position (um)}`` of plane ``z`` of channel ``c`` (one small read per tile)."""
    keys = [key[:3] for key, s in stacks.items() if key[3] == c and z in s["boxes"]]
    xmls = read_subblock_metadata(path, [stacks[k + (c,)]["boxes"][z] for k in keys])
    out = {}
    for key, xml in zip(keys, xmls):
        found = _FOCUS.search(xml)
        if found:
            out[key] = float(found.group(1))
    return out


class CziLayout:
    """How a ZEN tile scan differs from micro-reader's view of it: the steps of
    :meth:`MicroReaderMosaicManager._scan <zarrsmith.mosaic_manager.MicroReaderMosaicManager>`
    for a ``.czi`` file (``m`` is the reader).

    * ``y`` and ``x`` of every tile **at every timepoint**: after micro-reader 0.7.2, the
      stage reading of micro-reader's image (:func:`stage_corner`), moved by the tile's place
      in the pixel frame of the file (the subblock directory), as micro-reader places it in
      the scene; with 0.7.2 the tile's pixel coordinates, up to half a pixel away (0.7.2
      parses the file's XML again for each image's metadata: minutes on a large scan). Up to
      micro-reader 0.7.2 one box covers all the timepoints of a tile, and each timepoint is
      read at its place in it; later versions read each timepoint of a tile that moved in
      its own box (:func:`reads_planes_in_own_boxes`);
    * ``z`` from the ``FocusPosition`` of the tile's first plane (micro-reader 0.7.2 records
      none; later versions record the same as ``z``);
    * voxel sizes, channel and scene names from the XML metadata of the file;
    * one field per scene (``scene0_TR1``), tile ids ``scene0_TR1-m01``;
    * the first phase, illumination or view of a tile only;
    * a scene of one image (a single position, or stitched by ZEN) is one tile.
    """

    #: micro-reader options: the scenes of a plate stay scenes (not wells and fields)
    plates = False

    def check(self, m) -> None:
        if not m.path.is_file():
            raise FileNotFoundError(f"{m.path} is not a file: {type(m).__name__} reads one .czi file.")
        self._subblocks = [s for s in read_directory(m.path) if s.level0]
        types = sorted({s.pixel_type for s in self._subblocks})
        if len(types) != 1 or types[0] not in PIXEL_DTYPES:
            raise ValueError(f"{m.path.name}: pixel type {types} is not supported for mosaics "
                             "(one gray pixel type only).")
        self._dtype = PIXEL_DTYPES[types[0]]

    def prepare(self, m, images: Sequence[Any]) -> None:
        md = read_metadata_xml(m.path)
        stacks = czi_stacks(self._subblocks)
        if m.scene_index is not None:
            stacks = {key: s for key, s in stacks.items() if (key[0] or 0) == m.scene_index}
        self._stacks_of: Dict[Tuple[int, int], Dict[Tuple, dict]] = {}
        for key, s in stacks.items():
            self._stacks_of.setdefault((0 if key[0] is None else key[0], max(key[1], 0)), {})[key] = s
        # a tile in several phases, illuminations or views (H, I, V, ...) is one image of
        # micro-reader each: the first one is read
        self._chosen = {}
        for image in sorted(images, key=lambda im: tuple(sorted(im.index.items()))):
            self._chosen.setdefault((image.index.get("series", 0), image.index.get("tile", 0)), image)
        zs = [z for s in stacks.values() for z in s["boxes"]]
        self._z_range = (min(zs), max(zs))
        self._focus = focus_positions(m.path, stacks, self._z_range[0], min(key[3] for key in stacks))
        self._default_focus = next(iter(self._focus.values()), 0.0)
        # the axes of micro-reader's images start at the first index of the whole file
        self._starts = {d: min((s.coords[d] for s in self._subblocks if d in s.coords), default=0) for d in "TCZ"}
        self._names = channel_names(md, sorted({key[3] for key in stacks}))
        self._scenes = scene_names(md)
        self._voxel = (czi_distance(md, "Z", default=1.0), czi_distance(md, "Y"), czi_distance(md, "X"))
        self._unrecorded = {} if czi_has_distance(md, "Z") else {UNRECORDED_SCALE_KEY: ("z",)}
        self._missing = 0

    def tiles_of(self, m, image) -> Optional[List[Tile]]:
        key = (image.index.get("series", 0), image.index.get("tile", 0))
        if self._chosen.get(key) is not image:
            return []
        first_z, last_z = self._z_range
        stacks = self._stacks_of.get(key, {})
        own_boxes = reads_planes_in_own_boxes(image, stacks)
        oy, ox = image.origin  # corner of the tile's box over every plane, in the frame of the file
        # after micro-reader 0.7.2, the stage frame, as MicroReaderManager places the scene (CziDetails);
        # with 0.7.2 the pixel frame of the file, as ZeissManager does
        stage = stage_corner(image) if records_positions_per_timepoint(image) else None
        voxel = self._voxel
        tiles = []
        for (scene, mi, t, c), s in sorted(stacks.items(), key=lambda kv: kv[0][2:]):
            planes = [z if z in s["boxes"] else None for z in range(first_z, last_z + 1)]
            self._missing += planes.count(None)
            box = next(iter(s["boxes"].values()))
            # each plane at its own corner, or at its place in the box around all of them
            yx = (0, 0) if own_boxes else (box.y - oy, box.x - ox)
            if stage is None:  # the pixel frame of the file
                y, x = box.y * voxel[1], box.x * voxel[2]
            else:  # the stage reading of the image's corner, and the tile's place from it in the file
                y, x = stage[0] + (box.y - oy) * voxel[1], stage[1] + (box.x - ox) * voxel[2]
            field = None if scene is None else field_name(scene, self._scenes.get(scene))
            tiles.append(Tile(
                data=MicroReaderTileArray(m._source(), m.options, image.index, t - self._starts["T"],
                                          c - self._starts["C"], (len(planes), box.height, box.width), self._dtype,
                                          offset=(first_z - self._starts["Z"], *yx)),
                origin=(self._focus.get((scene, mi, t), self._default_focus), y, x),
                voxel_size=voxel,
                channel=self._names[c],
                timepoint=t,
                field=field,
                attrs={**self._unrecorded, "stack": f"{field}-m{mi:02d}" if field else f"m{mi:02d}", "scene": scene,
                       "scene_name": self._scenes.get(scene), "mosaic_index": mi, "index": dict(image.index),
                       "path": str(m.path)},
            ))
        return tiles

    def label_fields(self, m, tiles: List[Tile]) -> None:
        """One field per scene, named by :meth:`tiles_of` (a file without scenes: touching tiles)."""
        if self._missing:
            logger.warning("%d plane(s) are missing in %s: they are read as zeros.", self._missing, m.path.name)


class ZeissMosaicManager(MicroReaderMosaicManager):
    """Raw Zeiss tiles of one ``.czi`` file (a ZEN tile scan), before any stitching.

    The ``zeiss`` reader of ``zarrsmith fuse``, kept under its name: a
    :class:`~zarrsmith.mosaic_manager.MicroReaderMosaicManager` for ``.czi`` files only,
    which places the tiles as ZEN does (:class:`CziLayout`, as the micro-reader reader does
    for a ``.czi`` file) and reads the pixels with micro-reader (every compression ZEN
    writes, JPEG XR included). Not to be confused with
    :class:`~zarrsmith.microscope_manager.ZeissManager`, which reads one scene as a single
    image. Every tile (``M`` index) of every channel and timepoint is one tile, and its planes
    stay on disk until read. A scene of one image (a single position, or the output of ZEN's
    *Stitching*) is one tile.

    * ``channel``: the channel name in the metadata (``AF488-T2``);
    * ``field``: the scene: ``scene0_TR1``, ``scene1_P1``, ... with the tile regions and
      positions of the ZEN experiment as ``TR1`` and ``P1``;
    * ``timepoint``: the ``T`` index;
    * ``attrs``: ``stack`` (``scene0_TR1-m00``, the tile id without the channel),
      ``scene``, ``scene_name``, ``mosaic_index``, ``index`` (micro-reader's) and ``path``.

    Tiles are placed where the file says: ``y`` and ``x`` from the pixel coordinates
    of the tile in the file (the stage position, rounded to a pixel), ``z`` from the
    ``FocusPosition`` of its first plane. They are not registered, unlike the images
    stitched by ZEN. Positions in the file change a little between timepoints: by
    default a fusion uses those of one reference timepoint, as ZEN uses one offset for
    all; ``reference_timepoint="all"`` uses those of every timepoint.
    """

    reads_any_layout = False
    LAYOUT = "zeiss"

    def __init__(self, path, scene_index: Optional[int] = None):
        """
        Parameters
        ----------
        path
            The ``.czi`` file.
        scene_index
            Load only this scene (default: all of them, one field per scene).
        """
        super().__init__(path, scene_index=scene_index)
