from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..utils.axes import UNRECORDED_SCALE_KEY
from ..utils.czi import FOCUS_POSITION as _FOCUS
from ..utils.czi import (PIXEL_DTYPES, CziSubblock, czi_distance, czi_has_distance, read_directory,
                         read_metadata_xml, read_subblock_metadata)
from ..utils.micro_reader import MicroReaderTileArray
from .micro_reader_mosaic_manager import MicroReaderMosaicManager, unique_names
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


class ZeissMosaicManager(MicroReaderMosaicManager):
    """Raw Zeiss tiles of one ``.czi`` file (a ZEN tile scan), before any stitching.

    The ``zeiss`` reader of ``zarrsmith fuse``, kept under its name: a
    :class:`~zarrsmith.mosaic_manager.MicroReaderMosaicManager` that reads the pixels with
    micro-reader (every compression ZEN writes, JPEG XR included) and places the tiles as
    ZEN does. Not to be confused with :class:`~zarrsmith.microscope_manager.ZeissManager`,
    which reads one scene as a single image; a file without tiles, such as the output of
    ZEN's *Stitching*, is read with it. Every tile (``M`` index) of every channel and
    timepoint is one tile, and its planes stay on disk until read.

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
    all; ``reference_timepoint="all"`` uses those of every timepoint. Placement and focus
    come from the subblock directory of the file (:func:`~zarrsmith.utils.czi.read_directory`):
    micro-reader's ``metadata.position`` is the stage reading, a few pixels away, and has
    one box for every timepoint of a tile.
    """

    reads_any_layout = False

    def __init__(self, path, scene_index: Optional[int] = None):
        """
        Parameters
        ----------
        path
            The ``.czi`` file.
        scene_index
            Load only this scene (default: all of them, one field per scene).
        """
        super().__init__(path, scene_index=scene_index, plates=False)

    def _check(self) -> None:
        if not self.path.is_file():
            raise FileNotFoundError(f"{self.path} is not a file: {type(self).__name__} reads one .czi file.")
        self._subblocks = [s for s in read_directory(self.path) if s.level0]
        tiles: Dict[Optional[int], set] = {}
        for s in self._subblocks:
            if "M" in s.coords:
                tiles.setdefault(s.coords.get("S"), set()).add(s.coords["M"])
        if not any(len(m) > 1 for m in tiles.values()):  # ZEN's Stitching keeps M = 0 for every scene
            raise ValueError(f"{self.path.name} has no tiles (no M dimension): "
                             "read it with ZeissManager (microscope manager).")
        types = sorted({s.pixel_type for s in self._subblocks})
        if len(types) != 1 or types[0] not in PIXEL_DTYPES:
            raise ValueError(f"{self.path.name}: pixel type {types} is not supported for mosaics "
                             "(one gray pixel type only).")
        self._dtype = PIXEL_DTYPES[types[0]]

    def _prepare(self, images: Sequence[Any]) -> None:
        md = read_metadata_xml(self.path)
        stacks = self._stacks(self._subblocks)
        if self.scene_index is not None:
            stacks = {key: s for key, s in stacks.items() if key[0] == self.scene_index}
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
        self._focus = self._focus_positions(self.path, stacks, self._z_range[0], min(key[3] for key in stacks))
        self._default_focus = next(iter(self._focus.values()), 0.0)
        # the axes of micro-reader's images start at the first index of the whole file
        self._starts = {d: min((s.coords[d] for s in self._subblocks if d in s.coords), default=0) for d in "TCZ"}
        self._names = channel_names(md, sorted({key[3] for key in stacks}))
        self._scenes = scene_names(md)
        self._voxel = (czi_distance(md, "Z", default=1.0), czi_distance(md, "Y"), czi_distance(md, "X"))
        self._unrecorded = {} if czi_has_distance(md, "Z") else {UNRECORDED_SCALE_KEY: ("z",)}
        self._missing = 0

    def _tiles_of(self, image) -> Optional[List[Tile]]:
        key = (image.index.get("series", 0), image.index.get("tile", 0))
        if self._chosen.get(key) is not image:
            return []
        first_z, last_z = self._z_range
        oy, ox = image.origin  # corner of the tile's box over every plane, in the frame of the file
        voxel = self._voxel
        tiles = []
        for (scene, m, t, c), s in sorted(self._stacks_of.get(key, {}).items(), key=lambda kv: kv[0][2:]):
            planes = [z if z in s["boxes"] else None for z in range(first_z, last_z + 1)]
            self._missing += planes.count(None)
            box = next(iter(s["boxes"].values()))
            field = None if scene is None else field_name(scene, self._scenes.get(scene))
            tiles.append(Tile(
                data=MicroReaderTileArray(self._source(), self.options, image.index, t - self._starts["T"],
                                          c - self._starts["C"], (len(planes), box.height, box.width), self._dtype,
                                          offset=(first_z - self._starts["Z"], box.y - oy, box.x - ox)),
                origin=(self._focus.get((scene, m, t), self._default_focus), box.y * voxel[1], box.x * voxel[2]),
                voxel_size=voxel,
                channel=self._names[c],
                timepoint=t,
                field=field,
                attrs={**self._unrecorded, "stack": f"{field}-m{m:02d}" if field else f"m{m:02d}", "scene": scene,
                       "scene_name": self._scenes.get(scene), "mosaic_index": m, "index": dict(image.index),
                       "path": str(self.path)},
            ))
        return tiles

    def _label_fields(self, tiles: List[Tile]) -> None:
        """One field per scene, named by :meth:`_tiles_of` (a file without scenes: touching tiles)."""
        if self._missing:
            logger.warning("%d plane(s) are missing in %s: they are read as zeros.", self._missing, self.path.name)

    @staticmethod
    def _stacks(subblocks: Sequence[CziSubblock]) -> Dict[Tuple, dict]:
        """``{(scene, m, t, c): {"coords": ..., "boxes": {z: subblock}}}``, from the directory of the file."""
        stacks: Dict[Tuple, dict] = {}
        for s in subblocks:
            d = s.coords
            if d.get("H", 0) != 0:  # phases are not supported: the first one is used
                continue
            key = (d.get("S"), d.get("M", -1), d.get("T", 0), d.get("C", 0))
            stack = stacks.setdefault(key, {"coords": {k: v for k, v in d.items() if k != "Z"}, "boxes": {}})
            stack["boxes"][d.get("Z", 0)] = s
        return stacks

    @staticmethod
    def _focus_positions(path, stacks: Dict[Tuple, dict], z: int, c: int) -> Dict[Tuple, float]:
        """``{(scene, m, t): focus position (um)}`` of plane ``z`` of channel ``c`` (one small read per tile)."""
        keys = [key[:3] for key, s in stacks.items() if key[3] == c and z in s["boxes"]]
        xmls = read_subblock_metadata(path, [stacks[k + (c,)]["boxes"][z] for k in keys])
        out = {}
        for key, xml in zip(keys, xmls):
            found = _FOCUS.search(xml)
            if found:
                out[key] = float(found.group(1))
        return out
