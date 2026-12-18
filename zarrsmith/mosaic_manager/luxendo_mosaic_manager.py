"""Raw Luxendo acquisitions (``raw/<stack>/Cam_*.lux.h5`` + ``.json``), read with micro-reader."""
from __future__ import annotations

import json
import logging
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List

import numpy as np
from tqdm.auto import tqdm

from .micro_reader_mosaic_manager import MicroReaderMosaicManager
from .tile import Tile

logger = logging.getLogger("zarrsmith")

#: Stack name -> stack of a MuVi tile: ``0-x01-y00`` -> ``0``.
_GRID_SUFFIX = re.compile(r"-x\d+-y\d+$")
#: ``"st:0-x00-y00 obj:left cam:left"``: a micro-reader image name (or its end), when the
#: acquisition holds several stacks, objectives or cameras
_IMAGE_TAG = re.compile(r"(?:^| )st:(\S*) obj:(\S*) cam:(\S*)$")


# ---------------------------------------------------------------------------
# the stack folders and their JSON
# ---------------------------------------------------------------------------

def _retake(h5: Path) -> int:
    """``Cam_bottom_00000.lux.h5`` -> 0, ``Cam_bottom_00000_R_1.lux.h5`` -> 1."""
    m = re.search(r"_R_(\d+)\.lux\.h5$", h5.name)
    return int(m.group(1)) if m else 0


def _acquisitions(folder) -> List[Path]:
    """The ``*.lux.h5`` acquisitions of a stack folder (those with a ``.json`` sibling), in
    name order: one per timepoint, when a stack was acquired several times.

    Files sharing a base name are takes of one acquisition (``*_R_<n>``): micro-reader reads
    the one whose JSON stamps it last; the last one Luxendo numbered is listed here, for the
    tile's ``path``.
    """
    names = set(os.listdir(folder))
    h5s = [n for n in names if n.endswith(".lux.h5") and n[: -len(".lux.h5")] + ".json" in names]
    by_base = {}  # e.g. main_raw.lux.h5 (no .json, no image data) never gets here
    for n in h5s:
        by_base.setdefault(re.sub(r"(_R_\d+)?\.lux\.h5$", "", n), []).append(n)
    return [Path(folder) / max(by_base[base], key=lambda n: _retake(Path(n))) for base in sorted(by_base)]


def find_acquisitions(path, workers: int = 16, progress: bool = True) -> List[List[Path]]:
    """The ``*.lux.h5`` acquisitions of every stack folder of ``path`` (see
    :func:`_acquisitions`), folder by folder in name order (empty lists for folders without any).

    Over a network share every listing, stat and open is a slow round trip: only
    ``raw/<stack>/`` is listed (one listing per folder, in parallel) instead of the
    whole acquisition, unless nothing is found there.
    """
    path = Path(path)
    root = path / "raw" if (path / "raw").is_dir() else path
    folders = [root] + sorted(e.path for e in os.scandir(root) if e.is_dir())
    with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
        found = list(tqdm(pool.map(_acquisitions, folders), total=len(folders),
                          desc="scanning tiles", unit="folder", disable=not progress))
    if not any(found):  # other layouts: search the whole tree
        found = [_acquisitions(f) for f in sorted({h.parent for h in path.rglob("*.lux.h5")})]
    return found


def _read_info(h5: Path) -> dict:
    """The ``processingInformation`` of the JSON next to a ``.lux.h5`` file."""
    return json.loads(h5.with_name(h5.name.replace(".lux.h5", ".json")).read_text())["processingInformation"]


def _channel_of(info: dict) -> tuple:
    """``(channel, illumination side or None, description)`` of a tile's JSON:
    ``autofluo-488-L`` gives ``("autofluo-488", "L", "autofluo-488-L")``."""
    desc = info.get("channel_description") or info["channel"]
    side = re.search(r"[-_]([LR])$", desc)
    return re.sub(r"[-_][LR]$", "", desc), side.group(1) if side else None, desc


def _acquisition_attrs(info: dict, z_sign: float) -> dict:
    """``microscope``, ``detection_direction`` (``(z, y, x)`` in the stage frame, z along the
    stacking direction: ``z_sign`` is the sign of the plane step) and ``rotation_deg``
    (the stage rotation) of a tile's JSON, those it records."""
    attrs = {}
    affines = info["affine_to_sample"]
    sources = " ".join(str(s) for s in info.get("sources") or ())
    acquisition = (info.get("acquisition") or [{}])[0]
    if "MuVi" in sources or acquisition.get("microscope_type") == "MuVi-SPIM":
        attrs["microscope"] = "MuVi-SPIM"
    directions = info.get("detection_directions")
    if directions:
        d = np.array(directions[0], float)  # (x, y, z) in the sample frame
        if len(affines) > 2:  # back to the stage frame (before the stage rotation)
            d = np.array(affines[2]["matrix"], float).T @ d
        attrs["detection_direction"] = (float(np.sign(z_sign) * d[2]), float(d[1]), float(d[0]))
    rotation = [s for s in acquisition.get("stage_positions") or () if s.get("type") == "rotation"]
    if rotation:
        attrs["rotation_deg"] = float(rotation[0].get("start_deg", 0.0))
    return attrs


def _muvi_fields(tiles: List[Tile]) -> None:
    """MuVi SPIM: one field per stack (sample), see :class:`LuxendoMosaicManager`; other
    microscopes: no field (touching tiles, see :func:`~zarrsmith.mosaic_manager.fields.label_fields`)."""
    if any(t.attrs.get("microscope") == "MuVi-SPIM" for t in tiles):
        for t in tiles:
            stack = str(t.attrs.get("stack") or "")
            t.field = f"field{_GRID_SUFFIX.sub('', stack) or stack}"


# ---------------------------------------------------------------------------
# micro-reader's images as tiles
# ---------------------------------------------------------------------------

def _stack_key(stack) -> tuple:
    """A stack as micro-reader names it and as the JSON does, compared: ``"0-x01-y00"``
    and ``"00-x1-y0"`` are ``(0, 1, 0)``, an untiled ``"2"`` is ``(2,)``."""
    text = str(stack).strip()
    m = re.fullmatch(r"(\d+)(?:-x(\d+)-y(\d+))?", text)
    if m is None:
        return (text,)
    return tuple(int(g) for g in m.groups() if g is not None)


def _affine_xyz(rows, axes: str) -> np.ndarray:
    """micro-reader's affine ``rows`` (rows and columns in the image's ``axes``, plus the
    translation) as a 4 x 4 affine over ``(x, y, z)``."""
    out = np.eye(4)
    for r, a in enumerate("xyz"):
        row = rows[axes.index(a)]
        out[r, :3] = [row[axes.index(b)] for b in "xyz"]
        out[r, 3] = row[-1]
    return out


def _time_point(info: dict) -> int:
    first = info.get("time_point")
    return int(first) if first not in (None, "") else 0


def _one_channel(groups: list) -> tuple:
    """``(files, info)`` of one channel of a stack from its folders' ``(files, JSON of the first
    file)``: the files of every folder in time order, and the JSON of the first."""
    groups = sorted(groups, key=lambda fi: (_time_point(fi[1]), str(fi[0][0].parent)))
    return [f for files, _ in groups for f in files], groups[0][1]


def _entry(e: dict) -> np.ndarray:
    """One ``affine_to_sample`` entry as a 4 x 4 affine over ``(x, y, z)``."""
    out = np.eye(4)
    out[:3, :3] = np.array(e["matrix"], float)
    out[:3, 3] = np.array(e["translation"], float)
    return out


class LuxendoLayout:
    """How a raw Luxendo acquisition differs from micro-reader's view of it: the scan of
    :class:`~zarrsmith.mosaic_manager.MicroReaderMosaicManager` for a Luxendo folder (``m``
    is the reader), with the tiles of :class:`LuxendoMosaicManager`.

    micro-reader lists the stacks (one image per stack, grid position, objective and camera,
    its channels and timepoints on the ``c`` and ``t`` axes), reads the pixels and places
    each image in Luxendo's sample frame, the stage rotation included. zarrsmith fuses in
    the stage frame (the stage rotation is the same for every tile of a sample): the
    rotation is taken back out with the last entries of the stack's ``affine_to_sample``,
    which, with the detection direction and the microscope, come from the JSON of the
    first file of each stack folder (micro-reader does not give them). One JSON per
    folder is read, not one per file. What micro-reader cannot read, or zarrsmith cannot
    place, is refused (``ValueError``, or micro-reader's error).
    """

    #: options of ``micro_reader.open`` (no plates in a Luxendo acquisition)
    plates = False

    def scan(self, m) -> List[Tile]:
        from ..utils.micro_reader import MicroReaderTileArray

        found = [files for files in find_acquisitions(m.path, progress=m.progress) if files]
        if not found:
            raise ValueError(f"{m.path}: no .lux.h5 file with its .json")
        with ThreadPoolExecutor(max_workers=16) as pool:
            infos = list(pool.map(_read_info, [files[0] for files in found]))
        # the stack folders of each micro-reader image, (stack, objective, camera), by channel: a
        # channel saved in one folder per timepoint has several
        by_channel: dict = {}
        for files, info in zip(found, infos):
            key = (_stack_key(info["stack"]), str(info.get("objective") or "").lower(),
                   str(info.get("camera") or "").lower())
            by_channel.setdefault(key, {}).setdefault(str(info["channel"]).strip(), []).append((files, info))
        folders = {key: [_one_channel(groups) for groups in channels.values()] for key, channels in by_channel.items()}

        f = m._open()
        images = [im for im in f.images if im.index.get("resolution", 0) == 0]
        edges = {tuple(sorted(e.input)): e for e in f.coordinate_transformations
                 if isinstance(e.input, tuple) and e.output == "sample"}
        if len(images) != len(folders):
            raise ValueError(f"micro-reader gives {len(images)} images for {len(folders)} stacks and cameras")
        tiles = []
        for image in images:
            tag = _IMAGE_TAG.search(image.name)
            if tag is not None:
                key = (_stack_key(tag.group(1)), tag.group(2).lower(), tag.group(3).lower())
            elif len(images) == 1:
                key = next(iter(folders))
            else:
                raise ValueError(f"cannot tell which stack micro-reader's image {image.name!r} is")
            if key not in folders:
                raise ValueError(f"micro-reader's image {image.name!r} is no stack folder's")
            tiles.extend(self._tiles_of(m, image, folders[key], edges, MicroReaderTileArray))
        tiles.sort(key=lambda t: (t.attrs["folder"], t.timepoint))
        _muvi_fields(tiles)
        return tiles

    @staticmethod
    def _stage_affine(image, edges, info: dict) -> np.ndarray:
        """The 4 x 4 affine from the image's own coordinates (pixel index times pixel size,
        ``x y z``) into the stage frame: micro-reader's, into the sample frame, without the
        stage rotation (the ``affine_to_sample`` entries after the voxel scale)."""
        edge = edges.get(tuple(sorted((k, v) for k, v in image.index.items() if k != "resolution")))
        if edge is not None:
            if edge.type != "affine":
                raise ValueError(f"{image.name}: a {edge.type} transformation into 'sample'")
            to_sample = _affine_xyz(edge.params["affine"], image.axes)
        elif image.metadata.position and image.metadata.coordinate_system:
            position = image.metadata.position
            to_sample = np.eye(4)
            to_sample[:3, 3] = [float(position[a].to("micrometer").value) if a in position else 0.0 for a in "xyz"]
        else:
            raise ValueError(f"micro-reader does not place {image.name!r}")
        rotation = np.eye(4)
        for e in info["affine_to_sample"][2:]:
            rotation = _entry(e) @ rotation
        return np.linalg.solve(rotation, to_sample)

    def _tiles_of(self, m, image, members, edges, array) -> List[Tile]:
        """The tiles of one micro-reader image (one per timepoint and channel); ``members``:
        its stack folders (one per channel) with the JSON of their first files."""
        if image.axes != "tczyx":
            raise ValueError(f"{image.name}: axes {image.axes!r}, expected 'tczyx'")
        nt, nc, nz, ny, nx = image.shape
        if len(members) != nc:
            raise ValueError(f"{image.name}: {nc} channels, {len(members)} stack folders")
        # micro-reader's channels are in Luxendo channel number order
        members = sorted(members, key=lambda fi: (int(str(fi[1]["channel"]).strip()), fi[0][0].parent.name.lower()))
        info = members[0][1]
        sizes = {a: float(q.to("micrometer").value) for a, q in image.metadata.pixel_sizes.items() if a in "zyx"}
        if set(sizes) != set("zyx"):
            raise ValueError(f"{image.name}: no x, y and z pixel sizes")
        a = self._stage_affine(image, edges, info)
        scale = np.diag(a[:3, :3])
        if not np.allclose(a[:3, :3], np.diag(scale), atol=1e-4) or not np.allclose(np.abs(scale[:2]), 1, atol=1e-4):
            raise ValueError(f"{image.name}: turned or sheared in the stage frame ({np.round(a[:3, :3], 4).tolist()})")
        sx, sy, sz = scale
        origin = (
            a[2, 3] / sz,  # plane 0 along the stacking direction
            a[1, 3] if sy > 0 else a[1, 3] - (ny - 1) * sizes["y"],  # the corner of the tile once flipped back
            a[0, 3] if sx > 0 else a[0, 3] - (nx - 1) * sizes["x"],
        )
        attrs = _acquisition_attrs(info, sz)
        grid = re.search(r"x(\d+)-y(\d+)", str(info["stack"]))
        first = _time_point(info)
        tiles = []
        for c, (files, member) in enumerate(members):
            channel, side, desc = _channel_of(member)
            for t in range(nt):
                tiles.append(Tile(
                    data=array(m._source(), m.options, image.index, t, c, (nz, ny, nx), image.dtype),
                    origin=origin,
                    voxel_size=(sizes["z"], sizes["y"], sizes["x"]),
                    channel=channel,
                    group=side,
                    timepoint=first + t,
                    attrs={
                        "stack": member["stack"],
                        "stack_description": member.get("stack_description"),
                        "grid": (int(grid.group(1)), int(grid.group(2))) if grid else None,
                        "channel_description": desc,
                        # the file of this timepoint, when the files of the folder are one per timepoint
                        "path": str(files[t] if len(files) == nt else files[0].parent),
                        "folder": str(files[0].parent),
                        "index": dict(image.index),
                        "coordinate_system": "sample",
                        **attrs,
                    },
                    camera=member.get("camera"),
                    flip=(False, bool(sy < 0), bool(sx < 0)),
                ))
        return tiles


class LuxendoMosaicManager(MicroReaderMosaicManager):
    """Raw Luxendo tiles (``*.lux.h5`` + ``*.json``) of one acquisition, before any fusion:
    the ``luxendo`` reader of ``zarrsmith fuse`` and of napari's mosaic widget.

    A :class:`~zarrsmith.mosaic_manager.MicroReaderMosaicManager` for Luxendo acquisitions
    only (:class:`LuxendoLayout`). It scans a raw acquisition folder such as
    ``2026-10-14_103957`` (tiles live in ``raw/<stack folder>/Cam_*.lux.h5``), and
    micro-reader reads the pixels. Not to be confused with ``zarrsmith convert``'s
    ``luxendo`` reader, which reads images already fused by the Luxendo software. Every
    tile is lazy:

    * ``channel``: the dye, with the illumination side removed
      (``autofluo-488-L`` and ``autofluo-488-R`` both give ``autofluo-488``), so
      both halves of a sample end up in the same fused channel;
    * ``group``: the illumination side, ``"L"`` or ``"R"`` (used by ``blend="sigmoid"`` and ``"midline"``);
    * ``timepoint``: the JSON ``time_point``;
    * ``attrs``: ``stack``, ``stack_description``, ``grid`` (``(ix, iy)``),
      ``channel_description``, ``path``, ``folder`` and ``index`` (micro-reader's).

    Tile positions come from ``affine_to_sample`` in the JSON (micro-reader's placement in
    the sample frame): the tile is centred on the stage translation in x/y; z is the plane
    position along the stacking direction. A negative x or y scale in that affine (the
    mirror image of an opposing camera) sets ``Tile.flip`` on that axis, so the tile is
    mirrored back when it is fused. The stage rotation (the last entry of the affine) is
    taken back out: tiles are placed in the stage frame, which is the same for all the
    tiles of one stack. A stack acquired again (``*_R_<n>.lux.h5``) is read from the take
    its JSON stamps last (micro-reader).

    **MuVi SPIM** acquisitions (two opposing cameras, ``Cam_left``/``Cam_right``) also give:

    * ``camera``: the JSON ``camera``. The cameras are fused as two views blended
      along z, each one on the side it images sharply (``attrs["detection_direction"]``);
    * ``field``: one field per stack, from the stack name (``0-x00-y00`` and
      ``0-x01-y00`` are tiles of stack ``0``, i.e. ``field0``): MuVi experiments often
      hold several samples, each imaged as its own stack, possibly at another stage
      rotation, so fields are not guessed from which tiles touch.
    """

    reads_any_layout = False
    LAYOUT = "luxendo"

    def __init__(self, path, progress: bool = True):
        """
        Parameters
        ----------
        path
            Acquisition folder (containing ``raw/``), or the ``raw`` folder itself.
        progress
            Show progress bars while scanning.
        """
        super().__init__(path, plates=False, progress=progress)
