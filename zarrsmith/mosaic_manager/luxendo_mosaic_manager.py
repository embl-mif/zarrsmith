from __future__ import annotations

import json
import logging
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import List, Optional

import numpy as np
from tqdm.auto import tqdm

from ..utils.optional import require
from .h5_array import H5Array
from .micro_reader_mosaic_manager import MicroReaderMosaicManager
from .mosaic import MosaicManager
from .tile import Tile

logger = logging.getLogger("zarrsmith")


class LuxendoMosaicManager(MosaicManager):
    """Raw Luxendo tiles (``*.lux.h5`` + ``*.json``) of one acquisition, before any fusion.

    Not to be confused with :class:`~zarrsmith.microscope_manager.LuxendoManager`, which
    reads images already fused by the Luxendo software. This manager scans a raw
    acquisition folder such as ``2026-10-14_103957`` (tiles live in
    ``raw/<stack folder>/Cam_*.lux.h5``) and exposes every tile lazily:

    * ``channel``: the dye, with the illumination side removed
      (``autofluo-488-L`` and ``autofluo-488-R`` both give ``autofluo-488``), so
      both halves of a sample end up in the same fused channel;
    * ``group``: the illumination side, ``"L"`` or ``"R"`` (used by ``blend="sigmoid"`` and ``"midline"``);
    * ``timepoint``: the JSON ``time_point``, or the order of the acquisitions of a
      stack when the JSON has none;
    * ``attrs``: ``stack``, ``stack_description``, ``grid`` (``(ix, iy)``),
      ``channel_description`` and ``path``.

    Tile positions come from ``affine_to_sample`` in the JSON (the tile is centred
    on the stage translation in x/y; z is the plane position along the stacking
    direction). A negative x or y scale in that affine (the mirror image of an
    opposing camera) sets ``Tile.flip`` on that axis, so the tile is mirrored back
    when it is fused. A last, rotation entry of the affine (the stage rotation) is
    not applied: tiles are placed in the stage frame, which is the same for all the
    tiles of one stack. If a stack was re-acquired (``*_R_<n>.lux.h5``) only the latest
    retake is used. Tiles are :class:`~zarrsmith.mosaic_manager.H5Array` objects, so no
    file stays open. Scanning reads only the JSON files (in parallel) and opens a
    single ``.h5`` file, which keeps loading fast on network drives.

    **MuVi SPIM** acquisitions (two opposing cameras, ``Cam_left``/``Cam_right``) also give:

    * ``camera``: the JSON ``camera``. The cameras are fused as two views blended
      along z, each one on the side it images sharply (``attrs["detection_direction"]``);
    * ``field``: one field per stack, from the stack name (``0-x00-y00`` and
      ``0-x01-y00`` are tiles of stack ``0``, i.e. ``field0``): MuVi experiments often
      hold several samples, each imaged as its own stack, possibly at another stage
      rotation, so fields are not guessed from which tiles touch.
    """

    #: The layout it reads (:func:`~zarrsmith.mosaic_manager.check_reader`): the ``luxendo``
    #: reader is :class:`LuxendoMicroReaderMosaicManager`, which falls back to this one.
    LAYOUT = "luxendo"

    #: Stack name -> stack of a MuVi tile: ``0-x01-y00`` -> ``0``.
    _GRID_SUFFIX = re.compile(r"-x\d+-y\d+$")

    @staticmethod
    def _retake(h5: Path) -> int:
        """``Cam_bottom_00000.lux.h5`` -> 0, ``Cam_bottom_00000_R_1.lux.h5`` -> 1."""
        m = re.search(r"_R_(\d+)\.lux\.h5$", h5.name)
        return int(m.group(1)) if m else 0

    @classmethod
    def find_acquisitions(cls, path, workers: int = 16, progress: bool = True) -> List[List[Path]]:
        """The ``*.lux.h5`` acquisitions of every stack folder of ``path`` (see
        :meth:`_acquisitions`), folder by folder in name order (empty lists for folders without any).

        Over a network share every listing, stat and open is a slow round trip: only
        ``raw/<stack>/`` is listed (one listing per folder, in parallel) instead of the
        whole acquisition, unless nothing is found there.
        """
        path = Path(path)
        root = path / "raw" if (path / "raw").is_dir() else path
        folders = [root] + sorted(e.path for e in os.scandir(root) if e.is_dir())
        with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
            found = list(tqdm(pool.map(cls._acquisitions, folders), total=len(folders),
                              desc="scanning tiles", unit="folder", disable=not progress))
        if not any(found):  # other layouts: search the whole tree
            found = [cls._acquisitions(f) for f in sorted({h.parent for h in path.rglob("*.lux.h5")})]
        return found

    def _scan(self) -> List[Tile]:
        # opens a single .h5 file (for the dtype)
        found = self.find_acquisitions(self.path, self.scan_workers, self.progress)
        # Several acquisitions of one stack (one per timepoint): their rank is the
        # fallback timepoint when the JSON has no time_point.
        files = [h5 for acquisitions in found for h5 in acquisitions]
        rank = {h5: i for acquisitions in found for i, h5 in enumerate(acquisitions)}
        if not files:
            return []

        with ThreadPoolExecutor(max_workers=self.scan_workers) as pool:
            infos = list(tqdm(pool.map(self._read_info, files), total=len(files),
                              desc="reading tile metadata", unit="tile", disable=not self.progress))

        # All tiles of an acquisition share the dtype: read it (and check the shape) once.
        first = H5Array(files[0])
        expected = self._shape(infos[0])
        if first.shape != expected:
            raise ValueError(f"{files[0]}: data shape {first.shape} does not match the JSON image size {expected}.")
        tiles = [self._tile_from(h5, info, first.dtype, default_timepoint=rank[h5]) for h5, info in zip(files, infos)]
        self._muvi_fields(tiles)
        return tiles

    @classmethod
    def _muvi_fields(cls, tiles: List[Tile]) -> None:
        """MuVi SPIM: one field per stack (sample), see the class docstring; other microscopes:
        no field (touching tiles, see :func:`~zarrsmith.mosaic_manager.fields.label_fields`)."""
        if any(t.attrs.get("microscope") == "MuVi-SPIM" for t in tiles):
            for t in tiles:
                stack = str(t.attrs.get("stack") or "")
                t.field = f"field{cls._GRID_SUFFIX.sub('', stack) or stack}"

    @staticmethod
    def _channel_of(info: dict) -> tuple:
        """``(channel, illumination side or None, description)`` of a tile's JSON:
        ``autofluo-488-L`` gives ``("autofluo-488", "L", "autofluo-488-L")``."""
        desc = info.get("channel_description") or info["channel"]
        side = re.search(r"[-_]([LR])$", desc)
        return re.sub(r"[-_][LR]$", "", desc), side.group(1) if side else None, desc

    @staticmethod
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

    def __init__(self, path, scan_workers: int = 16, progress: bool = True):
        """
        Parameters
        ----------
        path
            Acquisition folder (containing ``raw/``), or the ``raw`` folder itself.
        scan_workers
            Folders listed / JSON files read in parallel while scanning (network latency).
        progress
            Show progress bars while scanning.
        """
        self.scan_workers = max(1, int(scan_workers))
        self.progress = progress
        super().__init__(path)

    @classmethod
    def _acquisitions(cls, folder) -> List[Path]:
        """The ``*.lux.h5`` acquisitions of a stack folder (those with a ``.json`` sibling).

        Files sharing a base name are retakes (``*_R_<n>``) of one acquisition and
        only the latest is kept. Different base names are separate acquisitions of
        the same stack (e.g. timepoints); they are returned in name order.
        """
        names = set(os.listdir(folder))
        h5s = [n for n in names if n.endswith(".lux.h5") and n[: -len(".lux.h5")] + ".json" in names]
        by_base = {}  # e.g. main_raw.lux.h5 (no .json, no image data) never gets here
        for n in h5s:
            by_base.setdefault(re.sub(r"(_R_\d+)?\.lux\.h5$", "", n), []).append(n)
        out = []
        for base in sorted(by_base):
            files = sorted(by_base[base], key=lambda n: cls._retake(Path(n)))
            for skipped in files[:-1]:
                logger.info("Skipping %s (superseded by retake %s)", skipped, files[-1])
            out.append(Path(folder) / files[-1])
        return out

    @staticmethod
    def _read_info(h5: Path) -> dict:
        return json.loads(h5.with_name(h5.name.replace(".lux.h5", ".json")).read_text())["processingInformation"]

    @staticmethod
    def _shape(info: dict) -> tuple:
        size = info["image_size_vx"]
        return (size["depth"], size["height"], size["width"])

    @classmethod
    def _tile_from(cls, h5: Path, info: Optional[dict] = None, dtype=None, default_timepoint: int = 0) -> Tile:
        """Tile of one ``.lux.h5`` file; the file is only opened when ``dtype`` is not given.

        The timepoint is the JSON ``time_point``, or ``default_timepoint`` without one.
        """
        info = cls._read_info(h5) if info is None else info
        size, vox = info["image_size_vx"], info["voxel_size_um"]
        affines = info["affine_to_sample"]
        aff = affines[1]
        matrix = np.array(aff["matrix"], float)
        if not np.allclose(matrix, np.diag(np.diag(matrix))):
            raise ValueError(f"{h5}: the voxel-to-stage affine {aff['matrix']} is not diagonal (sheared or rotated "
                             "tiles are not supported).")
        tx, ty, tz = aff["translation"]
        sz = matrix[2][2]  # um per plane, signed (stage z direction)
        channel, side, desc = cls._channel_of(info)
        data = H5Array(h5, shape=cls._shape(info), dtype=dtype)
        attrs = cls._acquisition_attrs(info, sz)
        grid = re.search(r"x(\d+)-y(\d+)", info["stack"])
        return Tile(
            data=data,
            origin=(
                tz / sz * vox["depth"],  # position of plane 0 along the stacking direction
                ty - (size["height"] - 1) / 2 * vox["height"],
                tx - (size["width"] - 1) / 2 * vox["width"],
            ),
            voxel_size=(vox["depth"], vox["height"], vox["width"]),
            channel=channel,
            group=side,
            timepoint=int(info["time_point"]) if info.get("time_point") not in (None, "") else default_timepoint,
            attrs={
                "stack": info["stack"],
                "stack_description": info.get("stack_description"),
                "grid": (int(grid.group(1)), int(grid.group(2))) if grid else None,
                "channel_description": desc,
                "path": str(h5),
                **attrs,
            },
            camera=info.get("camera"),
            # mirrored along x/y (negative scale): flip the data back (the origin formula holds
            # either way, the tile being centred on the translation); z keeps the stacking direction
            flip=(False, bool(matrix[1][1] < 0), bool(matrix[0][0] < 0)),
        )


#: ``"st:0-x00-y00 obj:left cam:left"``: a micro-reader image name (or its end), when the
#: acquisition holds several stacks, objectives or cameras
_IMAGE_TAG = re.compile(r"(?:^| )st:(\S*) obj:(\S*) cam:(\S*)$")
#: handles micro-reader keeps per ``.lux.h5`` file while reading (about 1.5, measured on
#: micro-reader's ``luxendo-grid`` branch, 2026-12), and handles left for everything else
_HANDLES_PER_FILE, _SPARE_HANDLES = 2, 256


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


def _entry(e: dict) -> np.ndarray:
    """One ``affine_to_sample`` entry as a 4 x 4 affine over ``(x, y, z)``."""
    out = np.eye(4)
    out[:3, :3] = np.array(e["matrix"], float)
    out[:3, 3] = np.array(e["translation"], float)
    return out


def _fits_open_files(n_files: int) -> bool:
    """Whether micro-reader can keep ``n_files`` ``.lux.h5`` files open in this process
    (it opens every file of the acquisition, whatever ``set_open_hdf5_files`` says)."""
    try:
        import resource
    except ImportError:  # Windows: no small per-process limit on handles
        return True
    soft, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
    return soft == resource.RLIM_INFINITY or _HANDLES_PER_FILE * n_files + _SPARE_HANDLES <= soft


class _NotReadable(ValueError):
    """micro-reader cannot give this acquisition's tiles as zarrsmith places them."""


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
    folder is read, not one per file.

    The tiles are those of :class:`LuxendoMosaicManager` (``channel``, ``group``,
    ``camera``, ``timepoint``, ``field``, ``flip``, ``attrs``), plus ``attrs["index"]``,
    micro-reader's. When micro-reader cannot read the acquisition (a release that
    refuses stacks split into tiles or places no Luxendo stack, a re-acquired stack
    ``*_R_<n>``, more files than this process may keep open, ...), it is read by
    :class:`LuxendoMosaicManager` (``m.delegate``), as before.
    """

    #: options of ``micro_reader.open`` (no plates in a Luxendo acquisition)
    plates = False

    def scan(self, m) -> List[Tile]:
        try:
            mr = require("micro_reader")
        except ImportError:
            reason = "micro-reader is not installed"
        else:
            try:
                return self._scan(m)
            except (_NotReadable, mr.MicroReaderError, OSError, KeyError, IndexError) as e:
                reason = f"{type(e).__name__}: {e}" if not isinstance(e, _NotReadable) else str(e)
        m.close()
        logger.info("%s: micro-reader cannot read this Luxendo acquisition as zarrsmith places it (%s); "
                    "read with LuxendoMosaicManager.", m.path, reason)
        m.delegate = LuxendoMosaicManager(m.path, progress=m.progress)
        m._open_files.append(m.delegate)
        return m.delegate.tiles

    def _scan(self, m) -> List[Tile]:
        from ..utils.micro_reader import MicroReaderTileArray

        found = [files for files in LuxendoMosaicManager.find_acquisitions(m.path, progress=m.progress) if files]
        if not found:
            raise _NotReadable("no .lux.h5 file with its .json")
        n_files = sum(len(files) for files in found)
        if any(LuxendoMosaicManager._retake(h5) for files in found for h5 in files):
            raise _NotReadable("a stack was re-acquired (*_R_<n>.lux.h5)")
        if not _fits_open_files(n_files):
            raise _NotReadable(f"its {n_files} files would not stay open within this process's limit "
                               "(ulimit -n)")
        with ThreadPoolExecutor(max_workers=16) as pool:
            infos = list(pool.map(LuxendoMosaicManager._read_info, [files[0] for files in found]))
        # the stack folders of each micro-reader image: (stack, objective, camera)
        folders: dict = {}
        for files, info in zip(found, infos):
            key = (_stack_key(info["stack"]), str(info.get("objective") or "").lower(),
                   str(info.get("camera") or "").lower())
            folders.setdefault(key, []).append((files, info))

        f = m._open()
        images = [im for im in f.images if im.index.get("resolution", 0) == 0]
        edges = {tuple(sorted(e.input)): e for e in f.coordinate_transformations
                 if isinstance(e.input, tuple) and e.output == "sample"}
        if len(images) != len(folders):
            raise _NotReadable(f"micro-reader gives {len(images)} images for {len(folders)} stacks and cameras")
        tiles = []
        for image in images:
            tag = _IMAGE_TAG.search(image.name)
            if tag is not None:
                key = (_stack_key(tag.group(1)), tag.group(2).lower(), tag.group(3).lower())
            elif len(images) == 1:
                key = next(iter(folders))
            else:
                raise _NotReadable(f"cannot tell which stack micro-reader's image {image.name!r} is")
            if key not in folders:
                raise _NotReadable(f"micro-reader's image {image.name!r} is no stack folder's")
            tiles.extend(self._tiles_of(m, image, folders[key], edges, MicroReaderTileArray))
        tiles.sort(key=lambda t: (t.attrs["folder"], t.timepoint))
        LuxendoMosaicManager._muvi_fields(tiles)
        return tiles

    @staticmethod
    def _stage_affine(image, edges, info: dict) -> np.ndarray:
        """The 4 x 4 affine from the image's own coordinates (pixel index times pixel size,
        ``x y z``) into the stage frame: micro-reader's, into the sample frame, without the
        stage rotation (the ``affine_to_sample`` entries after the voxel scale)."""
        edge = edges.get(tuple(sorted((k, v) for k, v in image.index.items() if k != "resolution")))
        if edge is not None:
            if edge.type != "affine":
                raise _NotReadable(f"{image.name}: a {edge.type} transformation into 'sample'")
            to_sample = _affine_xyz(edge.params["affine"], image.axes)
        elif image.metadata.position and image.metadata.coordinate_system:
            position = image.metadata.position
            to_sample = np.eye(4)
            to_sample[:3, 3] = [float(position[a].to("micrometer").value) if a in position else 0.0 for a in "xyz"]
        else:
            raise _NotReadable(f"micro-reader does not place {image.name!r}")
        rotation = np.eye(4)
        for e in info["affine_to_sample"][2:]:
            rotation = _entry(e) @ rotation
        return np.linalg.solve(rotation, to_sample)

    def _tiles_of(self, m, image, members, edges, array) -> List[Tile]:
        """The tiles of one micro-reader image (one per timepoint and channel); ``members``:
        its stack folders (one per channel) with the JSON of their first files."""
        if image.axes != "tczyx":
            raise _NotReadable(f"{image.name}: axes {image.axes!r}, expected 'tczyx'")
        nt, nc, nz, ny, nx = image.shape
        if len(members) != nc:
            raise _NotReadable(f"{image.name}: {nc} channels, {len(members)} stack folders")
        # micro-reader's channels are in Luxendo channel number order
        members = sorted(members, key=lambda fi: (int(str(fi[1]["channel"]).strip()), fi[0][0].parent.name.lower()))
        info = members[0][1]
        sizes = {a: float(q.to("micrometer").value) for a, q in image.metadata.pixel_sizes.items() if a in "zyx"}
        if set(sizes) != set("zyx"):
            raise _NotReadable(f"{image.name}: no x, y and z pixel sizes")
        a = self._stage_affine(image, edges, info)
        scale = np.diag(a[:3, :3])
        if not np.allclose(a[:3, :3], np.diag(scale), atol=1e-4) or not np.allclose(np.abs(scale[:2]), 1, atol=1e-4):
            raise _NotReadable(f"{image.name}: turned or sheared in the stage frame ({np.round(a[:3, :3], 4).tolist()})")
        sx, sy, sz = scale
        origin = (
            a[2, 3] / sz,  # plane 0 along the stacking direction, as LuxendoMosaicManager
            a[1, 3] if sy > 0 else a[1, 3] - (ny - 1) * sizes["y"],  # the corner of the tile once flipped back
            a[0, 3] if sx > 0 else a[0, 3] - (nx - 1) * sizes["x"],
        )
        attrs = LuxendoMosaicManager._acquisition_attrs(info, sz)
        grid = re.search(r"x(\d+)-y(\d+)", str(info["stack"]))
        first = info.get("time_point")
        first = int(first) if first not in (None, "") else 0
        tiles = []
        for c, (files, member) in enumerate(members):
            channel, side, desc = LuxendoMosaicManager._channel_of(member)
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


class LuxendoMicroReaderMosaicManager(MicroReaderMosaicManager):
    """Raw Luxendo tiles read with micro-reader: the ``luxendo`` reader of ``zarrsmith fuse``
    and of napari's mosaic widget.

    A :class:`~zarrsmith.mosaic_manager.MicroReaderMosaicManager` for Luxendo acquisitions
    only (:class:`LuxendoLayout`): the tiles of :class:`LuxendoMosaicManager` (same
    positions, cameras, illumination sides, MuVi fields and ``attrs``), with the pixels
    read by micro-reader. When micro-reader is not installed or cannot read the acquisition
    (a release that refuses stacks split into tiles, a re-acquired stack ``*_R_<n>``, more
    files than this process may keep open, ...), :class:`LuxendoMosaicManager` reads it
    with h5py, as before (:attr:`delegate`).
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
