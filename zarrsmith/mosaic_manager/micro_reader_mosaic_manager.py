"""Raw tiles of any format micro-reader reads (``pip install micro-reader``), placed at their stage positions."""
from __future__ import annotations

import logging
import math
import re
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence

from ..utils.axes import UNRECORDED_SCALE_KEY
from .fields import FIELD_PREFIX, connected_components
from ..utils.micro_reader import MicroReaderTileArray, OpenFile
from .mosaic import MosaicManager
from .tile import Tile

logger = logging.getLogger("zarrsmith")

#: Indices that tell the tiles of one acquisition apart (micro-reader's names). Others
#: (e.g. ``resolution``) are not positions.
POSITION_INDICES = ("plate", "acquisition", "well", "field", "series", "tile", "rotation", "view")


def unique_names(names: Dict[int, Optional[str]], prefix: str = "C") -> Dict[int, str]:
    """``{index: name}`` made unique, so that channels are not fused together: a missing
    name becomes ``C2``, a repeated one ``AF488 (C1)``."""
    names = {c: n or f"{prefix}{c}" for c, n in names.items()}
    counts: Dict[str, int] = {}
    for n in names.values():
        counts[n] = counts.get(n, 0) + 1
    return {c: n if counts[n] == 1 else f"{n} ({prefix}{c})" for c, n in names.items()}


def micrometres(quantity) -> float:
    """A micro-reader ``Quantity`` in micrometres."""
    return float(quantity.to("micrometer").value)


def timepoint_positions(image) -> Callable[[int], Dict[str, float]]:
    """``t -> {axis: µm}``: where the first pixel of ``image`` lies at timepoint ``t``.

    A file whose stage moved between timepoints records it per timepoint (micro-reader's
    ``Image.plane_positions()``: CZI, Harmony, OME-TIFF so far); every other timepoint is at
    ``metadata.position``.
    """
    first = {a: micrometres(q) for a, q in image.metadata.position.items() if a in "zyx"}
    found = image.plane_positions()
    if found is None or "t" not in found.axes:
        return lambda t: dict(first)

    def at(t: int) -> Dict[str, float]:
        here = {a: micrometres(q) for a, q in found.at(t=t).items() if a in "zyx"}
        return {**first, **{a: v for a, v in here.items() if math.isfinite(v)}}

    return at


def safe_name(text: str) -> str:
    """A name without spaces, which the command line and batch CSV use as separators."""
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(text)).strip("_")


class MicroReaderMosaicManager(MosaicManager):
    """Raw tiles of a file read with micro-reader, placed at the positions it records.

    For formats without a dedicated mosaic reader: Leica LIF/XLEF tile scans, Nikon ND2
    multipoint, OME-TIFF and OME companion sets, Imaris, BigDataViewer, FluoView tiling
    sets, scanR and the plate formats (Harmony, Columbus, CellVoyager, Opera Flex, ...).
    See micro-reader's documentation for what each format records. Every image of the
    file with a position (micro-reader's ``tiles="separate"``: one image per tile) gives
    one tile per channel and timepoint, read lazily
    (:class:`~zarrsmith.mosaic_manager.MicroReaderTileArray`):

    * ``origin``: ``metadata.position``, the centre of the first pixel, in micrometres
      (``z`` 0 when the file records none); at each timepoint its own where the stage moved
      between timepoints (:func:`timepoint_positions`). Images without a position (micro-reader
      gives none for VSI, OIB/OIF, DeltaVision, ...) are left out, with a warning;
    * ``voxel_size``: ``metadata.pixel_sizes`` (a missing ``z`` is 1, and recorded as
      unknown, as the other readers do);
    * ``channel``: the channel name (``C2`` when the file names none);
    * ``timepoint``: the ``t`` axis;
    * ``group``: the illumination (``illumination1``) when the file has several;
    * ``field``: positions are only comparable within one coordinate system (the stage,
      or one well of a plate): fields are the touching tiles within each system,
      ``field0``, ... or ``B2_field0``, ... for a plate;
    * ``attrs``: ``stack`` (the indices that tell the tile apart, e.g. ``series0-tile3``
      or ``B2-field4``), ``index`` (micro-reader's), ``coordinate_system`` and ``path``.

    Tiles are not registered: :meth:`register_cameras` or a transforms file does that.

    **Zeiss, Harmony and Luxendo** acquisitions get their microscope's layout
    (:attr:`layout`), whose details replace micro-reader's where the two differ:

    * ``"zeiss"``: a ``.czi`` file is placed from its subblock directory, every timepoint on
      its own, with ``z`` from the focus, one field per scene
      (:class:`~zarrsmith.mosaic_manager.zeiss_layout.CziLayout`);
    * ``"opera"``: a Harmony export from its index, with Harmony's pixel calibration and
      flat-field correction, wells laid out on the plate
      (:class:`~zarrsmith.mosaic_manager.opera_layout.HarmonyLayout`);
    * ``"luxendo"``: a raw Luxendo acquisition, positions in the stage frame, cameras,
      illumination sides, MuVi fields
      (:class:`~zarrsmith.mosaic_manager.luxendo_layout.LuxendoLayout`).

    The layout is the one named by ``layout`` (``zarrsmith fuse -m zeiss`` and the napari
    widget name it), else the one of the microscope the path is recognised as
    (:func:`~zarrsmith.mosaic_manager.detect_microscope`). A named layout reads only its
    microscope's acquisitions and raises what it cannot read; a recognised one that cannot
    read its details (e.g. an old Harmony index without ``ImageResolution``) leaves the
    tiles placed as micro-reader says, with a warning.

    A new layout is a class with the steps of :meth:`_scan` it changes: ``check(m)`` (before
    the file is opened), ``prepare(m, images)``, ``tiles_of(m, image)`` (the tiles of one
    image) and ``label_fields(m, tiles)``, or the whole ``scan(m)``; :func:`layout_for` names it.
    """

    #: micro-reader does not place OME-Zarr stores (``zarr`` reads them)
    unplaced_layouts = ("zarr",)
    #: The layouts a reader can be asked for (:func:`layout_for`).
    LAYOUTS = ("zeiss", "opera", "luxendo")
    #: The layout named when the reader was made (``None``: any, from the path).
    LAYOUT: Optional[str] = None

    def __init__(self, path, layout: Optional[str] = None, scene_index: Optional[int] = None,
                 plates: Optional[bool] = None, flatfield: bool = True, progress: bool = True):
        """
        Parameters
        ----------
        path
            The file (or the folder, for formats that are one, e.g. a Harmony export).
        layout
            Read the path as this microscope's acquisition only (:attr:`LAYOUTS`: ``"zeiss"``,
            ``"opera"``, ``"luxendo"``). Default: the microscope the path is recognised as,
            else micro-reader's placement.
        scene_index
            Load only this series (micro-reader's ``series`` index, a ``.czi`` file's scene;
            default: all of them). Harmony exports and Luxendo acquisitions have none.
        plates
            Read a plate as wells and fields, or by series (``False``, for a plate recorded in
            a generic format such as ND2). Default: by series for a ``.czi`` file (its scenes),
            else as wells and fields.
        flatfield
            Harmony exports: apply Harmony's flat-field correction to every plane.
        progress
            Harmony exports and Luxendo acquisitions: show a progress bar while scanning.
        """
        from .readers import detect_microscope

        if layout is not None and layout not in self.LAYOUTS:
            raise ValueError(f"Unknown layout {layout!r}: one of {self.LAYOUTS}, or None (from the path).")
        self.LAYOUT = layout
        self.scene_index = None if scene_index is None else int(scene_index)
        self.flatfield = bool(flatfield)
        self.progress = progress
        #: flat-field correction of every channel (Harmony exports)
        self.flatfields: Dict[str, Any] = {}
        #: the details of the format that replace micro-reader's (``None``: micro-reader's)
        self.layout = layout_for(layout or detect_microscope(path))
        if self.scene_index is not None and hasattr(self.layout, "scan"):
            logger.warning("scene_index=%d is ignored: %s acquisitions have no scenes.", self.scene_index,
                           layout or detect_microscope(path))
            self.scene_index = None
        if plates is None:
            plates = getattr(self.layout, "plates", True)
        #: options of ``micro_reader.open``, kept by every tile to open the file again
        self.options: Dict[str, Any] = {"tiles": "separate", "plates": bool(plates)}
        #: the path micro-reader opens, when not :attr:`path` (e.g. the index of a Harmony export)
        self.source: Optional[Path] = None
        super().__init__(path)

    # ------------------------------------------------------------------
    # scanning, in steps that a reader of one format can change
    # ------------------------------------------------------------------

    def _source(self) -> Path:
        """The path micro-reader opens (and every tile opens again): :attr:`path` by default."""
        return self.source or self.path

    def _open(self):
        """Open :meth:`_source` with micro-reader (closed by :meth:`close`) and return the ``File``."""
        opened = OpenFile(self._source(), self.options)
        self._open_files.append(opened)
        #: the micro-reader ``File`` (open until :meth:`close`)
        self.file = opened.file
        return self.file

    def _scan(self) -> List[Tile]:
        if self.layout is not None:
            try:
                if hasattr(self.layout, "scan"):  # the whole scan is the format's (Harmony, Luxendo)
                    return self.layout.scan(self)
                self.layout.check(self)
            except ValueError as e:
                if self.LAYOUT is not None:  # the layout asked for
                    raise
                logger.warning("%s: %s; its tiles are placed as micro-reader says.", self.path.name, e)
                self.layout = None
                self.source = None
        self._check()
        images = list(self._open().images)
        if self.scene_index is not None:
            series = sorted({im.index["series"] for im in images if "series" in im.index})
            images = [im for im in images if im.index.get("series") == self.scene_index]
            if not images:
                raise ValueError(f"Invalid scene index {self.scene_index}: {self.path.name} has series {series}.")
        self._prepare(images)
        tiles: List[Tile] = []
        unplaced = []
        for im in images:
            found = self._tiles_of(im)
            if found is None:
                unplaced.append(im)
            else:
                tiles.extend(found)
        if unplaced:
            logger.warning("%d of %d image(s) of %s record no position (or pixel size) and are left out: %s",
                           len(unplaced), len(images), self.path.name,
                           ", ".join(im.name for im in unplaced[:5]) + (" ..." if len(unplaced) > 5 else ""))
        if not tiles:
            raise ValueError(self._no_tiles_message(images))
        self._label_fields(tiles)
        return tiles

    def _no_tiles_message(self, images: Sequence[Any]) -> str:
        """Why nothing can be fused: tiles without positions, or whole images (convert them)."""
        if any("tile" in im.index for im in images):
            return (f"{self.path.name} ({self.file.format}): micro-reader records no position for its tiles, so "
                    "they cannot be placed.")
        from ..microscope_manager.readers import detect_reader

        found = detect_reader(self.file.path) or detect_reader(self.path)
        reader = found[1] if found else "micro-reader"
        stitched = " (cellSens stores a tiled acquisition already stitched)" if self.file.format == "vsi" else ""
        return (f"{self.path.name} ({self.file.format}) holds no tiles to fuse: its {len(images)} image(s) are whole "
                f"images without stage positions{stitched}. Convert it instead: zarrsmith convert -m {reader} "
                f"(napari: the converter, format '{reader}').")

    def _check(self) -> None:
        """Refuse a path this reader cannot read, before micro-reader opens it."""

    def _prepare(self, images: Sequence[Any]) -> None:
        """What :meth:`_tiles_of` needs about all the ``images`` that are read."""
        if self.layout is not None:
            return self.layout.prepare(self, images)
        self._varying = [k for k in POSITION_INDICES if len({im.index.get(k) for im in images}) > 1]
        self._illuminations = len({im.index.get("illumination") for im in images}) > 1
        self._wells = {(p, w): well.name for p, plate in enumerate(self.file.plates)
                       for w, well in enumerate(plate.wells)}

    def _tiles_of(self, image) -> Optional[List[Tile]]:
        """The tiles of one micro-reader image (one per timepoint and channel), ``[]`` for an
        image that is not a tile, ``None`` for one that cannot be placed."""
        if self.layout is not None:
            return self.layout.tiles_of(self, image)
        md = image.metadata
        if not (md.position and {"y", "x"} <= set(md.position) and {"y", "x"} <= set(md.pixel_sizes)):
            return None
        if image.axes != "tczyx":
            raise ValueError(f"{image.name}: axes {image.axes!r}, expected 'tczyx'.")
        sizes = {a: micrometres(q) for a, q in md.pixel_sizes.items() if a in "zyx"}
        position_at = timepoint_positions(image)
        index = dict(image.index)
        well = self._wells.get((index.get("plate", 0), index["well"])) if "well" in index else None
        stack = "-".join(well if k == "well" and well is not None else f"{k}{index[k]}"
                         for k in self._varying if k in index) or "tile"
        attrs: Dict[str, Any] = {} if "z" in sizes else {UNRECORDED_SCALE_KEY: ("z",)}
        attrs.update(stack=stack, index=index, well=well, coordinate_system=md.coordinate_system,
                     path=str(self.path))
        names = unique_names({c: ch.name for c, ch in enumerate(md.channels)})
        nt, nc, nz, ny, nx = image.shape
        positions = [position_at(t) for t in range(nt)]  # a stage that moved: each timepoint's
        return [Tile(data=MicroReaderTileArray(self._source(), self.options, index, t, c, (nz, ny, nx), image.dtype),
                     origin=(positions[t].get("z", 0.0), positions[t]["y"], positions[t]["x"]),
                     voxel_size=(sizes.get("z", 1.0), sizes["y"], sizes["x"]),
                     channel=names[c],
                     group=f"illumination{index['illumination']}" if self._illuminations else None,
                     timepoint=t,
                     attrs=dict(attrs))
                for t in range(nt) for c in range(nc)]

    def _label_fields(self, tiles: List[Tile]) -> None:
        """Fields of touching tiles within each coordinate system: ``field0``, ... with one
        system, else prefixed with the well (``B2_field0``) or the system."""
        if self.layout is not None:
            return self.layout.label_fields(self, tiles)
        systems: Dict[Any, List[Tile]] = {}
        for t in tiles:
            systems.setdefault(t.attrs.get("coordinate_system"), []).append(t)
        for system, members in systems.items():
            prefix = "" if len(systems) == 1 else safe_name(members[0].attrs.get("well") or system) + "_"
            for t, k in zip(members, connected_components(members)):
                t.field = f"{prefix}{FIELD_PREFIX}{k}"


def layout_for(name: Optional[str]):
    """The details of a format that replace micro-reader's (``"zeiss"``, ``"opera"``,
    ``"luxendo"``), or ``None``."""
    if name == "zeiss":
        from .zeiss_layout import CziLayout
        return CziLayout()
    if name == "opera":
        from .opera_layout import HarmonyLayout
        return HarmonyLayout()
    if name == "luxendo":
        from .luxendo_layout import LuxendoLayout
        return LuxendoLayout()
    return None
