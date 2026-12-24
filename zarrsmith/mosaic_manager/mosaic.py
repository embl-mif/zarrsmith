from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, TYPE_CHECKING

import dask.array as da
import numpy as np

from .fields import fields_of, label_fields
from ..utils.micro_reader import MicroReaderTileArray
from .tiff_array import PlaneStackArray
from .tile import Tile, first_of_series, series_keys

if TYPE_CHECKING:
    import napari

logger = logging.getLogger("zarrsmith")

_COLORMAPS = ("green", "magenta", "cyan", "yellow", "red", "blue")


def _centre_block(shape: Sequence[int], block: int) -> Tuple[slice, ...]:
    """Slices of a ``block``-sized cube at the centre of ``shape``, aligned to ``block``."""
    out = []
    for n in shape:
        size = min(block, n)
        start = min(n // 2 // block * block, n - size)
        out.append(slice(start, start + size))
    return tuple(out)


def _central_tiles(tiles: Sequence[Tile], n: int) -> List[Tile]:
    """Up to ``n`` tiles, taken in turn from each group, closest to their group's centre (in y/x)."""
    ranked = []
    for g in dict.fromkeys(t.group for t in tiles):
        members = [t for t in tiles if t.group == g]
        lo = np.min([t.extent[0] for t in members], axis=0)[1:]
        hi = np.max([t.extent[1] for t in members], axis=0)[1:]
        centre = (lo + hi) / 2
        dist = [np.linalg.norm((np.add(t.extent[0], t.extent[1])[1:] / 2) - centre) for t in members]
        ranked.append([members[i] for i in np.argsort(dist, kind="stable")])
    picks = []
    for k in range(max(len(r) for r in ranked)):  # round robin over groups
        picks += [r[k] for r in ranked if k < len(r)]
    return picks[:n]


def reader_options(reader, **options) -> Dict[str, Any]:
    """The ``options`` that the mosaic ``reader`` (a class, or one of
    :data:`~zarrsmith.mosaic_manager.MOSAIC_READERS`) accepts, e.g. ``flatfield``, which
    :class:`~zarrsmith.mosaic_manager.ZarrMosaicManager` does not take."""
    import inspect

    accepted = inspect.signature(reader).parameters
    return {k: v for k, v in options.items() if k in accepted}


def _link_layers(groups, attributes=("contrast_limits", "gamma")) -> None:
    """Link contrast and gamma within every group of napari layers: changing them on one layer
    sets them on the others of its group.

    One handler per layer and attribute, so linking ``n`` layers costs ``n`` connections.
    (``napari.experimental.link_layers`` connects every pair, ``n**2``: 20 s for 400 tiles.)
    The group holds weak references, so removed layers are not kept alive."""
    import weakref

    for layers in groups:
        if len(layers) < 2:
            continue
        group = [weakref.ref(layer) for layer in layers]
        busy = [False]  # setting the others emits their events too: do not follow those

        def follow(event, attribute, group=group, busy=busy):
            if busy[0]:
                return
            source = event.source
            value = getattr(source, attribute)
            busy[0] = True
            try:
                for ref in group:
                    other = ref()
                    if other is not None and other is not source and getattr(other, attribute) != value:
                        setattr(other, attribute, value)
            finally:
                busy[0] = False

        for layer in layers:
            for attribute in attributes:
                getattr(layer.events, attribute).connect(lambda event, a=attribute, f=follow: f(event, a))


def _batched_layers(viewer):
    """``viewer.layers.batched_update()`` where napari has it: the canvas updates its scene once,
    when the block ends, instead of once per layer added or shown. A no-op on older napari."""
    from contextlib import nullcontext

    batched = getattr(getattr(viewer, "layers", None), "batched_update", None)
    return batched() if callable(batched) else nullcontext()


def _prefetch_planes(viewer, shown, workers: int = 8) -> None:
    """Read ahead, in threads, the plane napari is about to show of every ``(layer, tile)``
    whose data supports it (one file per plane, often on a network drive, read one by
    one by napari otherwise). Only in a 2D view with the tiles' z axis sliced. ``shown``
    holds ``(layer, tile, z_start)``, with ``z_start`` the plane of the layer where the
    tile starts. A ``tile`` is ``None`` when its layer shows nothing at the current
    timepoint. A plane outside the tile reads nothing."""
    from concurrent.futures import ThreadPoolExecutor

    dims = viewer.dims
    if dims.ndisplay != 2 or dims.ndim - 3 in dims.displayed:
        return
    jobs = []
    for layer, t, z_start in shown:
        prefetch = getattr(t.data, "prefetch", None) if t is not None else None
        if prefetch is not None:
            z = layer.world_to_data(dims.point)[-3]
            z = int(np.clip(np.round(z), 0, layer.data.shape[-3] - 1)) - z_start  # as napari rounds
            if 0 <= z < t.shape[0]:
                jobs.append((prefetch, z))
    if jobs:
        with ThreadPoolExecutor(min(workers, len(jobs))) as pool:
            list(pool.map(lambda job: job[0](job[1]), jobs))


class MosaicManager(ABC):
    """A set of separately acquired, positioned tiles (not yet one image).

    Unlike a :class:`~zarrsmith.microscope_manager.MicroscopeManager`, which wraps one
    image, a mosaic exposes the raw tiles lazily and fuses them on request with
    :meth:`fuse`. Subclasses implement :meth:`_scan` only.

    Mosaics can be used as context managers so that open file handles are closed::

        with mosaic_manager.MicroReaderMosaicManager("raw_folder") as mosaic:
            mosaic.fuse("overview.ome.zarr", ds=(4, 8, 8), projection="max")

    When loaded, every tile is labelled with the **field** it belongs to: tiles
    whose boxes overlap or touch form one field (a connected component), named
    ``field0``, ``field1``, ... by position (see :attr:`fields`). :meth:`fuse`
    fuses the first field by default; pick another with
    ``mosaic.fuse(out, field="field1")``. Tiles of several fields are never fused
    together: that raises a :class:`~zarrsmith.mosaic_manager.fields.MultipleFieldsError`.

    A mosaic can hold several **timepoints** (:attr:`timepoints`): :attr:`tiles` then
    has the tiles of all of them. :meth:`fuse` places every timepoint with the geometry
    of one reference timepoint and :meth:`visualize` adds a time slider.
    """

    def __init__(self, path: str | Path):
        from ..utils.remote import is_remote
        from .readers import check_reader

        # a remote address stays a URL (Path would turn s3:// into s3:/); only OME-Zarr stores are read remotely
        self.path = str(path).strip() if is_remote(path) else Path(path)
        check_reader(self, self.path)  # before a scan of the wrong layout (slow, or misleading)
        self._open_files: list = []
        self.tiles: List[Tile] = self._scan()
        if not self.tiles:
            raise FileNotFoundError(f"No tiles found in {self.path}.")
        label_fields(self.tiles)

    @abstractmethod
    def _scan(self) -> List[Tile]:
        """Discover the tiles under :attr:`path` (lazy data, positions in the sample frame)."""

    # ------------------------------------------------------------------
    # inspection
    # ------------------------------------------------------------------

    @property
    def channels(self) -> List[str]:
        """Channel names in order of first appearance."""
        return list(dict.fromkeys(t.channel for t in self.tiles))

    @property
    def timepoints(self) -> List[int]:
        """Timepoints of the tiles, sorted (``[0]`` for a single timepoint)."""
        return sorted({t.timepoint for t in self.tiles})

    @property
    def positions(self) -> List[Tile]:
        """One tile per acquired position: the earliest of each (all of them for a
        single timepoint), in mosaic order."""
        return [self.tiles[i] for i in sorted(set(first_of_series(self.tiles)))]

    @property
    def groups(self) -> List[Optional[str]]:
        """Tile group labels in order of first appearance."""
        return list(dict.fromkeys(t.group for t in self.tiles))

    @property
    def fields(self) -> List[str]:
        """Field names (connected groups of touching tiles), ordered by position."""
        return fields_of(self.tiles)

    def field_tiles(self, fields: "str | Sequence[str]") -> List[Tile]:
        """Tiles of one field (``"field0"``) or of several (``["field0", "field2"]``).
        Unknown fields raise ``KeyError``."""
        names = [fields] if isinstance(fields, str) else list(fields)
        unknown = [f for f in names if f not in self.fields]
        if unknown:
            raise KeyError(f"Unknown field(s) {unknown}; available: {self.fields}.")
        wanted = set(names)
        return [t for t in self.tiles if t.field in wanted]

    def select(self, channel: Optional[str] = None, group: Optional[str] = None,
               field: Optional[str] = None, timepoint: Optional[int] = None, **attrs: Any) -> List[Tile]:
        """Tiles matching ``channel``, ``group``, ``field``, ``timepoint`` and any ``attrs``
        entries, e.g. ``select(field="field1", stack=1)``."""
        out = []
        for t in self.tiles:
            if channel is not None and t.channel != channel:
                continue
            if group is not None and t.group != group:
                continue
            if field is not None and t.field != field:
                continue
            if timepoint is not None and t.timepoint != timepoint:
                continue
            if any(t.attrs.get(k) != v for k, v in attrs.items()):
                continue
            out.append(t)
        return out

    @property
    def cameras(self) -> List[Optional[str]]:
        """Camera names in order of first appearance (``[None]`` without cameras)."""
        return list(dict.fromkeys(t.camera for t in self.tiles))

    def tile_id(self, tile: Tile) -> str:
        """Stable name of a tile, ``"<channel>/<stack>"`` (e.g. ``"cFos-647/1-x00-y00"``),
        or ``"<channel>/<stack>/<camera>"`` (``"DAPI/0-x00-y00/right"``) when the mosaic
        has several cameras.

        ``<stack>`` is the reader's stack name (``attrs["stack"]``) or, without
        one, the index of the earliest tile at that position. The tiles of a position
        share their id at every timepoint. Used to skip tiles from the command line or
        a batch CSV.
        """
        key = tile.attrs.get("stack")
        if key is None:
            key = first_of_series(self.tiles)[self.tiles.index(tile)]
        if tile.camera is not None and len(self.cameras) > 1:
            return f"{tile.channel}/{key}/{tile.camera}"
        return f"{tile.channel}/{key}"

    def tiles_by_ids(self, ids: Sequence[str]) -> List[Tile]:
        """Tiles named by ``ids``: a full :meth:`tile_id` for one tile (at every timepoint),
        ``"<stack>"`` for that stack position in every channel, and with several cameras
        also ``"<channel>/<stack>"`` (every camera) or ``"<stack>/<camera>"`` (every
        channel). Unknown ids raise ``KeyError``."""
        by_id: Dict[str, List[Tile]] = {}
        by_stack: Dict[str, List[Tile]] = {}
        for t in self.tiles:
            tid = self.tile_id(t)
            parts = tid.split("/")
            by_id.setdefault(tid, []).append(t)
            by_stack.setdefault(parts[1], []).append(t)
            if len(parts) > 2:  # channel/stack (every camera) and stack/camera (every channel)
                by_id.setdefault("/".join(parts[:2]), []).append(t)
                by_stack.setdefault("/".join(parts[1:]), []).append(t)
        out: List[Tile] = []
        unknown = []
        for i in ids:
            found = by_id.get(i) or by_stack.get(i)
            if not found:
                unknown.append(i)
                continue
            out += [t for t in found if t not in out]
        if unknown:
            raise KeyError(f"Unknown tile id(s) {unknown}; ids look like {next(iter(by_id))!r} "
                           f"(channel/stack) or {next(iter(by_stack))!r} (stack, all channels).")
        return out

    def bounding_box(self, tiles: Optional[Sequence[Tile]] = None) -> Tuple[Tuple[float, ...], Tuple[float, ...]]:
        """``(min, max)`` corners, ``(z, y, x)``, of ``tiles`` (default: all :attr:`positions`)."""
        tiles = list(self.positions if tiles is None else tiles)
        lo = np.min([t.extent[0] for t in tiles], axis=0)
        hi = np.max([t.extent[1] for t in tiles], axis=0)
        return tuple(float(v) for v in lo), tuple(float(v) for v in hi)

    def tile(self, i: int):
        """Tile ``i`` as an :class:`~zarrsmith.microscope_manager.ArrayManager` (axes ``zyx``)."""
        from ..microscope_manager.array_manager import ArrayManager

        t = self.tiles[i]
        return ArrayManager(
            self._lazy(t),
            {
                "axes": "zyx",
                "scales": [t.voxel_size],
                "translations": dict(zip("zyx", (float(v) for v in t.origin))),
                "units": (t.units,) * 3,
                "name": f"{t.channel} tile {i}",
            },
        )

    @staticmethod
    def _lazy(t: Tile) -> da.Array:
        """The tile's data as a dask array, flipped along the axes of ``Tile.flip``."""
        z, y, x = t.shape
        if isinstance(t.data, PlaneStackArray):  # stored per plane: read whole planes, one at a time
            arr = da.from_array(t.data, chunks=(1, y, x))
        elif isinstance(t.data, MicroReaderTileArray):  # whole planes, or blocks of a large plane
            arr = da.from_array(t.data, chunks=t.data.chunks)
        else:
            arr = da.from_array(t.data, chunks=(min(16, z), min(1024, y), min(1024, x)))
        for axis, flipped in enumerate(t.flip):
            if flipped:
                arr = da.flip(arr, axis)
        return arr

    @classmethod
    def _lazy_series(cls, series: Dict[int, Tile], timepoints: Sequence[int]
                     ) -> Tuple[da.Array, Tuple[float, ...], Dict[int, Tuple[int, ...]]]:
        """``(t, z, y, x)`` array of the tiles of one position over ``timepoints``, read lazily.

        The array covers every place the tile reaches, and every timepoint holds the tile
        at its own position, rounded to a voxel, with zeros around it (which read nothing).
        A timepoint without a tile, or whose tile has another shape than the earliest
        one, is shown as zeros.

        Returns the array, the position of its first voxel and, per timepoint with a tile,
        the ``(z, y, x)`` voxel where the tile starts.
        """
        first = series[min(series)]
        placed: Dict[int, Tile] = {}
        for tp in timepoints:
            t = series.get(tp)
            if t is None:
                continue
            if t.shape != first.shape:
                logger.warning("Tile %s at timepoint %d has shape %s instead of %s: shown as blank.",
                               t.attrs.get("stack"), tp, t.shape, first.shape)
                continue
            placed[tp] = t
        origin = np.min([t.origin for t in placed.values()], axis=0)
        starts = {tp: tuple(int(v) for v in np.rint((np.array(t.origin) - origin) / np.array(first.voxel_size)))
                  for tp, t in placed.items()}
        extra = tuple(int(v) for v in np.max(list(starts.values()), axis=0))
        shape = tuple(n + e for n, e in zip(first.shape, extra))
        blank = da.zeros(shape, dtype=first.dtype, chunks=cls._lazy(first).chunksize)
        frames = []
        for tp in timepoints:
            if tp not in placed:
                frames.append(blank)
            elif any(extra):
                pad = [(s, e - s) for s, e in zip(starts[tp], extra)]
                frames.append(da.pad(cls._lazy(placed[tp]), pad, mode="constant"))
            else:
                frames.append(cls._lazy(placed[tp]))
        return da.stack(frames), tuple(float(v) for v in origin), starts

    def contrast_limits(
        self,
        tiles: Optional[Sequence[Tile]] = None,
        n_tiles: int = 6,
        block: int = 64,
        percentiles: Tuple[float, float] = (0.5, 99.9),
    ) -> Dict[str, Tuple[float, float]]:
        """Display range of every channel, estimated from a small sample.

        For each channel, one ``block``-sized cube is read from the centre of up to
        ``n_tiles`` tiles (about 0.5 MB each for uint16 and ``block=64``, the HDF5
        chunk size of Luxendo tiles), and the given percentiles of those voxels are
        returned as ``(low, high)``. The sampled tiles are the ones closest to the
        centre of each tile group (e.g. each illumination side), where the sample
        usually is; edge tiles often only show background. Only the earliest timepoint
        of every position is sampled.
        """
        tiles = list(self.tiles if tiles is None else tiles)
        tiles = [tiles[i] for i in sorted(set(first_of_series(tiles)))]
        limits = {}
        for channel in dict.fromkeys(t.channel for t in tiles):
            picks = _central_tiles([t for t in tiles if t.channel == channel], n_tiles)
            sample = np.concatenate([np.asarray(t.data[_centre_block(t.shape, block)]).ravel() for t in picks])
            low, high = (float(v) for v in np.percentile(sample, percentiles))
            limits[channel] = (low, high if high > low else low + 1)
        return limits

    def visualize(
        self,
        tiles: Optional[Sequence[Tile]] = None,
        viewer: "napari.Viewer | None" = None,
        contrast_limits: "str | Dict[str, Tuple[float, float]] | None" = "range",
    ):
        """Show tiles in napari, each as its own layer at its stage position.

        One colour per channel and additive blending, so overlaps and gaps are
        easy to see. Data stays lazy: only the planes napari displays are read.
        All tiles of a channel share one contrast setting, and their layers are
        linked: changing the contrast or gamma of one tile changes all of them.

        When ``tiles`` span several timepoints, each position is one ``(t, z, y, x)``
        layer in which the tile sits at its stage position of that timepoint, rounded to
        a voxel, so it moves as the napari slider scrolls through time, starting on the
        first timepoint. The layer covers every place the tile reaches. Slider step ``i``
        is the ``i``-th of the timepoints shown. Only the planes displayed at the current
        timepoint are read.

        Parameters
        ----------
        tiles
            Tiles to show (default: all), e.g. ``mosaic.select(channel="cFos-647")``.
            Every displayed plane reads whole HDF5 chunks of every tile, so
            showing fewer tiles keeps napari responsive.
        viewer
            Viewer to add the layers to; a new one is created by default.
        contrast_limits
            ``"range"`` (default) uses the whole range of the data type (0 to
            65535 for uint16), which reads nothing: set the contrast of one tile
            and the linked tiles follow. ``"auto"`` estimates it per channel with
            :meth:`contrast_limits` (reads a small sample, slow on network drives);
            a ``{channel: (low, high)}`` dict uses those, with the whole range for
            the channels it leaves out; ``None`` lets napari compute them per
            tile (slow on large tiles).
        """
        import napari

        from ..utils.visualize import _set_axis_labels, units_for_axes

        tiles = list(self.tiles if tiles is None else tiles)
        if contrast_limits == "auto":
            contrast_limits = self.contrast_limits(tiles)
        elif contrast_limits is not None:
            given = {} if contrast_limits == "range" else dict(contrast_limits)
            contrast_limits = {
                c: given.get(c, (float(np.iinfo(t.dtype).min), float(np.iinfo(t.dtype).max))
                             if np.issubdtype(t.dtype, np.integer) else None)
                for c, t in {t.channel: t for t in tiles}.items()
            }
        viewer = viewer or napari.Viewer()
        timepoints = sorted({t.timepoint for t in tiles})
        over_time = len(timepoints) > 1
        axes = "tzyx" if over_time else "zyx"
        # the same time unit as a fused timelapse (1 second per timepoint, see build_metadata)
        units = units_for_axes({"axes": axes, "units": (self.tiles[0].units,) * 3,
                                "time_increment_unit": "second"}, axes)
        extra = {} if units is None else {"units": units}
        names = self.channels
        index = {id(t): i for i, t in enumerate(self.tiles)}
        by_channel: Dict[str, list] = {}
        shown = []
        positions: Dict[tuple, Dict[int, Tile]] = {}
        for key, t in zip(series_keys(tiles), tiles):
            positions.setdefault(key, {})[t.timepoint] = t
        # one canvas update for all the tiles: napari otherwise redraws its scene graph over every
        # layer each time one is added or shown (40 s for 200 tiles, instead of a few)
        with _batched_layers(viewer):
            for series in positions.values():
                t = series[min(series)]
                i = index[id(t)]
                data, origin, starts = self._lazy_series(series, timepoints) if over_time else (self._lazy(t), t.origin, {})
                limits = (contrast_limits or {}).get(t.channel)
                label = t.attrs.get("stack") or i
                # added hidden: napari would read a plane at z = 0 (on creation) before the
                # one at the current z (on insertion); a hidden layer is read once, when shown
                camera = t.camera if t.camera is not None and len(self.cameras) > 1 else ""
                layer = viewer.add_image(
                    data,
                    name=f"{t.channel} {t.group or ''} {camera} [{label}]".replace("   ", " ").replace("  ", " ")
                    + (f" {t.field}" if len(self.fields) > 1 else ""),
                    scale=((1.0,) if over_time else ()) + t.voxel_size,
                    translate=((0.0,) if over_time else ()) + origin,
                    colormap=_COLORMAPS[names.index(t.channel) % len(_COLORMAPS)],
                    blending="additive",
                    contrast_limits=limits,
                    metadata={"mosaic_tile": i, "mosaic_tile_id": self.tile_id(t), "mosaic_field": t.field,
                              "mosaic_path": str(self.path)},
                    visible=False,
                    **extra,
                )
                if limits is not None and np.issubdtype(t.dtype, np.integer):
                    # napari sets the slider range to the limits; allow the whole dtype range
                    info = np.iinfo(t.dtype)
                    layer.contrast_limits_range = (info.min, info.max)
                    layer.contrast_limits = limits
                by_channel.setdefault(t.channel, []).append(layer)
                shown.append((layer, series.get(timepoints[0]), starts.get(timepoints[0], (0,))[0]))
            _link_layers(by_channel.values())
            if over_time:  # napari starts the first layer of a viewer in the middle of every axis
                viewer.dims.set_current_step(viewer.dims.ndim - 4, 0)
                _set_axis_labels(viewer, tuple(axes), drop_channel=False)
            _prefetch_planes(viewer, shown)
            for layer, *_ in shown:
                layer.visible = True
        return viewer

    # ------------------------------------------------------------------
    # fusion
    # ------------------------------------------------------------------

    def fusion_tiles(
        self,
        tiles: Optional[Sequence["Tile | str"]] = None,
        field: "str | Sequence[str] | None" = None,
    ) -> List[Tile]:
        """The tiles a fusion uses: ``tiles`` (default: all) restricted to ``field``.

        ``tiles`` are ``Tile`` objects or ids accepted by :meth:`tiles_by_ids`;
        ``field`` is one field name or a list of them (see :meth:`field_tiles`).
        Without ``tiles`` and ``field``, the tiles of the first field. The tiles keep
        the mosaic order. Tiles of several fields are returned as asked, but
        :func:`~zarrsmith.mosaic_manager.fuse_tiles` refuses them. Tile ids and fields
        name the tiles of every timepoint.
        """
        if tiles is None and field is None and self.fields:
            field = self.fields[0]
            if len(self.fields) > 1:
                logger.info("Mosaic has %d fields (%s): fusing the first one, %s.",
                            len(self.fields), ", ".join(self.fields), field)
        use = self.tiles if tiles is None else self._resolve_tiles(tiles)
        if field is not None:
            wanted = {id(t) for t in self.field_tiles(field)}
            use = [t for t in use if id(t) in wanted]
            if not use:
                raise ValueError(f"None of the given tiles is in field(s) {field!r}.")
        keep = {id(t) for t in use}
        return [t for t in self.tiles if id(t) in keep]

    def fuse(
        self,
        out: str | Path,
        tiles: Optional[Sequence["Tile | str"]] = None,
        field: "str | Sequence[str] | None" = None,
        skip: Optional[Sequence["Tile | str"]] = None,
        **kwargs,
    ):
        """Fuse tiles into an OME-Zarr image; see :func:`~zarrsmith.mosaic_manager.fuse_tiles`.

        Parameters
        ----------
        out
            Output ``.ome.zarr`` path.
        tiles
            Only fuse these tiles, as ``Tile`` objects or ids accepted by
            :meth:`tiles_by_ids` (``"cFos-647/1-x00-y00"``, or ``"1-x00-y00"`` for every
            channel). The output fits them.
        field
            Only fuse the tiles of this field (``"field1"``); combined with ``tiles``,
            only the given tiles of that field. The output fits the field. Without
            ``tiles`` and ``field``, the first field (:attr:`fields`) is fused.
        skip
            Tiles to leave blank (same forms as ``tiles``): they are not read, but the
            output keeps the size and position it has with them. An id blanks that
            position at every timepoint, a ``Tile`` only at its own timepoint.
        **kwargs
            Options of :func:`~zarrsmith.mosaic_manager.fuse_tiles`, among them
            ``timepoints`` and ``reference_timepoint`` for a mosaic with several timepoints
            (``reference_timepoint="all"`` places each at its own stage positions).

        Tiles of more than one field are not fused: a
        :class:`~zarrsmith.mosaic_manager.fields.MultipleFieldsError` is raised.
        """
        from .fusion import fuse_tiles

        use = self.fusion_tiles(tiles, field)
        if skip:
            skip = self._resolve_tiles(skip)
        kwargs.setdefault("tile_id", self.tile_id)
        kwargs.setdefault("source", str(self.path))
        return fuse_tiles(use, out, skip=skip, **kwargs)

    def apply_transforms(self, transforms) -> Dict[str, Any]:
        """Place the tiles with the positions of a transforms file instead of the stage positions.

        ``transforms`` is a path to a JSON file written by a fusion (see
        :func:`~zarrsmith.mosaic_manager.fusion.transforms_document`) or that document as a
        dict. Every listed tile (matched by :meth:`tile_id` and timepoint) gets the listed
        ``translation`` as its ``origin`` and the listed ``flip``, in place. A tile registered
        with a rotation (``registration`` with a ``grid``, see :meth:`register_cameras`) is
        resampled again from its raw data. Tiles that are not listed keep their stage
        positions. Returns the document.
        """
        from .fusion import load_transforms
        from .registration import registered_tile

        doc = load_transforms(transforms)
        self.reset_transforms()
        by_key = {(self.tile_id(t), t.timepoint): t for t in self.tiles}
        unknown = []
        for entry in doc["tiles"]:
            t = by_key.pop((entry["id"], int(entry["timepoint"])), None)
            if t is None:
                unknown.append(f"{entry['id']} (t={entry['timepoint']})")
                continue
            method = entry.get("method") or doc.get("method") or "file"
            reg = entry.get("registration") or {}
            if reg.get("grid"):  # rotated: resample the raw data on the recorded grid
                self._set_placement(t, registered_tile(t, np.array(reg["matrix"]), reg["grid"], method=method))
                continue
            t.attrs.setdefault("stage_origin", t.origin)
            t.attrs.setdefault("stage_flip", t.flip)
            t.attrs["transform_method"] = method
            if reg:
                t.attrs["registration"] = reg
            t.origin = tuple(float(v) + 0.0 for v in entry["translation"])
            t.flip = tuple(bool(v) for v in entry.get("flip", t.flip))
        if unknown:
            logger.warning("%d tile(s) of the transforms are not in the mosaic and are ignored: %s",
                           len(unknown), ", ".join(unknown[:10]) + (" ..." if len(unknown) > 10 else ""))
        listed = len(doc["tiles"]) - len(unknown)
        logger.info("Placed %d tile(s) with the transforms (%s); %d keep their stage positions.",
                    listed, doc.get("method", "?"), len(by_key))
        return doc

    @staticmethod
    def _set_placement(t: Tile, placed: Tile) -> None:
        """Copy the placement (data, origin, voxel size, flips, attrs) of ``placed`` onto ``t``."""
        t.data, t.origin, t.voxel_size, t.flip = placed.data, placed.origin, placed.voxel_size, placed.flip
        t.attrs = placed.attrs

    @staticmethod
    def _reset_tile(t: Tile) -> None:
        if "stage_data" in t.attrs:
            t.data = t.attrs.pop("stage_data")
        if "stage_origin" in t.attrs:
            t.origin = tuple(t.attrs.pop("stage_origin"))
        if "stage_flip" in t.attrs:
            t.flip = tuple(t.attrs.pop("stage_flip"))
        t.attrs.pop("transform_method", None)
        t.attrs.pop("registration", None)

    def register_cameras(
        self,
        tiles: Optional[Sequence["Tile | str"]] = None,
        field: "str | Sequence[str] | None" = None,
        reference_camera: Optional[str] = None,
        reference_channel: Optional[str] = None,
        reference_timepoint=None,
        model: str = "rigid",
        **options,
    ) -> Dict[tuple, Any]:
        """Register the views of opposing cameras (MuVi SPIM) on the images, around the
        plane where the fusion hands over from one camera to the other (see
        :mod:`~zarrsmith.mosaic_manager.registration`).

        The tiles of the other cameras are registered in place onto the reference camera
        (default: the first camera), stack by stack, by a translation and a rotation
        (``model="rigid"``, default) or a translation (``"translation"``). The transform is
        measured on ``reference_channel`` (default: the first channel; a nuclear stain works
        best) at ``reference_timepoint`` (default: the first timepoint) and applied to every
        channel and timepoint; ``"all"`` registers every channel (or timepoint) on its own
        images instead, see :func:`~zarrsmith.mosaic_manager.registration.register_cameras`.
        Pass the fusion's ``reference_timepoint``, so the registration follows its geometry.
        A translation moves the tiles; a rotation also resamples their data on the reference
        tile's grid, lazily. Tiles start from their stage placement (an earlier registration
        or transforms file is undone). A following :meth:`fuse` uses the registration and its
        transforms file records it (``method`` ``"registration"``), so it can be reused with
        :meth:`apply_transforms` without measuring again; :meth:`reset_transforms` puts the
        tiles back at the stage positions.

        ``tiles`` and ``field`` select the tiles as for :meth:`fuse` (default: every tile).
        ``options`` go to :func:`~zarrsmith.mosaic_manager.registration.estimate_camera_registration`.
        Returns the :class:`~zarrsmith.mosaic_manager.registration.CameraRegistration` of
        every ``(stack, timepoint, group, camera, channel)`` measured.
        """
        from .registration import register_cameras

        use = self.tiles if tiles is None and field is None else self.fusion_tiles(tiles, field)
        for t in use:
            self._reset_tile(t)
        moved, results = register_cameras(use, reference_camera=reference_camera,
                                          reference_channel=reference_channel,
                                          reference_timepoint=reference_timepoint, model=model, **options)
        for t, m in zip(use, moved):
            if m is not t:
                self._set_placement(t, m)
        return results

    def reset_transforms(self) -> None:
        """Undo :meth:`apply_transforms` and :meth:`register_cameras`: every tile back at the
        position (flips and data) of the reader."""
        for t in self.tiles:
            self._reset_tile(t)

    def _resolve_tiles(self, tiles) -> List[Tile]:
        """``Tile`` objects of a list mixing tiles and tile ids."""
        if isinstance(tiles, (str, Tile)):
            tiles = [tiles]
        ids = [s for s in tiles if isinstance(s, str)]
        return [s for s in tiles if not isinstance(s, str)] + (self.tiles_by_ids(ids) if ids else [])


    # ------------------------------------------------------------------
    # resources
    # ------------------------------------------------------------------

    def close(self) -> None:
        """Close all open file handles."""
        for f in self._open_files:
            try:
                f.close()
            except Exception as e:  # pragma: no cover - best effort
                logger.warning("Failed to close file: %s", e)
        self._open_files = []

    def __enter__(self) -> "MosaicManager":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()
