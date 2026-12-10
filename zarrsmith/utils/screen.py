"""A screen (plate) of OME-Zarr field images, whatever its layout, and a low-resolution overview of it.

:func:`open_screen` reads one of:

- an OME-Zarr plate (``expt.ome.zarr``, from ``zarrsmith plate`` or another tool, e.g. IDR, Fractal);
- an OME-Zarr well (``expt_A01.ome.zarr``), or a folder of them;
- a folder of field images fused by ZarrSmith (``expt_A1_field0.ome.zarr``, ...), or one of them,

and returns a :class:`Screen`: every field image with its well, its label images (inside it, or
in a label store named after its store, see :mod:`zarrsmith.utils.hcs`) and where it is shown. Fields are
shown at their own position (NGFF ``translation``) when they have one and the wells do not
overlap (fields fused by ZarrSmith are placed on their plate by the reader); else wells are laid
out in a grid by row and column, and the fields of a well side by side.

:func:`screen_overview` reads the coarse pyramid levels of every field into one image per channel
(``max_size`` pixels along its longer side), and their label images into one per label name, so
a whole plate is shown without reading full resolution. Only metadata is read by :func:`open_screen`.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import zarr

from .hcs import (HCS_KEY, collect_stores, is_label_store, match_label_stores, nested_label_names, parse_well,
                  read_field_store, refuse_duplicate_fields, well_name)
from .ngff import _get_group_ome_attrs as _ome
from .output_path import store_stem
from .remote import (is_remote, is_remote_store, remote_join, remote_name, remote_parent, remote_store,
                     remote_stores)

logger = logging.getLogger(__name__)

#: Longer side (pixels) of the overview image of a screen.
DEFAULT_OVERVIEW_SIZE = 4096
#: Gap between wells laid out in a grid, as a fraction of a well.
GRID_GAP = 0.1


@dataclass
class ScreenField:
    """One field image of a screen."""

    path: str  # the field image (a store, or a group inside a plate or well store)
    row: int  # from 1
    column: int  # from 1
    index: int  # within its well
    axes: Tuple[str, ...]
    levels: List[str]  # array paths, full resolution first
    scales: List[Tuple[float, ...]]  # per level, per axis
    shapes: List[Tuple[int, ...]]  # per level
    translation: Optional[Tuple[float, ...]]  # level 0, per axis; None without one
    channels: List[str]
    colors: List[Optional[str]]
    windows: List[Optional[Tuple[float, float]]]
    dtype: str
    units: Optional[str] = None
    origin: Tuple[float, float] = (0.0, 0.0)  # (y, x) where pixel [0, 0] of level 0 is shown
    labels: Dict[str, str] = field(default_factory=dict)  # its label images: name -> path
    _group: Any = field(default=None, repr=False)

    @property
    def well(self) -> str:
        return well_name(self.row, self.column)

    @property
    def name(self) -> str:
        return f"{self.well}/{self.index}"

    def _yx(self, values) -> Tuple[float, float]:
        return float(values[self.axes.index("y")]), float(values[self.axes.index("x")])

    @property
    def pixel(self) -> Tuple[float, float]:
        """``(y, x)`` pixel size of level 0."""
        return self._yx(self.scales[0])

    @property
    def size(self) -> Tuple[float, float]:
        """``(y, x)`` extent of the field, in its units."""
        (py, px), (ny, nx) = self.pixel, self._yx(self.shapes[0])
        return py * ny, px * nx

    @property
    def shift(self) -> Tuple[float, float]:
        """``(dy, dx)`` from the field's own position (its translation, else 0) to where it is shown."""
        own = self._yx(self.translation) if self.translation is not None else (0.0, 0.0)
        return self.origin[0] - own[0], self.origin[1] - own[1]

    @property
    def box(self) -> Tuple[float, float, float, float]:
        """``(y0, x0, y1, x1)`` where the field is shown."""
        (y, x), (h, w) = self.origin, self.size
        return y, x, y + h, x + w

    def array(self, level: int):
        group = self._group if self._group is not None else _open_group(self.path)
        return group[self.levels[level]]


@dataclass
class Screen:
    """The fields of a screen, and how they are placed (``"position"`` or ``"grid"``)."""

    name: str
    fields: List[ScreenField]
    placement: str

    @property
    def wells(self) -> Dict[str, List[ScreenField]]:
        out: Dict[str, List[ScreenField]] = {}
        for f in sorted(self.fields, key=lambda f: (f.row, f.column, f.index)):
            out.setdefault(f.well, []).append(f)
        return out

    def well_box(self, well: str) -> Tuple[float, float, float, float]:
        boxes = np.array([f.box for f in self.wells[well]])
        return (float(boxes[:, 0].min()), float(boxes[:, 1].min()), float(boxes[:, 2].max()),
                float(boxes[:, 3].max()))

    def well_at(self, y: float, x: float) -> Optional[str]:
        """The well shown at ``(y, x)``, or ``None``."""
        for well in self.wells:
            y0, x0, y1, x1 = self.well_box(well)
            if y0 <= y <= y1 and x0 <= x <= x1:
                return well
        return None

    @property
    def channels(self) -> List[str]:
        names: List[str] = []
        for f in self.fields:
            names += [c for c in f.channels if c not in names]
        return names


# ---------------------------------------------------------------------------
# reading
# ---------------------------------------------------------------------------

def _open_group(path: str) -> zarr.Group:
    return zarr.open_group(remote_store(path) if is_remote(path) else str(path), mode="r")


def _join(path: str, *names: str) -> str:
    return remote_join(path, *names) if is_remote(path) else str(Path(path, *names))


def read_field(path: str, row: int, column: int, index: int, group: Optional[zarr.Group] = None) -> ScreenField:
    """The geometry and channels of the field image at ``path`` (the ``row``, ``column`` and ``index``
    of the field in its well), from its metadata."""
    group = group if group is not None else _open_group(path)
    ome = _ome(group)
    multiscales = ome.get("multiscales")
    if not multiscales:
        raise ValueError(f"{path} is not an OME-Zarr image (no multiscales metadata).")
    ms = multiscales[0]
    axes = tuple(str(a["name"] if isinstance(a, dict) else a).lower() for a in ms["axes"])
    if "y" not in axes or "x" not in axes:
        raise ValueError(f"{path} has no y and x axes ({''.join(axes)}).")
    units = next((a.get("unit") for a in ms["axes"] if isinstance(a, dict) and a.get("name") == "x"), None)
    levels, scales, shapes = [], [], []
    translation = None
    for i, d in enumerate(ms["datasets"]):
        scale = [1.0] * len(axes)
        for t in d.get("coordinateTransformations", []) + ms.get("coordinateTransformations", []):
            if t.get("type") == "scale":
                scale = [a * b for a, b in zip(scale, t["scale"])]
            elif t.get("type") == "translation" and i == 0:
                translation = tuple(float(v) for v in t["translation"])
        levels.append(str(d["path"]))
        scales.append(tuple(float(v) for v in scale))
        shapes.append(tuple(int(v) for v in group[str(d["path"])].shape))
    omero = (ome.get("omero") or {}).get("channels") or []
    n_channels = shapes[0][axes.index("c")] if "c" in axes else 1
    channels = [str(c.get("label") or f"ch_{i}") for i, c in enumerate(omero)][:n_channels]
    channels += [f"ch_{i}" for i in range(len(channels), n_channels)]
    colors = [(omero[i].get("color") if i < len(omero) else None) for i in range(n_channels)]
    windows = []
    for i in range(n_channels):
        w = (omero[i].get("window") or {}) if i < len(omero) else {}
        windows.append((float(w["start"]), float(w["end"])) if "start" in w and "end" in w else None)
    return ScreenField(path=str(path), row=int(row), column=int(column), index=int(index), axes=axes, levels=levels,
                       scales=scales, shapes=shapes, translation=translation, channels=channels, colors=colors,
                       windows=windows, dtype=str(group[levels[0]].dtype), units=units, _group=group,
                       labels={n: _join(str(path), "labels", n) for n in nested_label_names(group)})


def _plate_fields(path: str, group: zarr.Group) -> List[ScreenField]:
    plate = _ome(group)["plate"]
    rows = [r["name"] for r in plate.get("rows", [])]
    cols = [c["name"] for c in plate.get("columns", [])]
    fields = []
    for w in plate.get("wells", []):
        well_path = w["path"]
        r = int(w["rowIndex"]) + 1 if "rowIndex" in w else rows.index(well_path.split("/")[0]) + 1
        c = int(w["columnIndex"]) + 1 if "columnIndex" in w else cols.index(well_path.split("/")[1]) + 1
        fields += _well_fields(_join(path, *well_path.split("/")), group[well_path], r, c)
    return fields


def _well_fields(path: str, group: zarr.Group, row: Optional[int] = None,
                 column: Optional[int] = None) -> List[ScreenField]:
    if row is None or column is None:
        row, column = _well_of_store(path, group)
    fields = []
    for k, image in enumerate(_ome(group)["well"].get("images", [])):
        p = str(image["path"])
        index = int(p) if p.isdigit() else k
        fields.append(read_field(_join(path, p), row, column, index, group[p]))
    return fields


def _well_of_store(path: str, group: zarr.Group) -> Tuple[int, int]:
    """Row and column of a well store: its ``zarrsmith_hcs`` attribute, else a name ending in the well
    (``expt_A01.ome.zarr``)."""
    record = group.attrs.get(HCS_KEY) or {}
    if "row" in record and "column" in record:
        return int(record["row"]), int(record["column"])
    well = parse_well(store_stem(path), at_end=True)
    if well is None:
        raise ValueError(f"{path} does not say which well it is: no {HCS_KEY} attribute, and its name does not end "
                         "in the well (e.g. expt_A01.ome.zarr).")
    return well


def _entry_fields(path: str, label_stores: Optional[Dict[str, str]] = None) -> List[ScreenField]:
    """The fields of one store (a plate, a well, or a field image), with their labels: those inside each
    field, and those of the ``label_stores`` of the same layout (``{suffix: store}``), at the same place."""
    group = _open_group(path)
    ome = _ome(group)
    if "plate" in ome:
        fields = _plate_fields(path, group)
    elif "well" in ome:
        fields = _well_fields(path, group)
    else:
        fields = [read_field_store(path).image]
    for suffix, store in (label_stores or {}).items():
        candidates = []
        for f in fields:
            inner = f.path[len(path):].strip("/\\")
            candidates.append((f, _join(store, *inner.replace("\\", "/").split("/")) if inner else store))
        for (f, label), found in zip(candidates, _exist([label for _, label in candidates])):
            if found:  # not every field has labels
                f.labels[suffix if suffix not in f.labels else f"{suffix} ({store_stem(store)})"] = label
    return fields


def _exist(paths: Sequence[str]) -> List[bool]:
    """Whether each of ``paths`` (local or remote) is a Zarr group; remote ones are checked in parallel,
    one small request each."""
    if not any(is_remote(p) for p in paths):
        return [Path(p).is_dir() for p in paths]
    from concurrent.futures import ThreadPoolExecutor

    with ThreadPoolExecutor(max_workers=min(16, len(paths))) as pool:
        return list(pool.map(lambda p: is_remote_store(p) if is_remote(p) else Path(p).is_dir(), paths))


def _remote_label_stores(url: str) -> Dict[str, str]:
    """The label stores next to the remote store ``url`` (``<name>_<suffix>.ome.zarr``), by suffix. They
    are found by listing the folder, which object storage over plain https does not allow: then none
    are found (use the ``s3://`` or ``gs://`` address)."""
    url = url.rstrip("/")
    try:
        siblings = remote_stores(remote_parent(url))
    except ValueError as error:
        logger.info("Label stores next to %s not looked for: %s", url, error)
        return {}
    prefix = f"{store_stem(remote_name(url))}_"
    labels = [s for s in siblings if store_stem(remote_name(s)).startswith(prefix) and is_label_store(s)]
    matched, _ = match_label_stores([url], labels)
    return {suffix: str(store) for suffix, store in matched[url].items()}


def open_screen(path: str | Path, *, placement: str = "auto") -> Screen:
    """The fields of the screen at ``path`` (see the module docstring), placed for display.

    ``placement``: ``"position"`` (the fields' own translations), ``"grid"`` (by row and column),
    or ``"auto"``: by position when every field has one and no two wells overlap, else grid.
    """
    from .output_path import is_zarr_store

    text = str(path)
    if is_remote(text):  # one store, and the label stores next to it when the folder can be listed
        fields = _entry_fields(text, _remote_label_stores(text))
    else:
        images, label_stores = collect_stores([text])
        fields = []
        for image in images:
            fields += _entry_fields(str(image), {s: str(p) for s, p in label_stores[image].items()})
    name = store_stem(text.rstrip("/")) if is_remote(text) or is_zarr_store(Path(text)) else Path(text).name
    if not fields:
        raise ValueError(f"{text} holds no field image.")
    refuse_duplicate_fields(fields)
    screen = Screen(name=name, fields=fields, placement="grid")
    _place(screen, placement)
    return screen


# ---------------------------------------------------------------------------
# placement
# ---------------------------------------------------------------------------

def _boxes_overlap(a, b) -> bool:
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def _place(screen: Screen, placement: str) -> None:
    if placement not in ("auto", "position", "grid"):
        raise ValueError(f"placement must be 'auto', 'position' or 'grid', not {placement!r}.")
    positioned = all(f.translation is not None for f in screen.fields)
    if placement in ("auto", "position") and positioned:
        for f in screen.fields:
            f.origin = f._yx(f.translation)
        boxes = [screen.well_box(w) for w in screen.wells]
        overlap = any(_boxes_overlap(a, b) for i, a in enumerate(boxes) for b in boxes[i + 1:])
        if placement == "position" or not overlap:
            screen.placement = "position"
            return
        logger.info("The wells of %s overlap at their positions: shown in a grid instead.", screen.name)
    elif placement == "position":
        raise ValueError("Not every field has a position (translation): use placement='grid'.")
    _place_grid(screen)


def _place_grid(screen: Screen) -> None:
    """Wells at their row and column, the fields of a well side by side in a near-square grid."""
    fy = max(f.size[0] for f in screen.fields)
    fx = max(f.size[1] for f in screen.fields)
    n = max(len(fs) for fs in screen.wells.values())
    gc = math.ceil(math.sqrt(n))
    gr = math.ceil(n / gc)
    pitch_y, pitch_x = gr * fy * (1 + GRID_GAP), gc * fx * (1 + GRID_GAP)
    for fs in screen.wells.values():
        for k, f in enumerate(fs):
            f.origin = ((f.row - 1) * pitch_y + (k // gc) * fy, (f.column - 1) * pitch_x + (k % gc) * fx)
    screen.placement = "grid"


# ---------------------------------------------------------------------------
# overview
# ---------------------------------------------------------------------------

@dataclass
class Overview:
    """One low-resolution image per channel of a whole screen, and one per label name."""

    data: np.ndarray  # (channel, y, x)
    pixel: float  # pixel size, in the fields' units
    origin: Tuple[float, float]  # (y, x) of pixel [0, 0]
    channels: List[str]
    colors: List[Optional[str]]
    windows: List[Optional[Tuple[float, float]]]
    #: label name -> (y, x) label image of the whole screen. Ids are offset per field so that the
    #: labels of different fields stay apart; the label images themselves keep their own ids.
    labels: Dict[str, np.ndarray] = field(default_factory=dict)


def _level_for(f: ScreenField, pixel: float) -> int:
    """The coarsest level of ``f`` whose pixels are no larger than ``pixel``."""
    best = 0
    for i, s in enumerate(f.scales):
        if max(f._yx(s)) <= pixel * (1 + 1e-6):
            best = i
    return best


def read_field_plane(f: ScreenField, level: int, step: int = 1) -> np.ndarray:
    """``(channel, y, x)`` of one level of ``f``: the first timepoint, the maximum along z (read one
    plane at a time, so a stack is never held whole), every ``step``-th pixel along y and x."""
    arr = f.array(level)
    sel = []
    for ax in f.axes:
        if ax in ("t", "z"):
            sel.append(0)
        elif ax in ("y", "x"):
            sel.append(slice(None, None, step))
        else:
            sel.append(slice(None))
    data = np.asarray(arr[tuple(sel)])
    if "z" in f.axes:
        z = f.axes.index("z")
        for i in range(1, arr.shape[z]):
            sel[z] = i
            np.maximum(data, np.asarray(arr[tuple(sel)]), out=data)
    kept = [ax for ax in f.axes if ax not in ("t", "z")]
    if "c" not in kept:
        data = data[np.newaxis]
        kept.insert(0, "c")
    return np.moveaxis(data, [kept.index("c"), kept.index("y"), kept.index("x")], [0, 1, 2])


def _cell(value: float, start: float, pixel: float) -> int:
    """The overview pixel (row or column) holding position ``value``: the one it falls in, so a field
    never starts past the last pixel."""
    return math.floor((value - start) / pixel + 1e-9)


#: Labels on the overview are read at most this many times finer than the overview (per axis), then pooled.
LABEL_POOL = 4


def _sample(f: ScreenField, pixel: float, origin: Tuple[float, float], shape: Tuple[int, int],
            pool: bool = False):
    """``f`` read from its coarsest level fine enough for the overview grid (``pixel``, ``origin``,
    ``shape``) and sampled onto it: ``(rows, cols, sampled)``, with ``rows`` and ``cols`` the slices it
    covers and ``sampled`` ``(channel, y, x)``, or ``None`` if it falls outside.

    Each overview pixel takes the nearest pixel of ``f``; with ``pool`` (labels), the largest value of
    the pixels it covers, read at most :data:`LABEL_POOL` times finer than the overview, so objects
    smaller than an overview pixel still show."""
    level = _level_for(f, pixel)
    ly, lx = f._yx(f.scales[level])
    r0, c0 = _cell(f.origin[0], origin[0], pixel), _cell(f.origin[1], origin[1], pixel)
    nh = max(1, int(round(f.size[0] / pixel)))
    nw = max(1, int(round(f.size[1] / pixel)))
    if pool:  # at most LABEL_POOL x LABEL_POOL pixels of the field per overview pixel it covers
        (sy, sx) = f._yx(f.shapes[level])
        step = max(1, math.ceil(max(sy / (nh * LABEL_POOL), sx / (nw * LABEL_POOL))))
    else:
        step = max(1, int(pixel // max(ly, lx)))
    r_lo, r_hi = max(r0, 0), min(r0 + nh, shape[0])
    c_lo, c_hi = max(c0, 0), min(c0 + nw, shape[1])
    if r_lo >= r_hi or c_lo >= c_hi:
        return None
    sampled = read_field_plane(f, level, step)
    for axis, (lo, hi), size in ((1, (r_lo - r0, r_hi - r0), pixel / (ly * step)),
                                 (2, (c_lo - c0, c_hi - c0), pixel / (lx * step))):
        n = sampled.shape[axis]
        starts = np.minimum((np.arange(lo, hi) * size).astype(int), n - 1)
        if pool:  # each overview pixel: the maximum of the pixels from its start up to the next one's
            end = max(int(starts[-1]) + 1, min(n, int(hi * size)))
            block = [slice(None)] * 3
            block[axis] = slice(0, end)
            sampled = np.maximum.reduceat(sampled[tuple(block)], starts, axis=axis)
        else:
            sampled = np.take(sampled, starts, axis=axis)
    return slice(r_lo, r_hi), slice(c_lo, c_hi), sampled


def _field_labels(f: ScreenField) -> Dict[str, ScreenField]:
    """The label images of ``f``, placed where ``f`` is shown: each at its own position (else that of
    ``f``'s pixel [0, 0]) moved as ``f`` was moved."""
    out = {}
    for name, path in sorted(f.labels.items()):
        try:
            lab = read_field(path, f.row, f.column, f.index)
        except Exception as error:  # a broken label image should not hide the plate
            logger.warning("Skipping label image %s: %s", path, error)
            continue
        if lab.translation is None:  # at the field's pixel [0, 0]
            lab.origin = f.origin
        else:
            (y, x), (dy, dx) = lab._yx(lab.translation), f.shift
            lab.origin = (y + dy, x + dx)
        out[name] = lab
    return out


def screen_overview(screen: Screen, max_size: int = DEFAULT_OVERVIEW_SIZE, progress=None,
                    labels: bool = True) -> Overview:
    """The whole screen at about ``max_size`` pixels along its longer side, one image per channel
    (fields matched by channel name) and, with ``labels``, one label image per label name. Each image
    is read from its coarsest level that is still at least as fine as the overview, so a plate is
    shown without reading full resolution. ``progress(done, total)`` is called after each field."""
    boxes = np.array([f.box for f in screen.fields])
    y0, x0 = float(boxes[:, 0].min()), float(boxes[:, 1].min())
    height, width = float(boxes[:, 2].max()) - y0, float(boxes[:, 3].max()) - x0
    finest = min(min(f.pixel) for f in screen.fields)
    pixel = max(max(height, width) / max(int(max_size), 1), finest)
    shape = (max(1, math.ceil(height / pixel)), max(1, math.ceil(width / pixel)))
    origin = (y0, x0)
    channels = screen.channels
    first = {}
    for f in screen.fields:
        for i, c in enumerate(f.channels):
            first.setdefault(c, (f.colors[i], f.windows[i]))
    dtype = np.result_type(*[np.dtype(f.dtype) for f in screen.fields])
    canvas = np.zeros((len(channels), *shape), dtype=dtype)
    label_canvas: Dict[str, np.ndarray] = {}
    next_id: Dict[str, int] = {}
    for n, f in enumerate(screen.fields, start=1):
        pasted = _sample(f, pixel, origin, shape)
        if pasted is not None:
            rows, cols, sampled = pasted
            for i, c in enumerate(f.channels):
                target = canvas[channels.index(c), rows, cols]
                np.maximum(target, sampled[i], out=target)
        for name, lab in (_field_labels(f).items() if labels else ()):
            pasted = _sample(lab, pixel, origin, shape, pool=True)
            if pasted is None:
                continue
            rows, cols, sampled = pasted
            ids = sampled[0].astype(np.int64)
            found = ids > 0
            if not found.any():
                continue
            offset = next_id.get(name, 0)
            top = offset + int(ids.max())
            board = label_canvas.setdefault(name, np.zeros(shape, dtype=np.uint32))
            if top > np.iinfo(board.dtype).max:
                board = label_canvas[name] = board.astype(np.uint64)
            target = board[rows, cols]
            target[found] = ids[found] + offset
            next_id[name] = top
        if progress is not None:
            progress(n, len(screen.fields))
    return Overview(data=canvas, pixel=float(pixel), origin=origin, channels=channels,
                    colors=[first[c][0] for c in channels], windows=[first[c][1] for c in channels],
                    labels={k: label_canvas[k] for k in sorted(label_canvas)})
