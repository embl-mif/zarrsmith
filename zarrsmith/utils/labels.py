"""Derive images from an OME-Zarr image: projections, thresholded labels, label filtering,
and channels masked by labels (``zarrsmith project``, ``threshold``, ``filter-labels``, ``mask``).

Every function takes opened images (``ZarrManager``) and returns an ``ArrayManager`` with
the new image and its metadata, to write with ``to_zarr``; nothing is written here. The
pyramid of the input is kept level for level, so the outputs line up with it.
"""
from __future__ import annotations

import copy
from typing import Mapping, Sequence

import dask.array as da
import numpy as np

from .axes import SPATIAL_AXIS_SET, UNRECORDED_SCALE_KEY, metadata_axes, spatial_axes_in_order
from .provenance import records
from .resize import resize_nearest
from .translation import drop_axes


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

#: The most, in voxels along an axis, by which pyramids built separately from the same image
#: round a level differently; :func:`grid_mismatch` refuses larger differences.
ROUNDING_VOXELS = 2


def grid_mismatch(label_shape: Sequence[int], image_shape: Sequence[int], axes: str) -> str | None:
    """``None`` when labels of ``label_shape`` lie on the grid of an image of ``image_shape`` (both
    along ``axes``), up to :data:`ROUNDING_VOXELS` of rounding per axis (which :func:`fit_shape`
    then crops or pads); otherwise a description of the two shapes. A larger difference means the
    labels are another resolution (e.g. another pyramid level): cropping or padding them would
    misplace every object."""
    if len(label_shape) != len(image_shape) or all(
            abs(int(a) - int(b)) <= ROUNDING_VOXELS for a, b in zip(label_shape, image_shape)):
        return None

    def text(shape):
        return " x ".join(str(int(n)) for n in shape)

    return f"the labels are {text(label_shape)} voxels ({', '.join(axes)}), the image {text(image_shape)}"


def fit_shape(array, shape: Sequence[int]):
    """Crop or zero-pad ``array`` (numpy or dask) at the high end of each axis to ``shape``.

    Pyramids built separately from the same image can round a coarse level a pixel or
    two differently; the origin stays where it is."""
    shape = tuple(int(n) for n in shape)
    if tuple(array.shape) == shape:
        return array
    if array.ndim != len(shape):
        raise ValueError(f"Rank mismatch: array shape {tuple(array.shape)} vs target {shape}")
    lib = da if isinstance(array, da.Array) else np
    array = array[tuple(slice(0, n) for n in shape)]
    pad = [(0, n - m) for n, m in zip(shape, array.shape)]
    if any(after for _, after in pad):
        array = lib.pad(array, pad, mode="constant", constant_values=0)
    return array


def resolve_channel(spec, names: Sequence[str] | None, n_channels: int) -> int:
    """A channel given by index (``2``, ``"2"``) or by name, as an index. ``None`` picks the only
    channel of a one-channel image (or one without a channel axis), and is refused otherwise."""
    names = list(names or [])
    if spec is None:
        if n_channels == 1:
            return 0
        raise ValueError(f"The image has {n_channels} channels: choose one by index (0-{n_channels - 1})"
                         + (f" or name ({', '.join(names)})" if names else "") + ".")
    text = str(spec).strip()
    if text.lstrip("-").isdigit():
        index = int(text)
    elif text in names:
        index = names.index(text)
    else:
        raise ValueError(f"Unknown channel {spec!r}: give an index (0-{n_channels - 1}) or one of {names}.")
    if not 0 <= index < n_channels:
        raise ValueError(f"Channel {index} is out of range for {n_channels} channel(s).")
    return index


def label_plane(image, level: int = 0, t: int = 0, *, name: str = "labels") -> np.ndarray:
    """The ``(y, x)`` labels of timepoint ``t`` at ``level`` of ``image`` (a ``ZarrManager``), the maximum
    along z (see :func:`~zarrsmith.utils.axes.max_plane`). Refuses an image that is not a label image (an
    intensity image given by mistake) or that has more than one channel; ``name`` names it in the error."""
    from .axes import max_plane

    data_type = image.metadata.get("data_type", "intensity")
    if data_type != "label":
        raise ValueError(f"{name} is not a label image (it is recorded as {data_type!r}): give a label OME-Zarr.")
    plane = max_plane(image.data[level], metadata_axes(image.metadata), t)
    if plane.shape[0] != 1:
        raise ValueError(f"{name} has {plane.shape[0]} channels; a label image has one.")
    return plane[0]


def _drop_axis_per_level(values, index: int):
    return [tuple(v for i, v in enumerate(level) if i != index) for level in values]


def _drop_spatial(metadata: dict, axis: str) -> None:
    """Remove a spatial axis from the per-spatial-axis metadata (scales, units, translations)."""
    spatial = spatial_axes_in_order(metadata_axes(metadata))
    if axis not in spatial:
        return
    i = spatial.index(axis)
    if metadata.get("scales"):
        metadata["scales"] = _drop_axis_per_level(metadata["scales"], i)
    if metadata.get("units") and len(metadata["units"]) == len(spatial):
        metadata["units"] = tuple(u for j, u in enumerate(metadata["units"]) if j != i)
    if metadata.get("translations"):
        metadata["translations"] = drop_axes(metadata["translations"], (axis,))
    if metadata.get(UNRECORDED_SCALE_KEY):
        metadata[UNRECORDED_SCALE_KEY] = tuple(a for a in metadata[UNRECORDED_SCALE_KEY] if a != axis)


def _array_manager(levels, metadata):
    from ..microscope_manager import ArrayManager

    metadata["size"] = [tuple(int(n) for n in level.shape) for level in levels]
    metadata["chunksize"] = [tuple(int(c[0]) if isinstance(c, tuple) else int(c) for c in level.chunks)
                             for level in levels]
    metadata["dtype"] = str(levels[0].dtype)
    return ArrayManager(levels, metadata)


# ---------------------------------------------------------------------------
# Projection
# ---------------------------------------------------------------------------

def project(image, *, axis: str = "z", method: str = "max"):
    """Project ``image`` (a ``ZarrManager``) along a spatial ``axis`` (``max``, ``sum`` or
    ``mean``), on every pyramid level, lazily. The axis is removed from the output and from
    its scales, units and translations; the output is intensity data (``sum`` gives
    ``float64`` for integer inputs, ``mean`` ``float32``)."""
    axis = axis.lower()
    if method not in ("max", "sum", "mean"):
        raise ValueError(f"method must be max, sum or mean, got {method!r}.")
    metadata = copy.deepcopy(image.metadata)
    axes = metadata_axes(metadata)
    if axis not in axes or axis not in SPATIAL_AXIS_SET:
        raise ValueError(f"The image has no spatial axis {axis!r} to project along (axes {axes}).")
    k = axes.index(axis)
    levels = []
    for level in image.data:
        level = da.asarray(level)
        if method == "max":
            levels.append(level.max(axis=k))
        elif method == "sum":
            levels.append(level.sum(axis=k))
        else:
            levels.append(level.mean(axis=k, dtype=np.float32).astype(np.float32))
    _drop_spatial(metadata, axis)
    metadata["axes"] = axes.replace(axis, "")
    metadata["data_type"] = "intensity"
    return _array_manager(levels, metadata)


# ---------------------------------------------------------------------------
# Threshold -> labels
# ---------------------------------------------------------------------------

def _plane(data, axes: str, fixed: Mapping[str, int]) -> np.ndarray:
    """``data`` with the axes in ``fixed`` set to an index (e.g. ``{"c": 0, "t": 2}``), loaded."""
    index = tuple(fixed[ax] if ax in fixed else slice(None) for ax in axes)
    return np.asarray(data[index])


def _channel_axes(image, channel, level: int | None = None) -> tuple[str, int]:
    """``(axes, channel index)`` of an image (and a check of ``level``, when given). An image without a
    channel axis is one channel: index 0 (``channel`` may be ``None``, ``0`` or its only name)."""
    axes = metadata_axes(image.metadata)
    if level is not None and not 0 <= level < len(image.data):
        raise ValueError(f"level {level} is out of range for an image with {len(image.data)} level(s).")
    n_channels = int(image.data[0].shape[axes.index("c")]) if "c" in axes else 1
    c = resolve_channel(channel, image.metadata.get("channel_names"), n_channels)
    return axes, c


def _label_above(core: np.ndarray, axes: str, cutoffs: Sequence[float], dtype, t0: int = 0) -> np.ndarray:
    """Connected components of the voxels of ``core`` (``axes``, no channel; numpy or dask, read one timepoint
    at a time) above the cut-off of their timepoint (``cutoffs[t0 + k]`` for its k-th timepoint), as ``dtype``."""
    from skimage.measure import label as connected_components

    if "t" in axes:
        t = axes.index("t")
        frame = [slice(None)] * len(axes)
        labels = []
        for k in range(core.shape[t]):
            frame[t] = k
            labels.append(connected_components(np.asarray(core[tuple(frame)]) > cutoffs[t0 + k]))
        labels = np.stack(labels, axis=t)
    else:
        labels = connected_components(np.asarray(core) > cutoffs[0])
    dtype = np.dtype(dtype)
    if labels.size and labels.max() > np.iinfo(dtype).max:
        raise ValueError(f"{int(labels.max())} objects do not fit in {dtype}.")
    return labels.astype(dtype)


#: An integer image is histogrammed with one bin per value (as scikit-image does) up to this many values;
#: beyond, with 256 bins between its minimum and maximum, as a float image is.
MAX_INTEGER_BINS = 1 << 24


def _histogram(array):
    """``(counts, bin_centres)`` of ``array`` exactly as ``skimage.filters.threshold_otsu`` makes them (one bin per
    value for integers, 256 bins over [min, max] otherwise), read chunk by chunk: the array is never in memory
    at once. ``None`` when the array holds a single value (its value is then the threshold)."""
    import dask

    array = da.asarray(array)
    blocks = array.to_delayed().ravel()
    dtype = np.dtype(array.dtype)
    if dtype.kind in "iu" and dtype.itemsize <= 2:  # one pass: every possible value, trimmed afterwards
        low, n = int(np.iinfo(dtype).min), 1 << (8 * dtype.itemsize)
        count = dask.delayed(lambda b: np.bincount((np.asarray(b, np.int64) - low).ravel(), minlength=n))
        counts = np.sum(dask.compute(*[count(b) for b in blocks]), axis=0)
        used = np.flatnonzero(counts)
        first, last = used[0], used[-1]
        if first == last:
            return None
        return counts[first:last + 1], np.arange(first + low, last + low + 1)
    # numpy scalars of the array's type, as scikit-image passes them: numpy then bins in that type
    lo, hi = (dtype.type(v) for v in dask.compute(array.min(), array.max()))
    if lo == hi:
        return None
    if dtype.kind in "iu" and hi - lo < MAX_INTEGER_BINS:
        n = int(hi - lo) + 1
        count = dask.delayed(lambda b: np.bincount((np.asarray(b, np.int64) - int(lo)).ravel(), minlength=n))
        counts = np.sum(dask.compute(*[count(b) for b in blocks]), axis=0)
        return counts, np.arange(int(lo), int(hi) + 1)
    count = dask.delayed(lambda b: np.histogram(np.asarray(b), bins=256, range=(lo, hi))[0])
    counts = np.sum(dask.compute(*[count(b) for b in blocks]), axis=0)
    # in the type numpy bins the array in (float32 for float32), as for the whole array
    edges = np.histogram_bin_edges(np.zeros(0, dtype=dtype), bins=256, range=(lo, hi))
    return counts, (edges[:-1] + edges[1:]) / 2.0


def otsu_value(array) -> float:
    """The Otsu threshold of ``array`` (numpy or dask), the same value as ``skimage.filters.threshold_otsu`` of
    the whole array, from a histogram made chunk by chunk (so any size, read once or twice from disk)."""
    from skimage.filters import threshold_otsu

    hist = _histogram(array)
    if hist is None:  # a single value
        return float(np.asarray(da.asarray(array).ravel()[0]))
    return float(threshold_otsu(hist=hist))


def otsu_thresholds(image, channel, *, level: int = 0) -> list[float]:
    """The Otsu threshold of one channel of ``image`` at pyramid ``level``, per timepoint (one value without a
    ``t`` axis), computed chunk by chunk over the whole level: what :func:`threshold_labels` multiplies by its
    factor. A coarser ``level`` gives nearly the same value, faster."""
    axes, c = _channel_axes(image, channel, level)
    data = da.asarray(image.data[level])
    timepoints = range(int(data.shape[axes.index("t")])) if "t" in axes else [None]

    def plane(t):  # the channel at one timepoint, lazily
        return data[tuple(c if ax == "c" else t if ax == "t" else slice(None) for ax in axes)]

    return [otsu_value(plane(t)) for t in timepoints]


def threshold_cutoffs(image, channel, *, level: int = 0, factor: float = 1.0, otsu_level: int | None = None,
                      threshold=None, otsu: Sequence[float] | None = None) -> list[float]:
    """The intensity above which a voxel is foreground, per timepoint: ``threshold`` when given (one value, or
    one per timepoint), else the Otsu threshold at ``otsu_level`` (default: ``level``) times ``factor``.
    ``otsu``: the Otsu values per timepoint, already computed (:func:`otsu_thresholds`), not computed again."""
    if threshold is None and otsu is not None:
        return [float(v) * float(factor) for v in otsu]
    axes = metadata_axes(image.metadata)
    n_t = int(image.data[0].shape[axes.index("t")]) if "t" in axes else 1
    if threshold is not None:
        values = [float(v) for v in np.atleast_1d(threshold)]
        if len(values) == 1:
            values = values * n_t
        if len(values) != n_t:
            raise ValueError(f"{len(values)} threshold values for {n_t} timepoint(s).")
        return values
    return [t * float(factor) for t in otsu_thresholds(image, channel, level=level if otsu_level is None else otsu_level)]


def threshold_region(image, channel, *, level: int = 0, roi=None, physical: bool = False, factor: float = 1.0,
                     otsu_level: int | None = None, threshold=None, cutoffs=None, dtype="uint32"):
    """Labels of the objects of one channel in a region of ``image`` at pyramid ``level``: the cut-off of the
    whole image (:func:`threshold_cutoffs`, or ``cutoffs`` already computed), so the region is segmented as the
    whole image would be, then connected components of the region alone (objects are cut at its border).

    ``roi`` is ``{axis: (start, stop)}`` on the spatial axes (voxels of ``level``, widened to whole voxels, or
    physical units with ``physical``; a missing side is the image edge). Only the region is read. Returns
    ``(labels, region, cutoffs)``: ``labels`` covers ``region.core`` without its channel axis, ready for
    :meth:`~zarrsmith.utils.region.Region.to_label_image`."""
    from .region import widen_to_voxels

    axes, c = _channel_axes(image, channel, level)
    if cutoffs is None:
        cutoffs = threshold_cutoffs(image, c, level=level, factor=factor, otsu_level=otsu_level, threshold=threshold)
    selection = {ax: tuple(bounds) if physical else widen_to_voxels(bounds) for ax, bounds in (roi or {}).items()}
    if "c" in axes:
        selection["c"] = c
    region = image.read_region(level, physical=physical, clip=True, **selection)
    core = np.take(region.core, 0, axis=region.axes.index("c")) if "c" in region.axes else region.core
    out_axes = region.axes.replace("c", "")
    t0 = region.bounds["t"][0] if "t" in out_axes else 0
    return _label_above(core, out_axes, cutoffs, dtype, t0), region, cutoffs


def format_roi(roi: Mapping[str, tuple] | None) -> str:
    """``{"y": (0, 512), "x": (None, 100)}`` as ``"y=0:512;x=:100"``, the text ``--roi`` reads."""
    def side(v):
        return "" if v is None else f"{v:g}" if isinstance(v, float) else str(v)

    return ";".join(f"{ax}={side(lo)}:{side(hi)}" for ax, (lo, hi) in (roi or {}).items())


def threshold_labels(image, channel, *, level: int = 0, method: str = "otsu", factor: float = 1.0,
                     levels: str = "all", dtype="uint32", otsu_level: int | None = None, threshold=None):
    """Labels of the objects of one channel: a global threshold (``otsu``) times ``factor`` at
    pyramid ``level``, then connected components (``skimage.measure.label``), per timepoint.

    The labelling is made once, at ``level``; the other pyramid levels are that labelling
    resized with nearest neighbour to their exact shapes, so an object keeps its id on every
    level. ``levels="all"`` keeps every level of the image (the finer ones upsampled), so the
    labels line up level for level with it; ``"from_level"`` keeps ``level`` and the coarser
    ones. The output has no channel axis and is label data.

    The Otsu threshold is computed chunk by chunk over the whole level (or at ``otsu_level``, e.g. a coarser
    one for speed); ``threshold`` (one value or one per timepoint) replaces Otsu x ``factor``. Only the
    labelling needs ``level`` in memory: for a big image, use a coarser level or :func:`threshold_region`."""
    if method != "otsu":
        raise ValueError(f"Only the otsu threshold is available, got {method!r}.")
    if levels not in ("all", "from_level"):
        raise ValueError(f"levels must be 'all' or 'from_level', got {levels!r}.")
    axes, c = _channel_axes(image, channel, level)
    cutoffs = threshold_cutoffs(image, c, level=level, factor=factor, otsu_level=otsu_level, threshold=threshold)
    channel_data = da.asarray(image.data[level])[tuple(c if ax == "c" else slice(None) for ax in axes)]
    return label_pyramid(image, _label_above(channel_data, axes.replace("c", ""), cutoffs, dtype), level, levels)


def label_pyramid(image, canonical: np.ndarray, level: int, levels: str = "all"):
    """The label image (``ArrayManager``, no channel axis) of ``canonical``, labels made at pyramid ``level`` of
    ``image``: the other levels are it resized with nearest neighbour to their exact shapes, so an object keeps
    its id on every level. ``levels="all"`` keeps every level of the image, ``"from_level"`` ``level`` and the
    coarser ones; the metadata (scales, translations) is the image's, without its channels."""
    if levels not in ("all", "from_level"):
        raise ValueError(f"levels must be 'all' or 'from_level', got {levels!r}.")
    axes = metadata_axes(image.metadata)
    metadata = copy.deepcopy(image.metadata)
    out_axes = axes.replace("c", "")
    c_index = axes.index("c") if "c" in axes else None
    keep = range(len(image.data)) if levels == "all" else range(level, len(image.data))
    out_levels = []
    for k in keep:
        shape = tuple(n for i, n in enumerate(image.data[k].shape) if i != c_index)
        chunks = tuple(int(ch[0]) for i, ch in enumerate(da.asarray(image.data[k]).chunks) if i != c_index)
        if k == level:
            array = canonical
        else:
            array = resize_nearest(canonical, shape, out_axes)
        out_levels.append(da.from_array(array, chunks=chunks))

    if c_index is not None:
        for key in ("size", "chunksize"):
            metadata[key] = _drop_axis_per_level(metadata[key], c_index)
    if levels == "from_level":
        for key in ("scales", "translations"):
            if metadata.get(key):
                metadata[key] = list(metadata[key])[level:]
    for key in ("channel_names", "channel_colors", "display_windows"):
        metadata.pop(key, None)
    metadata["axes"] = out_axes
    metadata["data_type"] = "label"
    return _array_manager(out_levels, metadata)


@records("Threshold", "Segmentation", output="path", inputs=(("image", "image"),),
         inherit="image", drop=("cutoffs",), result_key="result")
def threshold_to_zarr(image, channel, path, *, level: int = 0, factor: float = 1.0, otsu_level: int | None = None,
                      threshold=None, cutoffs=None, roi=None, physical: bool = False, levels: str = "all",
                      dtype="uint32", zarr_format: int | None = None, overwrite: bool = False) -> dict:
    """``zarrsmith threshold``: label one channel of ``image`` and write the labels to ``path``.

    Without ``roi``, the whole image (:func:`threshold_labels`, ``levels`` as there); with ``roi``, that region
    only (:func:`threshold_region`), written at its position with the pyramid of the image from ``level`` on.
    The threshold is ``cutoffs`` when already computed, else :func:`threshold_cutoffs`. The output is in the
    image's format unless ``zarr_format``. Returns the record of what was done, also recorded in the output's
    provenance (the ``result`` of its threshold step): method, channel, levels, factor, the threshold per
    timepoint, the region and the number of objects (the highest id)."""
    import zarr

    _, c = _channel_axes(image, channel, level)
    names = list(image.metadata.get("channel_names") or [])
    given = threshold is not None
    otsu_level = None if given else (level if otsu_level is None else otsu_level)
    if cutoffs is None:
        cutoffs = threshold_cutoffs(image, c, level=level, factor=factor, otsu_level=otsu_level, threshold=threshold)
    record = {"method": "given" if given else "otsu", "channel": names[c] if c < len(names) else str(c),
              "level": int(level), "otsu_level": otsu_level, "factor": None if given else float(factor),
              "cutoffs": [float(v) for v in cutoffs]}
    ngff = None if zarr_format is None else ("0.4" if int(zarr_format) == 2 else "0.5")
    if roi:
        labels, region, _ = threshold_region(image, c, level=level, roi=roi, physical=physical, cutoffs=cutoffs,
                                             dtype=dtype)
        record["roi"] = {ax: [int(v) for v in region.bounds[ax]] for ax in "zyx" if ax in region.bounds}
        record["objects"] = int(labels.max(initial=0))
        region.to_label_image(labels, str(path), dtype=dtype, overwrite=overwrite, zarr_format=zarr_format,
                              ngff_version=ngff)
    else:
        labels = threshold_labels(image, c, level=level, levels=levels, dtype=dtype, threshold=cutoffs)
        record["objects"] = int(np.asarray(labels.data[level if levels == "all" else 0]).max(initial=0))
        fmt = int(zarr_format or image.metadata.get("zarr_format") or 3)
        labels.to_zarr(str(path), zarr_format=fmt, ngff_version="0.4" if fmt == 2 else "0.5",
                       drop_singleton=False, overwrite=overwrite, progress=False)
    return record


# ---------------------------------------------------------------------------
# Filter labels by their measurements
# ---------------------------------------------------------------------------

def parse_limits(text: str | None) -> dict[str, tuple[float | None, float | None]]:
    """``"solidity:0.8:;mean_intensity_ch1:100:"`` -> ``{column: (min, max)}`` (a bound may be empty)."""
    limits: dict[str, tuple[float | None, float | None]] = {}
    for token in (text or "").split(";"):
        token = token.strip()
        if not token:
            continue
        parts = [p.strip() for p in token.split(":")]
        if len(parts) != 3 or not parts[0]:
            raise ValueError(f"Invalid filter '{token}'. Expected 'property:min:max' (either bound may be empty).")
        lo = float(parts[1]) if parts[1] else None
        hi = float(parts[2]) if parts[2] else None
        if lo is not None and hi is not None and hi <= lo:
            raise ValueError(f"Invalid filter '{token}': max must be greater than min.")
        limits[parts[0]] = (lo, hi)
    return limits


def format_limits(limits: Mapping[str, tuple[float | None, float | None]]) -> str:
    """``{column: (min, max)}`` -> ``"solidity:0.8:;area::100"``, the text :func:`parse_limits` reads
    (``zarrsmith filter-labels --filters``, the pipeline's ``filter_properties``)."""
    def number(value):
        return "" if value is None else f"{float(value):g}"
    return ";".join(f"{column}:{number(lo)}:{number(hi)}" for column, (lo, hi) in limits.items()
                    if lo is not None or hi is not None)


def limits_mask(table, limits: Mapping[str, tuple[float | None, float | None]]) -> np.ndarray:
    """Whether each row of ``table`` is within every ``{column: (min, max)}`` limit (bounds inclusive;
    a missing value is outside any bound)."""
    keep = np.ones(len(table), dtype=bool)
    for column, (lo, hi) in limits.items():
        if column not in table.columns:
            raise ValueError(f"Unknown column '{column}'. Available columns: {sorted(table.columns)}")
        if lo is not None:
            keep &= (table[column] >= lo).to_numpy()
        if hi is not None:
            keep &= (table[column] <= hi).to_numpy()
    return keep


def select_rows(table, limits: Mapping[str, tuple[float | None, float | None]]):
    """The rows of ``table`` within every ``{column: (min, max)}`` limit (bounds inclusive)."""
    return table[limits_mask(table, limits)]


def _remap_block(block: np.ndarray, lookup: np.ndarray) -> np.ndarray:
    out = np.zeros_like(block)
    inside = (block >= 0) & (block < lookup.size)
    out[inside] = lookup[block[inside]]
    return out


def filter_labels(labels, table, limits: Mapping[str, tuple[float | None, float | None]] | None = None, *,
                  relabel: bool = True):
    """Keep the labels whose row of ``table`` (a DataFrame with a ``label`` column, and a
    ``timepoint`` column for labels with a ``t`` axis, e.g. from :func:`zarrsmith.utils.measure.measure_labels`)
    is within ``limits``; every other id becomes 0, on every pyramid level, lazily.

    With ``relabel`` the kept objects are renumbered 1..N (per timepoint), the same way on
    every level. Returns ``(ArrayManager, kept rows)``; the kept rows get the new ``label``
    and the old one as ``original_label`` (next to it)."""
    if "label" not in table.columns:
        raise ValueError(f"The table has no 'label' column. Available columns: {sorted(table.columns)}")
    kept = select_rows(table, limits or {})
    metadata = copy.deepcopy(labels.metadata)
    axes = metadata_axes(metadata)
    has_t = "t" in axes
    if has_t and "timepoint" not in kept.columns:
        if int(labels.data[0].shape[axes.index("t")]) != 1:
            raise ValueError(f"The labels have a time axis (axes {axes}) but the table has no 'timepoint' column.")
        kept = kept.assign(timepoint=0)  # a single timepoint: every row is of it
        drop_timepoint = True
    else:
        drop_timepoint = False
    groups = ({int(t): sorted(int(v) for v in g["label"]) for t, g in kept.groupby("timepoint")} if has_t
              else {None: sorted(int(v) for v in kept["label"])})
    maps = {t: {old: (new if relabel else old) for new, old in enumerate(ids, start=1)} for t, ids in groups.items()}

    def lookup(mapping, dtype):
        size = (max(mapping) + 1) if mapping else 1
        table_ = np.zeros(size, dtype=dtype)
        for old, new in mapping.items():
            table_[old] = new
        return table_

    out_levels = []
    for level in labels.data:
        level = da.asarray(level)
        if not has_t:
            out_levels.append(level.map_blocks(_remap_block, lookup(maps[None], level.dtype), dtype=level.dtype))
            continue
        ti = axes.index("t")
        frames = []
        for t in range(level.shape[ti]):
            frame = da.take(level, [t], axis=ti)
            frames.append(frame.map_blocks(_remap_block, lookup(maps.get(t, {}), level.dtype), dtype=level.dtype))
        out_levels.append(da.concatenate(frames, axis=ti).rechunk(level.chunks))

    kept = kept.copy()
    position = list(kept.columns).index("label")
    if has_t:
        new = [maps[int(t)][int(v)] for t, v in zip(kept["timepoint"], kept["label"])]
    else:
        new = [maps[None][int(v)] for v in kept["label"]]
    kept["original_label"] = kept["label"]
    kept["label"] = new
    columns = [c for c in kept.columns if c not in ("label", "original_label")
               and not (drop_timepoint and c == "timepoint")]
    columns[position:position] = ["label", "original_label"]
    return _array_manager(out_levels, metadata), kept[columns]


# ---------------------------------------------------------------------------
# Mask a channel with labels
# ---------------------------------------------------------------------------

def mask_channel(image, labels, channel, *, suffix: str = "_clean", append: bool = True):
    """Zero one channel of ``image`` outside the objects of ``labels``, on every pyramid level,
    lazily. The two must share their pyramid (same number of levels, each on the image level's
    grid); a level whose shape was rounded differently (by up to :data:`ROUNDING_VOXELS`) is
    cropped or zero-padded to the image's. ``append`` keeps every
    channel and adds the masked one (named ``<name><suffix>``, with the channel's colour);
    otherwise the output holds only the masked channel."""
    metadata = copy.deepcopy(image.metadata)
    axes = metadata_axes(metadata)
    data_levels = [da.asarray(level) for level in image.data]
    if "c" not in axes:  # one channel: give it a channel axis (after t), to add the masked one next to it
        c_axis = 1 if axes.startswith("t") else 0
        data_levels = [da.expand_dims(level, axis=c_axis) for level in data_levels]
        axes = axes[:c_axis] + "c" + axes[c_axis:]
        metadata["axes"] = axes
    c_axis = axes.index("c")
    n_channels = int(data_levels[0].shape[c_axis])
    c = resolve_channel(channel, metadata.get("channel_names"), n_channels)
    label_axes = metadata_axes(labels.metadata)
    if len(image.data) != len(labels.data):
        raise ValueError(f"The image has {len(image.data)} pyramid level(s) but the labels have {len(labels.data)}: "
                         "they must share their pyramid (e.g. labels from `zarrsmith threshold` of this image).")
    if ("t" in axes) != ("t" in label_axes):
        raise ValueError(f"The image and the labels disagree on a time axis (image {axes}, labels {label_axes}).")
    if "c" in label_axes:
        raise ValueError(f"The labels have a channel axis (axes {label_axes}).")

    out_levels = []
    for i_level, (level, label_level) in enumerate(zip(data_levels, labels.data)):
        channel_data = da.take(level, [c], axis=c_axis)  # keeps a c axis of 1
        target = tuple(n for i, n in enumerate(channel_data.shape) if i != c_axis)
        mismatch = grid_mismatch(label_level.shape, target, label_axes)
        if mismatch:
            raise ValueError(f"At pyramid level {i_level}, {mismatch}: the labels are not on the image's grid "
                             "(they must share its pyramid, e.g. labels from `zarrsmith threshold` of this image).")
        lab = fit_shape(da.asarray(label_level), target)
        lab = da.expand_dims(lab, axis=c_axis)
        masked = da.where(lab != 0, channel_data, 0).astype(level.dtype)
        masked = masked.rechunk(tuple(1 if i == c_axis else ch for i, ch in enumerate(level.chunks)))
        out_levels.append(da.concatenate([level, masked], axis=c_axis) if append else masked)

    names = list(metadata.get("channel_names") or [])
    name = f"{names[c] if c < len(names) else 'channel'}{suffix}"
    colors = list(metadata.get("channel_colors") or [])
    color = colors[c] if c < len(colors) else None
    if append:
        if names:
            metadata["channel_names"] = names + [name]
        if colors:
            metadata["channel_colors"] = colors + [color or "FFFFFF"]
    else:
        metadata["channel_names"] = [name]
        if colors:
            metadata["channel_colors"] = [color or "FFFFFF"]
    metadata.pop("display_windows", None)
    metadata["data_type"] = "intensity"
    return _array_manager(out_levels, metadata)
