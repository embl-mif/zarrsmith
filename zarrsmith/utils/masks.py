"""Where the objects of an image are, from a coarse pyramid level: so a slow step (Cellpose on GPU tiles)
runs only there, not on the empty background (``zarrsmith object-mask``, ``plan-tiles --objects``).

The object mask of one timepoint is made at a coarse level, small enough to hold in memory:

1. every channel is scaled to its background noise: ``(x - median) / (1.4826 MAD)``, so channels of any
   brightness count alike, and a channel without objects adds only noise;
2. the channels are added up and blurred (Gaussian, :data:`SIGMA` voxels of the level along y and x, the
   same physical length along z);
3. the Otsu threshold of the sum splits it into objects and background. Otsu always splits, even pure
   noise, so the split is kept only when the objects stand out from the background: the median of the
   objects at least ``min_contrast`` (:data:`MIN_CONTRAST`) background noise widths (1.4826 MAD of the
   pixels below the threshold) above the median of the background. Otherwise the timepoint has objects only
   where the sum is ``outlier_contrast`` (:data:`OUTLIER_CONTRAST`) noise widths above its median, which
   finds a few small objects in a large empty field (too few for Otsu) and nothing in noise alone;
4. the mask is widened by ``margin`` voxels of the level, so the edges of objects (blurred, or finer than
   the level) stay inside it.

The mask is then used at any level of the image (:meth:`ObjectMask.box`, :meth:`ObjectMask.timepoints_in`):
a region at a finer level holds objects when the mask voxels it covers (rounded outwards) do.

A mask of the objects made with another tool is read with :func:`read_object_mask`: a
label OME-Zarr (read at a coarse level; it must cover the image, checked from the NGFF scales and
translations) or a TIFF of the image's size, every non-zero voxel an object. Its label ids are kept, so the
tiles can follow the objects one by one (:meth:`ObjectMask.object_boxes`, ``plan_tiles(per_object=True)``).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

import numpy as np

from .axes import metadata_axes
from .provenance import records

#: The mask is made at the coarsest level with at least this many voxels along y and x (else level 0).
MIN_MASK_SIZE = 128
#: The mask level must hold at most this many voxels per timepoint (all channels): it is read in memory.
MAX_MASK_VOXELS = 1e8
#: Gaussian blur of the sum of the channels, in voxels of the mask level along y and x.
SIGMA = 1.0
#: Objects must stand this many background noise widths above the background for the Otsu split to count.
MIN_CONTRAST = 4.0
#: Without a clear Otsu split, voxels this many noise widths above the median are objects.
OUTLIER_CONTRAST = 6.0
#: The mask is widened by this many voxels of its level.
MARGIN = 1


@dataclass
class ObjectMask:
    """Where the objects are: ``mask`` (bool, ``axes`` without ``c``, at pyramid ``level`` of the image), and
    per timepoint how it was found: the ``thresholds`` on the blurred sum, the ``contrast`` of the Otsu split
    and the ``method`` (``"otsu"``, ``"outliers"`` or ``"empty"``)."""

    mask: np.ndarray
    axes: str
    level: int = 0
    thresholds: list = field(default_factory=list)
    contrast: list = field(default_factory=list)
    method: list = field(default_factory=list)
    #: The label ids of a mask read from a label image (same shape as ``mask``, not widened); ``None`` for a
    #: mask found by :func:`object_mask`, whose objects are its connected components.
    labels: np.ndarray | None = None

    @property
    def spatial(self) -> str:
        return "".join(ax for ax in self.axes if ax in "zyx")

    @property
    def n_timepoints(self) -> int:
        return int(self.mask.shape[self.axes.index("t")]) if "t" in self.axes else 1

    def frames(self) -> list[np.ndarray]:
        """The mask of each timepoint (spatial axes only)."""
        if "t" not in self.axes:
            return [self.mask]
        return list(np.moveaxis(self.mask, self.axes.index("t"), 0))

    def fraction(self) -> list[float]:
        """The part of each timepoint covered by the mask."""
        return [float(f.mean()) if f.size else 0.0 for f in self.frames()]

    def check(self, shape: Mapping[str, int]) -> None:
        """Refuse an image (``shape`` of one of its levels) with other spatial axes or timepoints than the mask."""
        spatial = "".join(ax for ax in "zyx" if ax in shape)
        if set(spatial) != set(self.spatial):
            raise ValueError(f"The object mask has the spatial axes {self.spatial!r}, the image {spatial!r}.")
        if int(shape.get("t", 1)) != self.n_timepoints:
            raise ValueError(f"The object mask has {self.n_timepoints} timepoint(s), the image {shape.get('t', 1)}.")

    def record(self) -> dict:
        """What was found: the level and, per timepoint, the method, the contrast, the threshold and the part
        covered (what :func:`object_mask_to_zarr` records)."""
        return {"level": self.level, "method": list(self.method), "contrast": [round(c, 3) for c in self.contrast],
                "thresholds": [float(v) for v in self.thresholds], "fraction": self.fraction()}

    def _mask_bounds(self, bounds: Mapping[str, tuple[int, int]], shape: Mapping[str, int]) -> tuple:
        """The mask voxels covering ``bounds`` (voxels of a level of size ``shape``), rounded outwards."""
        index = []
        for ax, m in zip(self.spatial, (self.mask.shape[self.axes.index(a)] for a in self.spatial)):
            lo, hi = bounds.get(ax, (0, shape[ax]))
            n = int(shape[ax])
            index.append(slice(int(lo) * m // n, min(m, -(-int(hi) * m // n))))
        return tuple(index)

    def timepoints_in(self, bounds: Mapping[str, tuple[int, int]], shape: Mapping[str, int]) -> list[int]:
        """The timepoints with objects in ``bounds`` (``{axis: (start, stop)}``, voxels of a level of the image
        whose size is ``shape``; a missing axis is whole)."""
        index = self._mask_bounds(bounds, shape)
        return [t for t, frame in enumerate(self.frames()) if frame[index].any()]

    def region(self, bounds: Mapping[str, tuple[int, int]], shape: Mapping[str, int]) -> np.ndarray:
        """The mask over ``bounds`` (``{axis: (start, stop)}``, voxels of a level of size ``shape``) at that
        level's voxels, nearest neighbour: e.g. to zero a tile outside the objects before segmenting it, or to
        drop the labels found outside them. Axes as the mask's (t kept)."""
        self.check(shape)
        index = []
        for ax in self.axes:
            if ax == "t":
                index.append(np.arange(self.n_timepoints))
                continue
            lo, hi = bounds.get(ax, (0, shape[ax]))
            m, n = self.mask.shape[self.axes.index(ax)], int(shape[ax])
            index.append(np.minimum(np.arange(int(lo), int(hi)) * m // n, m - 1))
        return self.mask[np.ix_(*index)]

    def object_boxes(self, shape: Mapping[str, int], gap: int = 0) -> list[tuple[list[int], dict]]:
        """The objects, apart: ``[(ids, box)]``, the box around each object (of every timepoint) in voxels of a
        level of size ``shape``, rounded outwards. Boxes less than ``gap`` voxels apart are merged (with their
        ids) until no two are, so each box can be tiled on its own. The ids are the label ids of a mask read
        from a label image, else the numbers of the connected components of the mask."""
        from scipy.ndimage import find_objects, label

        self.check(shape)
        union = np.logical_or.reduce(self.frames()) if self.n_timepoints > 1 else self.frames()[0]
        components, n = label(union)
        if self.labels is not None:
            ids = (np.max(np.moveaxis(self.labels, self.axes.index("t"), 0), axis=0)
                   if "t" in self.axes else self.labels)
        groups = []
        for k, found in enumerate(find_objects(components), start=1):
            if found is None:
                continue
            box = {}
            for ax, sl in zip(self.spatial, found):
                m, n_ax = union.shape[self.spatial.index(ax)], int(shape[ax])
                box[ax] = (sl.start * n_ax // m, min(n_ax, -(-sl.stop * n_ax // m)))
            inside = components[found] == k
            names = sorted({int(v) for v in np.unique(ids[found][inside]) if v}) if self.labels is not None else [k]
            groups.append((names or [k], box))

        def near(a, b):
            return all(a[ax][0] < b[ax][1] + gap and b[ax][0] < a[ax][1] + gap for ax in a)

        while True:  # passes over the boxes, each merging a box into the first one near it, until none is
            out = []
            for box_ids, box in groups:
                for i, (other_ids, other) in enumerate(out):
                    if near(box, other):
                        joined = {ax: (min(box[ax][0], other[ax][0]), max(box[ax][1], other[ax][1])) for ax in box}
                        out[i] = (sorted(set(box_ids) | set(other_ids)), joined)
                        break
                else:
                    out.append((box_ids, box))
            if len(out) == len(groups):
                break
            groups = out
        return sorted(groups, key=lambda g: tuple(g[1][ax][0] for ax in self.spatial))

    def box(self, shape: Mapping[str, int]) -> dict[str, tuple[int, int]] | None:
        """The box around the objects of every timepoint, in voxels of a level of size ``shape`` (rounded
        outwards); ``None`` when there are none."""
        self.check(shape)
        union = np.logical_or.reduce(self.frames()) if self.n_timepoints > 1 else self.frames()[0]
        if not union.any():
            return None
        out = {}
        for i, ax in enumerate(self.spatial):
            hit = np.flatnonzero(union.any(axis=tuple(j for j in range(union.ndim) if j != i)))
            m, n = union.shape[i], int(shape[ax])
            out[ax] = (int(hit[0]) * n // m, min(n, -(-(int(hit[-1]) + 1) * n // m)))
        return out


def widen(mask: np.ndarray, margin: int = MARGIN, axes: str | None = None) -> np.ndarray:
    """``mask`` widened by ``margin`` voxels, along its spatial axes only (``axes`` names them; a ``t`` axis
    is widened timepoint by timepoint)."""
    from scipy.ndimage import binary_dilation, generate_binary_structure

    if margin <= 0 or not mask.any():
        return mask
    structure = generate_binary_structure(mask.ndim, 1)
    if axes and "t" in axes:  # no connection between timepoints
        structure = np.moveaxis(structure, axes.index("t"), 0)
        structure[0] = structure[2] = False
        structure = np.moveaxis(structure, 0, axes.index("t"))
    return binary_dilation(mask, structure=structure, iterations=int(margin))


def mask_level(image, min_size: int = MIN_MASK_SIZE) -> int:
    """The coarsest level of ``image`` with at least ``min_size`` voxels along y and x (else level 0)."""
    axes = metadata_axes(image.metadata)
    for level in range(len(image.data) - 1, -1, -1):
        shape = dict(zip(axes, image.data[level].shape))
        if all(shape.get(ax, min_size) >= min_size for ax in "yx"):
            return level
    return 0


def _median_width(values: np.ndarray) -> tuple[float, float]:
    """``(median, noise width)`` of ``values``: the width is 1.4826 MAD (the standard deviation of Gaussian
    noise), or the standard deviation when the MAD is 0 (0 for constant values)."""
    median = float(np.median(values))
    width = 1.4826 * float(np.median(np.abs(values - median)))
    return median, width if width > 0 else float(values.std())


def _noise_scaled(values: np.ndarray) -> np.ndarray:
    """``values`` in units of its noise width around its median (zeros for a constant channel)."""
    median, width = _median_width(values)
    return (values - median) / width if width > 0 else np.zeros_like(values)


def _blur_sigma(image, level: int, spatial: str, sigma: float) -> list[float]:
    """``sigma`` voxels of ``level`` along y and x, and the same physical length along z (from the scales)."""
    scales = (image.metadata.get("scales") or [None] * (level + 1))[level]
    if not scales or "z" not in spatial or len(scales) != len(spatial):
        return [sigma] * len(spatial)
    scale = dict(zip(spatial, (float(s) for s in scales)))
    lateral = scale.get("x") or scale.get("y") or 1.0
    return [sigma * lateral / scale[ax] if ax == "z" and scale[ax] > 0 else sigma for ax in spatial]


def frame_mask(planes: Sequence[np.ndarray], *, sigma: Sequence[float] | float = SIGMA,
               min_contrast: float = MIN_CONTRAST, outlier_contrast: float = OUTLIER_CONTRAST,
               margin: int = MARGIN) -> tuple[np.ndarray, float, float, str]:
    """The object mask of one timepoint from its channels (``planes``, spatial axes only): ``(mask, threshold,
    contrast, method)``, as the module describes."""
    from scipy.ndimage import gaussian_filter
    from skimage.filters import threshold_otsu

    total = np.sum([_noise_scaled(np.asarray(p, dtype=np.float32)) for p in planes], axis=0)
    total = gaussian_filter(total, sigma)
    if not np.ptp(total) > 0:
        return np.zeros(total.shape, bool), float(total.flat[0]), 0.0, "empty"
    threshold = float(threshold_otsu(total))
    above = total > threshold
    median, width = _median_width(total[~above])
    contrast = (float(np.median(total[above])) - median) / (width or 1.0)
    method = "otsu"
    if contrast < min_contrast:
        median, width = _median_width(total)
        threshold = median + outlier_contrast * width
        above = total > threshold
        method = "outliers" if above.any() else "empty"
    return widen(above, margin), threshold, float(contrast), method


def object_mask(image, *, level: int | None = None, channels: Sequence | None = None, sigma: float = SIGMA,
                min_contrast: float = MIN_CONTRAST, outlier_contrast: float = OUTLIER_CONTRAST,
                margin: int = MARGIN) -> ObjectMask:
    """The :class:`ObjectMask` of ``image`` (a ``ZarrManager``) at pyramid ``level`` (default
    :func:`mask_level`), from ``channels`` (indices or names; default all), per timepoint."""
    import dask.array as da

    from .labels import resolve_channel

    axes = metadata_axes(image.metadata)
    level = mask_level(image) if level is None else int(level)
    if not 0 <= level < len(image.data):
        raise ValueError(f"level {level} is out of range for an image with {len(image.data)} level(s).")
    data = da.asarray(image.data[level])
    shape = dict(zip(axes, data.shape))
    n_channels = shape.get("c", 1)
    names = image.metadata.get("channel_names")
    picked = sorted({resolve_channel(c, names, n_channels) for c in channels}) if channels else range(n_channels)
    voxels = int(np.prod([n for ax, n in shape.items() if ax in "zyx"])) * len(picked)
    if voxels > MAX_MASK_VOXELS:
        raise ValueError(f"Level {level} holds {voxels:,} voxels per timepoint, more than {MAX_MASK_VOXELS:.0e}: "
                         "give a coarser level, or build the pyramid (zarrsmith pyramid).")
    spatial = "".join(ax for ax in axes if ax in "zyx")
    blur = _blur_sigma(image, level, spatial, sigma)
    out_axes = "".join(ax for ax in axes if ax != "c")
    frames, thresholds, contrast, method = [], [], [], []
    for t in range(shape.get("t", 1)):
        planes = []
        for c in picked:
            index = tuple(t if ax == "t" else c if ax == "c" else slice(None) for ax in axes)
            planes.append(np.asarray(data[index]))
        mask, threshold, score, how = frame_mask(planes, sigma=blur, min_contrast=min_contrast,
                                                 outlier_contrast=outlier_contrast, margin=margin)
        frames.append(mask)
        thresholds.append(threshold)
        contrast.append(score)
        method.append(how)
    mask = np.stack(frames, axis=out_axes.index("t")) if "t" in out_axes else frames[0]
    return ObjectMask(mask, out_axes, level, thresholds, contrast, method)


def _extent(metadata) -> dict[str, tuple[float, float, float]] | None:
    """``{axis: (first edge, last edge, voxel)}`` of level 0, in physical units (the NGFF translation is the
    centre of the first voxel); ``None`` without scales."""
    from .axes import spatial_axes_in_order

    axes = metadata_axes(metadata)
    scales = (metadata.get("scales") or [None])[0]
    if not scales:
        return None
    spatial = spatial_axes_in_order(axes)
    size = dict(zip(axes, metadata["size"][0]))
    shift = (metadata.get("translations") or [None])[0] or {}
    if not isinstance(shift, Mapping):
        shift = dict(zip(spatial, shift))
    return {ax: (float(shift.get(ax, 0.0)) - s / 2, float(shift.get(ax, 0.0)) + (size[ax] - 0.5) * s, float(s))
            for ax, s in zip(spatial, (float(v) for v in scales))}


def check_alignment(mask_metadata, image_metadata, name="The mask") -> None:
    """Refuse a mask that does not cover the image: the physical extent of level 0 of each must agree within a
    voxel of the mask along every spatial axis (not checked when either has no scales)."""
    mask, image = _extent(mask_metadata), _extent(image_metadata)
    if mask is None or image is None:
        return
    for ax in set(mask) & set(image):
        tolerance = max(mask[ax][2], image[ax][2])
        if abs(mask[ax][0] - image[ax][0]) > tolerance or abs(mask[ax][1] - image[ax][1]) > tolerance:
            raise ValueError(
                f"{name} spans {mask[ax][0]:g} to {mask[ax][1]:g} along {ax}, the image {image[ax][0]:g} to "
                f"{image[ax][1]:g} (physical units): it was not made from this image, or for another region "
                "of it.")


def read_object_mask(path, *, image=None, level: int | None = None, margin: int | None = None,
                     storage_options=None) -> ObjectMask:
    """The objects of a label image made by any tool, or by
    :func:`object_mask_to_zarr`: every non-zero voxel is an object, its label id kept
    (:attr:`ObjectMask.labels`), and the mask is widened by ``margin`` voxels of the level read (the label
    ids are not). By default the margin is :data:`MARGIN`, or 0 for a mask written by
    :func:`object_mask_to_zarr` (already widened by its own margin).

    A label OME-Zarr (local or remote) is read at ``level`` (default: its coarsest with at least
    :data:`MIN_MASK_SIZE` voxels along y and x) and, when ``image`` (a ``ZarrManager``) is given, must cover
    it (:func:`check_alignment`). A TIFF (``.tif``/``.tiff``) holds the image's spatial axes (and its ``t``
    axis first, when it has one) over the whole image, at any size; ``image`` is then needed for its axes."""
    from .output_path import is_zarr_store
    from .remote import is_remote

    if is_remote(path) or is_zarr_store(path):
        from ..microscope_manager import ZarrManager
        from .provenance import steps_of

        if margin is None:
            steps = steps_of(str(path))
            margin = 0 if steps and steps[-1].get("name") == "Object mask" else MARGIN

        labels = ZarrManager(str(path), mode="r",
                             **({"storage_options": storage_options} if storage_options else {}))
        axes = metadata_axes(labels.metadata)
        if "c" in axes:
            raise ValueError(f"{path} has a channel axis: a mask has none (one label image).")
        if image is not None:
            check_alignment(labels.metadata, image.metadata, f"The mask {path}")
        level = mask_level(labels) if level is None else int(level)
        ids = np.asarray(labels.data[level])
    elif str(path).lower().endswith((".tif", ".tiff")):
        import tifffile

        if image is None:
            raise ValueError(f"A TIFF mask ({path}) needs the image, for its axes.")
        image_axes = metadata_axes(image.metadata)
        axes = "".join(ax for ax in image_axes if ax in "tzyx")
        ids = np.squeeze(tifffile.imread(str(path)))
        if ids.ndim != len(axes):
            spatial = axes.replace("t", "")
            if "t" in axes and ids.ndim == len(spatial) and dict(zip(image_axes, image.data[0].shape))["t"] == 1:
                axes = spatial
            else:
                raise ValueError(f"The TIFF mask {path} has {ids.ndim} dimension(s), the image's axes are "
                                 f"{axes!r} (t first, then {spatial!r}).")
        level = None
        margin = MARGIN if margin is None else margin
    else:
        raise ValueError(f"{path} is neither an OME-Zarr label image nor a TIFF.")
    if not np.issubdtype(ids.dtype, np.integer) and ids.dtype != bool:
        ids = np.rint(ids).astype(np.int64)
    return ObjectMask(widen(ids > 0, margin, axes), axes, level or 0, labels=ids.astype(np.int64, copy=False))


def describe(record: Mapping) -> str:
    """One line per timepoint of :meth:`ObjectMask.record`: how its objects were found and how much of it they
    cover."""
    lines = []
    methods = record["method"]
    for t, (how, score, part) in enumerate(zip(methods, record["contrast"], record["fraction"])):
        name = f"t={t}: " if len(methods) > 1 else ""
        lines.append(f"{name}{how} (contrast {score:.1f}), objects cover {100 * part:.1f} %")
    return "\n".join(lines)


@records("Object mask", "Segmentation", output="path", inputs=(("image", "image"),), inherit="image",
         result_key="result")
def object_mask_to_zarr(image, path, *, level: int | None = None, channels: Sequence | None = None,
                        sigma: float = SIGMA, min_contrast: float = MIN_CONTRAST,
                        outlier_contrast: float = OUTLIER_CONTRAST, margin: int = MARGIN,
                        zarr_format: int | None = None, overwrite: bool = False) -> dict:
    """``zarrsmith object-mask``: write the :class:`ObjectMask` of ``image`` to ``path``, a label OME-Zarr
    (uint8, 1 for objects) with the image's pyramid from the mask level on. Returns the record of what was
    found (also in the output's provenance): the level and, per timepoint, the method, the contrast, the
    threshold and the part covered."""
    from .labels import label_pyramid

    mask = object_mask(image, level=level, channels=channels, sigma=sigma, min_contrast=min_contrast,
                       outlier_contrast=outlier_contrast, margin=margin)
    labels = label_pyramid(image, mask.mask.astype(np.uint8), mask.level, levels="from_level")
    fmt = int(zarr_format or image.metadata.get("zarr_format") or 3)
    labels.to_zarr(str(path), zarr_format=fmt, ngff_version="0.4" if fmt == 2 else "0.5",
                   drop_singleton=False, overwrite=overwrite, progress=False)
    return mask.record()
