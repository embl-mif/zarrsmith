from __future__ import annotations

from collections.abc import Sequence
from typing import Optional, Union
import warnings

import dask.array as da
import numpy as np
import zarr

from .axes import normalize_axes, spatial_axis_indices, spatial_values_for_axes
from .downsampling import (
    SpatialFactor,
    axis_names_from_multiscales,
    downsample,
    level_scale_ratios_from_multiscales,
    recorded_downsampling_method,
    relative_level_factors_for_axes,
    resolve_downsampling_method,
)
from .ngff import _get_group_multiscales, _infer_data_type_from_group
from .region import selection_bounds
from .zoom import _zoom_dask, _zoom_numpy


def write_image_region(
    root: zarr.Group,
    mode: str,
    data: Union[np.ndarray, da.Array, list[Union[np.ndarray, da.Array]]],
    t: int | slice = slice(None),
    c: int | slice = slice(None),
    z: int | slice = slice(None),
    y: int | slice = slice(None),
    x: int | slice = slice(None),
    level: int = 0,
    group_name: Optional[str] = None,
    downscale_factor: SpatialFactor | None = None,
    aligned: bool = False,
    update_pyramid: bool = True,
    num_workers: int | None = None,
    progress: bool = False,
):
    """Write image data into an existing OME-Zarr pyramid region.

    The target array axes are read from the group's multiscales metadata.  Axes
    may be any subset of ``tczyx``; selectors for missing axes are ignored.
    With ``aligned=True`` the region must lie on the shard grid (chunk grid
    without shards) of every level written, else ``ValueError`` is raised
    before anything is written (see :func:`check_region_aligned`).

    With ``update_pyramid=False`` only ``level`` is written: the other levels are
    neither computed nor touched, and ``aligned=True`` checks that level alone. Use
    it when many regions are written (e.g. in parallel, one job per tile) and the
    other levels are built once at the end with
    :func:`~zarrsmith.utils.populate_pyramid.populate_pyramid`: write blocks (files) of the
    coarser levels span several regions, so refreshing them per region would make
    jobs write the same files, and edges of regions that are not multiples of the
    downscale factors would be downsampled without their neighbours.

    Every level is written by the write engine (:func:`zarrsmith.utils.block_writer.write_slabs`):
    whole task blocks (shards, or groups of whole chunks without shards) on ``num_workers`` threads (default: half of
    the cores, at most 8), slab by slab within the memory budget, so a dask array larger than the
    memory is written without computing it whole. ``progress`` shows a bar per level.
    """
    return _write_region(
        root=root,
        mode=mode,
        data=data,
        selectors={"t": t, "c": c, "z": z, "y": y, "x": x},
        level=level,
        group_name=group_name,
        downscale_factor=downscale_factor,
        expected_data_type="intensity",
        aligned=aligned,
        update_pyramid=update_pyramid,
        num_workers=num_workers,
        progress=progress,
    )


def _write_region(
    *,
    root: zarr.Group,
    mode: str,
    data: Union[np.ndarray, da.Array, list[Union[np.ndarray, da.Array]]],
    selectors: dict[str, int | slice],
    level: int,
    group_name: Optional[str],
    downscale_factor: SpatialFactor | None,
    expected_data_type: str | None = None,
    aligned: bool = False,
    update_pyramid: bool = True,
    num_workers: int | None = None,
    progress: bool = False,
    desc: str | None = None,
    config=None,
):
    """Write ``data`` into the levels of the image ``group_name`` of ``root``, see
    :func:`write_image_region`. ``config`` (a :class:`~zarrsmith.utils.ngff.ZarrWriteConfig`) sets
    the task blocks of unsharded levels (``shard_target_mb``, ``shard_exclude_axes``), and the
    threads and progress bar in place of ``num_workers`` and ``progress``; ``desc`` labels the bar
    of the first level written (``"<desc> level <i>"`` the others)."""
    if config is not None:
        num_workers, progress = config.num_workers, config.progress
    if mode not in ("r+", "a", "w"):
        raise PermissionError(
            f"Dataset opened in read-only mode ({mode!r}). Reopen with mode='r+' to allow modifications."
        )

    group = _get_nested_group(root, group_name)
    if group is None:
        available = list(root.group_keys())
        warnings.warn(f"Group {group_name!r} not found. Available root groups: {available}", UserWarning)
        return

    if expected_data_type is not None:
        actual_data_type = _infer_data_type_from_group(group)
        if actual_data_type != expected_data_type:
            raise ValueError(
                f"write_{expected_data_type}_region cannot write to a "
                f"{actual_data_type!r} dataset ({group_name or '/'})."
            )

    multiscales_all = _get_group_multiscales(group)
    if not multiscales_all:
        warnings.warn(
            f"No 'multiscales' attribute found in group {group_name or '/'!r}. Nothing to write.",
            UserWarning,
        )
        return

    multiscales = multiscales_all[0]
    datasets = multiscales.get("datasets", [])
    n_levels = len(datasets)
    if n_levels == 0:
        warnings.warn(f"Group {group_name or '/'!r} contains no pyramid datasets.", UserWarning)
        return
    if not 0 <= level < n_levels:
        raise ValueError(f"level must be in [0, {n_levels}), got {level}.")

    opened: dict = {}

    def level_array(path):
        """The array of a level, opened once per call (``None`` if missing): each open reads its
        metadata, which a fusion writing thousands of regions would otherwise read several times each."""
        if path not in opened:
            try:
                opened[path] = group[path]
            except KeyError:
                opened[path] = None
        return opened[path]

    level_arr = level_array(datasets[level]["path"])
    if level_arr is None:
        raise KeyError(f"Dataset path {datasets[level]['path']!r} not found in group {group_name or '/'!r}.")
    axes = normalize_axes(axis_names_from_multiscales(multiscales), ndim=level_arr.ndim)

    if downscale_factor is None:
        level_scale_ratios = level_scale_ratios_from_multiscales(multiscales, datasets, level)
        if level_scale_ratios is None:
            level_scale_ratios = relative_level_factors_for_axes(n_levels, level, axes, downscale_factor=2)
    else:
        level_scale_ratios = relative_level_factors_for_axes(n_levels, level, axes, downscale_factor=downscale_factor)

    if isinstance(data, (np.ndarray, da.Array)):
        if update_pyramid:
            data_list = _generate_pyramid(
                data,
                total_levels=n_levels,
                ref_level=level,
                axes=axes,
                level_scale_ratios=level_scale_ratios,
                method=_store_downsampling_method(multiscales, _infer_data_type_from_group(group)),
            )
        else:
            data_list = [None] * n_levels
            data_list[level] = data
    elif isinstance(data, list):
        data_list = list(data)
        if len(data_list) != n_levels:
            warnings.warn(
                f"Provided pyramid has {len(data_list)} levels, but dataset expects {n_levels}.",
                UserWarning,
            )
        if not update_pyramid:
            # Only the entry of `level` is written.
            if level >= len(data_list):
                warnings.warn(
                    f"update_pyramid=False writes level {level} only, but the provided pyramid "
                    f"has {len(data_list)} level(s). Nothing written.",
                    UserWarning,
                )
            data_list = [d if i == level else None for i, d in enumerate(data_list)]
    else:
        raise TypeError("data must be a NumPy array, Dask array, or list of such arrays.")

    selector_tuple = tuple(selectors.get(ax, slice(None)) for ax in ("t", "c", "z", "y", "x"))
    if aligned:
        for i, subdata in enumerate(data_list[:n_levels]):
            if subdata is None:  # not written (update_pyramid=False)
                continue
            arr_path = datasets[i]["path"]
            if level_array(arr_path) is not None and subdata.ndim == len(axes):
                index = _scale_index(selector_tuple, subdata.shape, level_scale_ratios[i], axes=axes)
                check_region_aligned(level_array(arr_path), index, axes=axes, level=i)

    # The level of the data given first: if it does not fit, nothing is written.
    order = [level] + [i for i in range(min(len(data_list), n_levels)) if i != level]
    for i in order:
        if i >= len(data_list):
            continue
        subdata = data_list[i]
        if subdata is None:  # not written (update_pyramid=False)
            continue
        arr_path = datasets[i]["path"]
        zarr_array = level_array(arr_path)
        if zarr_array is None:
            warnings.warn(f"Dataset path {arr_path!r} not found in group {group_name or '/'!r}.", UserWarning)
            continue

        if subdata.ndim != len(axes):
            message = (f"Region write for axes {''.join(axes)!r} expects {len(axes)}D data, "
                       f"got shape {subdata.shape}")
            if i == level:  # the data given does not fit: nothing would be written
                raise ValueError(f"{message} at level {i}.")
            warnings.warn(f"{message}. Skipping level {i}.", UserWarning)
            continue

        index = _scale_index(selector_tuple, subdata.shape, level_scale_ratios[i], axes=axes)

        # From the selection alone: reading the region to get its shape would read
        # (and decompress) every block before it is overwritten.
        expected_shape = _selection_shape(index, zarr_array.shape)
        if tuple(subdata.shape) != expected_shape:
            message = f"Shape mismatch for level {i}: data={tuple(subdata.shape)}, expected={expected_shape}"
            if i == level:
                raise ValueError(f"{message}.")
            warnings.warn(f"{message}. Skipping level.", UserWarning)
            continue

        region = _as_region(index, zarr_array.shape)
        if region is None:  # integer or stepped selectors: a plain write
            if isinstance(subdata, da.Array):
                subdata = subdata.compute()
            zarr_array[index] = subdata
            continue
        from .block_writer import task_block, write_slabs

        label = desc or (group_name or "image")
        write_slabs(zarr_array, subdata, region, block=task_block(zarr_array, axes, config),
                    num_workers=num_workers, progress=progress,
                    desc=label if i == order[0] else f"{label} level {i}")

    store = getattr(root, "store", None)
    if store is not None and hasattr(store, "flush"):
        store.flush()

    # A tracked image (zarrsmith allocate --track_writes) records what was written to level 0, so its
    # pyramid is built only once level 0 is complete (zarrsmith.utils.write_records).
    if level == 0 and data_list and data_list[0] is not None and data_list[0].ndim == len(axes):
        from .write_records import record_region, tracking

        image_path = getattr(store, "root", None)
        if image_path is not None and tracking(root, group_name):
            index = _scale_index(selector_tuple, data_list[0].shape, level_scale_ratios[0], axes=axes)
            record_region(image_path, dict(zip(axes, index)), group=group_name, _root=root)


def _as_region(index: tuple, shape: Sequence[int]) -> tuple[slice, ...] | None:
    """``index`` as a box of ``shape`` (slices with a start and a stop), or ``None`` when it holds
    integers, lists or steps."""
    region = []
    for sel, n in zip(index, shape):
        if not isinstance(sel, slice) or sel.step not in (None, 1):
            return None
        start, stop, _ = selection_bounds(sel, n)
        region.append(slice(start, max(start, stop)))
    return tuple(region) if len(region) == len(shape) else None


def _selection_shape(index: tuple, shape: Sequence[int]) -> tuple[int, ...]:
    """Shape of ``array[index]`` for an array of ``shape``, without reading it.

    Integers drop their axis, slices are clipped to the axis as zarr clips them,
    sequences keep one entry per value; axes past the end of ``index`` are whole.
    """
    out = []
    for axis, n in enumerate(shape):
        sel = index[axis] if axis < len(index) else slice(None)
        if isinstance(sel, (int, np.integer)):
            continue
        if isinstance(sel, slice):
            out.append(len(range(*selection_bounds(sel, n))))
        elif isinstance(sel, Sequence) and not isinstance(sel, (str, bytes)):
            out.append(len(sel))
        elif isinstance(sel, np.ndarray):
            out.append(int(sel.sum()) if sel.dtype == bool else int(sel.size))
        else:
            raise TypeError(f"Unsupported selector {sel!r} along axis {axis}.")
    return tuple(out)


def check_region_aligned(
    array: zarr.Array,
    index: tuple,
    *,
    axes: Sequence[str] | None = None,
    level: int | None = None,
) -> None:
    """Raise ``ValueError`` unless ``index`` covers whole write blocks of ``array``.

    A write block is a shard, or a chunk when the array has no shards (always on
    zarr v2). Every selected range must start on a block boundary and end on
    one or at the array's end; that is what makes concurrent writes of
    different regions safe, since no two of them touch the same file.
    """
    block = tuple(array.shards or array.chunks)
    names = list(axes) if axes is not None else [str(i) for i in range(array.ndim)]
    kind = "shard" if array.shards else "chunk"
    where = "" if level is None else f" at level {level}"
    for ax, sel, n, b in zip(names, index, array.shape, block):
        if isinstance(sel, (int, np.integer, slice)):
            start, stop, step = selection_bounds(sel, n)
            if step != 1 and b != 1:
                raise ValueError(f"Axis {ax!r}{where}: a strided selection ({sel}) cannot be aligned.")
        elif isinstance(sel, Sequence) and not isinstance(sel, (str, bytes)):
            values = sorted(int(v) + (n if v < 0 else 0) for v in sel)
            if not values:
                continue
            start, stop = values[0], values[-1] + 1
            if values != list(range(start, stop)):
                if b == 1:
                    continue
                raise ValueError(f"Axis {ax!r}{where}: a non-contiguous selection cannot be aligned.")
        else:
            continue
        if start % b or (stop % b and stop != n):
            raise ValueError(
                f"Region {start}:{stop} along axis {ax!r}{where} is not aligned with the {kind} "
                f"size {b} (array shape {tuple(array.shape)}): it must start at a multiple of {b} "
                f"and end at a multiple of {b} or at {n}."
            )


def _get_nested_group(root: zarr.Group, group_name: str | None) -> zarr.Group | None:
    """Resolve a potentially nested group path such as ``labels/nuclei``."""
    if group_name in (None, "", "/"):
        return root
    parts = [p for p in str(group_name).split("/") if p]
    group = root
    for part in parts:
        if part not in group:
            return None
        group = group[part]
    return group


def _is_reciprocal_integer_shrink(scale: Sequence[float]) -> tuple[bool, tuple[int, ...]]:
    """Return integer downsampling factors for shrink scales such as 1, 1/2, 1/4."""
    factors = []
    for value in scale:
        value = float(value)
        if value <= 0 or value > 1:
            return False, ()
        factor = 1.0 / value
        rounded = int(round(factor))
        if rounded < 1 or abs(factor - rounded) > 1e-6:
            return False, ()
        factors.append(rounded)
    return True, tuple(factors)


def _store_downsampling_method(multiscales: dict, data_type: str | None) -> str:
    """The method the coarser levels of a store are refreshed with.

    The one the store records (``multiscales`` ``type``, written by
    ``build_pyramid``, ``zarrsmith pyramid`` and ``allocate``), so a region
    write keeps the levels, and their NGFF translations, consistent. A store that
    records none (written before this was recorded, or by another tool) keeps
    ``"nearest"``, as region writes always did. So does a label store that records
    ``"mean"`` (a label group made from an image's metadata): averaging would mix ids.
    """
    from .axes import normalize_data_type

    method = recorded_downsampling_method(multiscales)
    if method is None or (method == "mean" and normalize_data_type(data_type) == "label"):
        return "nearest"
    return resolve_downsampling_method(method, data_type)


def _generate_pyramid(
    ref_data,
    total_levels: int,
    ref_level: int = 0,
    *,
    axes: str | Sequence[str] = "tczyx",
    downscale_factor: SpatialFactor = 2,
    level_scale_ratios: list[tuple[float, ...]] | None = None,
    method: str = "nearest",
):
    """Generate a full pyramid from a reference level using axis-aware zoom.

    Coarser levels that shrink by whole factors are downsampled with ``method``
    (``"nearest"``, ``"mean"`` or ``"mode"``); finer levels and other ratios are zoomed.
    """
    axes = normalize_axes(axes, ndim=ref_data.ndim)
    if level_scale_ratios is None:
        level_scale_ratios = relative_level_factors_for_axes(total_levels, ref_level, axes, downscale_factor)
    if len(level_scale_ratios) != total_levels:
        raise ValueError("level_scale_ratios must contain one entry per pyramid level.")

    zoom_fn = _zoom_dask if isinstance(ref_data, da.Array) else _zoom_numpy
    spatial_axes = spatial_axis_indices(axes)
    pyramid = [None] * total_levels
    pyramid[ref_level] = ref_data

    if not spatial_axes:
        for i in range(total_levels):
            if pyramid[i] is None:
                pyramid[i] = ref_data
        return pyramid

    for i in range(ref_level - 1, -1, -1):
        scale = tuple(
            level_scale_ratios[i + 1][axis] / level_scale_ratios[i][axis]
            for axis in range(len(spatial_axes))
        )
        pyramid[i] = zoom_fn(pyramid[i + 1], scale=scale, spatial_axes=spatial_axes)

    for i in range(ref_level + 1, total_levels):
        scale = tuple(
            level_scale_ratios[i - 1][axis] / level_scale_ratios[i][axis]
            for axis in range(len(spatial_axes))
        )
        is_integer_shrink, integer_factors = _is_reciprocal_integer_shrink(scale)
        if is_integer_shrink:
            pyramid[i] = downsample(pyramid[i - 1], integer_factors, spatial_axes, method)
        else:
            pyramid[i] = zoom_fn(pyramid[i - 1], scale=scale, spatial_axes=spatial_axes)

    return pyramid


def _scale_index(
    index_tuple,
    shape,
    scale_factor: SpatialFactor,
    axes: str | Sequence[str] = "tczyx",
):
    """Scale spatial selectors for an array with arbitrary ``tczyx`` axes."""
    axes = normalize_axes(axes, ndim=len(shape))
    if len(index_tuple) == 5:
        selectors = dict(zip(("t", "c", "z", "y", "x"), index_tuple))
    elif len(index_tuple) == 4:
        selectors = dict(zip(("t", "z", "y", "x"), index_tuple))
        selectors.setdefault("c", slice(None))
    else:
        raise ValueError("index_tuple must be ordered as (t,c,z,y,x) or (t,z,y,x).")

    spatial_factors = spatial_values_for_axes(scale_factor, axes, name="scale_factor", allow_float=True)
    spatial_iter = iter(spatial_factors)

    def scale_spatial(sel, size, factor):
        if isinstance(sel, (int, np.integer)):
            return int(sel / factor)
        if isinstance(sel, slice):
            start = None if sel.start is None else int(sel.start / factor)
            stop = size if start is None else start + size
            return slice(start, stop, None)
        if isinstance(sel, Sequence) and not isinstance(sel, (str, bytes)):
            return [int(v / factor) for v in sel]
        return sel

    out = []
    for axis_number, ax in enumerate(axes):
        sel = selectors.get(ax, slice(None))
        if ax in {"z", "y", "x"}:
            out.append(scale_spatial(sel, shape[axis_number], next(spatial_iter)))
        else:
            out.append(sel)
    return tuple(out)
