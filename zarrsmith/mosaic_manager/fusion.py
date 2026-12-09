"""Fuse the tiles of a :class:`~zarrsmith.mosaic_manager.MosaicManager` into one OME-Zarr image.

Fusion runs in two steps:

1. The output OME-Zarr is allocated empty, with every pyramid level and its
   metadata, as ``zarrsmith allocate`` does (:mod:`zarrsmith.utils.allocate`): the
   geometry is the plan's (:func:`plan_fusion`), so it follows the tile positions,
   flips and registrations.
2. **Level 0** is fused straight into it, region by region: for each region only
   the tile voxels that fall in it are read, downsampled and merged. A region is one
   shard of level 0 (whole chunks without shards), so workers never write the same
   file and need no locks; it is merged in pieces sized to cover whole source chunks
   in ``y``/``x`` (so compressed tile chunks are decoded about once) and cut into
   ``z`` slabs of bounded size, so memory stays bounded whatever the depth and no
   dask graph over all tiles is ever built. Sigmoid weights are only evaluated where
   tiles or groups overlap. Level 0 is written once.
3. The coarser levels are built in place from level 0 on disk, as ``zarrsmith
   pyramid`` does (:func:`~zarrsmith.utils.populate_pyramid.populate_pyramid`).

Tiles of several timepoints give one output with a ``t`` axis. The geometry (output
grid, tile offsets, transitions between tiles and groups) comes from the tiles of one
**reference timepoint**, and every timepoint is fused with it, tile by tile. Stage
positions reported at other timepoints are not used, so a position stays at the same
place throughout the output.

With ``reference_timepoint="all"`` every timepoint uses its own stage positions instead:
the output grid covers the tiles of all timepoints, and the tile offsets and transitions
are computed for each timepoint.
"""
from __future__ import annotations

import dataclasses
import contextlib
import functools
import hashlib
import itertools
import json
import logging
import math
import os
import shutil
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Union

import numpy as np
import zarr

from ..utils.allocate import build_allocation_metadata
from ..utils.axes import spatial_axes_in_order
from ..utils.chunks import auto_chunk_shape
from ..utils.create_empty_dataset import create_empty_dataset
from ..utils.downsampling import resolve_downsampling_method
from ..utils.hcs import field_identity, write_field_identity
from ..utils.ngff import ZarrWriteConfig, _resolve_format
from ..utils.output_path import has_content, has_zarr_name, output_refusal
from ..utils.populate_pyramid import populate_pyramid
from ..utils.block_writer import WorkersUnavailable
from ..utils.region import selection_bounds
from ..utils.remote import refuse_remote_output
from ..utils.to_zarr import _drop_axes_from_config_shapes
from ..utils.write_image_region import write_image_region
from ..utils.write_label_region import write_label_region
from ..utils.display_window import (DISPLAY_PERCENTILES, read_display_windows, window_from_values,
                                    write_display_windows)
from .fields import check_single_field, fields_of, multiple_fields_message
from .tile import Tile, series_keys

logger = logging.getLogger("zarrsmith")

BLENDS = ("sigmoid", "max", "sum", "midline", "none")
PROJECTIONS = (None, "max", "sum")
DATA_TYPES = ("intensity", "label")

#: Default steepness of the ``sigmoid`` transition (see :func:`fuse_tiles`).
SIGMOID_STEEPNESS = 4.0

#: Number of full-resolution z planes read at once (bounds memory per worker).
_SLAB_PLANES = 64

#: Minimum size (y, x) of the regions fused at once, in output voxels. Regions grow to
#: cover whole source chunks (see :func:`_region_shape`) and are split along z so that
#: each holds at most ``_REGION_VOXELS`` voxels.
_REGION_3D = (256, 256)
_REGION_2D = (1024, 1024)
#: Largest region side (y or x) chosen to match the source chunks, in output voxels.
_REGION_MAX = 2048
#: Voxels per 3D region piece (32 MB per float32 canvas): bounds the memory of each worker.
_REGION_VOXELS = 2**23

#: Default target shard size (MB, uncompressed) of a fused output with ``shards="auto"``.
#: Smaller than ``zarrsmith convert``'s 512 MB: every fusion worker holds one whole level-0
#: shard (twice, while it is written), and one shard is one task, so smaller shards keep
#: the memory of each worker low and let more of them work on the same output.
FUSION_SHARD_TARGET_MB = 256.0

#: Values kept from every fused region to estimate the display window (no extra reads).
_WINDOW_SAMPLES = 65536

#: ``reference_timepoint`` value that places every timepoint at its own stage positions.
ALL_TIMEPOINTS = "all"

#: Root attribute recording the timepoints and the reference of a fused timelapse.
PROVENANCE_KEY = "zarrsmith_fusion"
#: Root attribute of a fused image: the files or folders its tiles were read from.
SOURCES_KEY = "zarrsmith_sources"

#: ``format`` and ``version`` of the transforms files (see :func:`transforms_document`).
TRANSFORMS_FORMAT = "zarrsmith-fusion-transforms"
TRANSFORMS_VERSION = 1

#: ``to_zarr`` options that fusion sets itself.
_RESERVED_WRITE_OPTIONS = {"overwrite", "compute", "data_type"}


@dataclass
class _Placed:
    """A tile positioned on the output grid (integer offsets/sizes, ``z, y, x``)."""

    tile: Tile
    offset: Tuple[int, int, int]
    size: Tuple[int, int, int]


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _place_tiles(tiles: Sequence[Tile], ds: Tuple[int, int, int]):
    """Place ``tiles`` on a common output grid.

    Returns ``(placed, grid_shape, out_voxel, origin)``. All tiles must share the
    voxel size and unit. A tile covers ``shape // ds`` output voxels starting at
    ``round((tile origin - global origin) / output voxel size)``.
    """
    vox = np.array(tiles[0].voxel_size)
    for t in tiles:
        if not np.allclose(t.voxel_size, vox, rtol=1e-3):
            raise ValueError(f"Tiles must share one voxel size, got {t.voxel_size} and {tuple(vox)}.")
        if t.units != tiles[0].units:
            raise ValueError(f"Tiles must share one unit, got {t.units!r} and {tiles[0].units!r}.")
    out_vox = vox * np.array(ds)
    origin = np.min([t.origin for t in tiles], axis=0)

    placed = []
    for t in tiles:
        offset = tuple(int(v) for v in np.rint((np.array(t.origin) - origin) / out_vox))
        size = tuple(int(n) // d for n, d in zip(t.shape, ds))
        if min(size) < 1:
            raise ValueError(f"Tile of shape {t.shape} is smaller than the downsampling factor {ds}.")
        placed.append(_Placed(t, offset, size))
    grid = tuple(int(v) for v in np.max([[o + s for o, s in zip(p.offset, p.size)] for p in placed], axis=0))
    return placed, grid, tuple(out_vox), tuple(float(v) for v in origin)


def _crop_bounds(crop, grid: Tuple[int, int, int]) -> List[Tuple[int, int]]:
    """``(start, stop)`` per ``z, y, x`` axis from a ``{"z": slice, ...}`` crop on the output grid."""
    bounds = []
    for axis, n in zip("zyx", grid):
        sel = (crop or {}).get(axis, (crop or {}).get(axis.upper(), slice(None)))
        if not isinstance(sel, (int, np.integer, slice)):
            raise ValueError(f"crop[{axis!r}] must be a slice or an integer, got {sel!r}.")
        start, stop, step = selection_bounds(sel, n)
        if step != 1:
            raise ValueError(f"crop[{axis!r}] cannot have a step; use the downsampling factor instead.")
        if stop <= start:
            raise ValueError(f"crop[{axis!r}] is empty for an output of size {n} along {axis}.")
        bounds.append((start, stop))
    return bounds


def _downsample(block: np.ndarray, ds: Tuple[int, int, int]) -> np.ndarray:
    """Block-mean downsample a block whose shape is a multiple of ``ds``, to float32."""
    if ds == (1, 1, 1):
        return block.astype(np.float32)
    nz, ny, nx = block.shape
    r = block.reshape(nz // ds[0], ds[0], ny // ds[1], ds[1], nx // ds[2], ds[2])
    return r.mean(axis=(1, 3, 5), dtype=np.float32)


def _subsample(block: np.ndarray, ds: Tuple[int, ...]) -> np.ndarray:
    """Downsample a block whose shape is a multiple of ``ds`` by keeping the first voxel
    of every ``ds`` block, unchanged (``blend="none"``: label values are never mixed)."""
    return block[tuple(slice(None, None, d) for d in ds)]


def _cast(arr: np.ndarray, dtype: np.dtype) -> np.ndarray:
    """Cast a float array to ``dtype``, rounding and clipping for integers."""
    dtype = np.dtype(dtype)
    if arr.dtype == dtype:
        return arr
    if np.issubdtype(dtype, np.integer) and np.issubdtype(arr.dtype, np.integer):
        info = np.iinfo(dtype)
        return np.clip(arr, info.min, info.max).astype(dtype)
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        return np.clip(np.rint(arr), info.min, info.max).astype(dtype)
    return arr.astype(dtype)


def _combine(acc: np.ndarray, cov: np.ndarray, blk: np.ndarray, blend: str) -> None:
    """Merge ``blk`` into the ``acc`` view in place (``cov`` marks voxels already written)."""
    if blend == "sum":
        acc += blk
    else:  # max / midline: running maximum within a group
        acc[...] = np.where(cov, np.maximum(acc, blk), blk)
    cov[...] = True


def _group_extents(placed: Sequence[_Placed], axis: int, key: str = "group") -> Dict[Optional[str], Tuple[int, int]]:
    """``(start, stop)`` of every group along ``axis``, in output voxels. ``key`` is the
    tile attribute that names the groups: ``"group"`` or ``"camera"``."""
    extents: Dict[Optional[str], List[int]] = {}
    for p in placed:
        lo, hi = p.offset[axis], p.offset[axis] + p.size[axis]
        e = extents.setdefault(getattr(p.tile, key), [lo, hi])
        e[0], e[1] = min(e[0], lo), max(e[1], hi)
    return {g: (lo, hi) for g, (lo, hi) in extents.items()}


def _ordered_groups(placed: Sequence[_Placed], axis: int, key: str, order: Optional[Dict]) -> List[tuple]:
    """``(group, (start, stop))`` along ``axis``, by ``order`` (rank of each group, lowest
    first) when given, then by the centre of their extent."""
    order = order or {}
    return sorted(_group_extents(placed, axis, key).items(),
                  key=lambda kv: (order.get(kv[0], 0), kv[1][0] + kv[1][1]))


def _midline_ranges(placed: Sequence[_Placed], axis: int, key: str = "group",
                    order: Optional[Dict] = None) -> Dict[Optional[str], Tuple[float, float]]:
    """Owner interval (output voxels, along ``axis``) of every group.

    Groups are ordered by the centre of their extent (or by ``order``, see
    :func:`_ordered_groups`); consecutive groups are separated at the middle of their
    overlap (or of the gap between them).
    """
    ordered = _ordered_groups(placed, axis, key, order)
    cuts = [(a[1][1] + b[1][0]) / 2 for a, b in zip(ordered[:-1], ordered[1:])]
    bounds = [-math.inf] + cuts + [math.inf]
    return {g: (bounds[i], bounds[i + 1]) for i, (g, _) in enumerate(ordered)}


def _sigmoid_transitions(placed: Sequence[_Placed], axis: int, key: str = "group",
                         order: Optional[Dict] = None) -> Dict[Optional[str], List[Tuple[int, int, int]]]:
    """Overlaps of every group with its neighbours along ``axis`` (groups ordered as for
    ``midline``), as ``(start, stop, direction)`` in output voxels: ``+1`` if the
    group's weight rises across the overlap, ``-1`` if it falls."""
    ordered = _ordered_groups(placed, axis, key, order)
    out: Dict[Optional[str], List[Tuple[int, int, int]]] = {g: [] for g, _ in ordered}
    for (ga, (alo, ahi)), (gb, (blo, bhi)) in zip(ordered[:-1], ordered[1:]):
        start, stop = max(alo, blo), min(ahi, bhi)
        if stop > start:  # groups separated by a gap never meet
            out[ga].append((start, stop, -1))
            out[gb].append((start, stop, +1))
    return out


# ---------------------------------------------------------------------------
# one tile inside one output region
# ---------------------------------------------------------------------------

@dataclass
class _Region:
    """One output region of one channel and the tiles that overlap it."""

    channel_index: int
    bounds: Tuple[int, int, int, int]  # y0, y1, x0, x1 in output voxels
    placed: List[_Placed]
    midline: Optional[tuple]
    transitions: Optional[tuple] = None  # sigmoid: (axis, _sigmoid_transitions(...))
    zrange: Tuple[int, int] = (0, 0)  # z0, z1 in output voxels (whole depth for projections)
    time_index: Optional[int] = None  # position on the output t axis, None without one
    samples: int = _WINDOW_SAMPLES  # values kept for the display window
    key: str = "group"  # tile attribute naming the groups that are blended: "group" or "camera"
    piece: Optional[Tuple[int, int, int]] = None  # (z, y, x) size merged at once; None: the whole region


def _source_chunks(data) -> Optional[Tuple[int, int, int]]:
    """``(z, y, x)`` chunk shape of a tile's data (zarr, h5py, dask, ...), or ``None``."""
    chunks = getattr(data, "chunksize", None)  # dask: ``chunks`` holds per-block sizes
    if chunks is None:
        chunks = getattr(data, "chunks", None)
    try:
        chunks = tuple(int(c) for c in chunks)
    except (TypeError, ValueError):
        return None
    return chunks if len(chunks) == 3 and all(c > 0 for c in chunks) else None


def _region_shape(tiles: Sequence[Tile], grid: Tuple[int, int, int], ds: Tuple[int, int, int],
                  flat: bool) -> Tuple[int, int, int]:
    """``(z, y, x)`` size of the output regions fused at once, in output voxels.

    A region is read in one go from every tile it overlaps, and a compressed source
    chunk is decoded in full by every region that touches it. So regions are made at
    least as large as the (downsampled) source chunks in y and x, preferably twice as
    large, which keeps the number of times each chunk is decoded close to one. Along
    z, 3D regions are cut into slabs of whole source chunks so that a region holds
    about ``_REGION_VOXELS`` voxels whatever the depth. Projections keep the whole z
    range (it is reduced while reading).
    """
    base = _REGION_2D if flat else _REGION_3D
    src = _source_chunks(tiles[0].data) if tiles else None
    cz = 1
    ry, rx = base
    if src is not None:
        cz, cy, cx = (max(1, -(-c // d)) for c, d in zip(src, ds))
        for mult in (2, 1):
            ry = max(base[0], min(mult * cy, _REGION_MAX))
            rx = max(base[1], min(mult * cx, _REGION_MAX))
            if flat or cz * ry * rx <= _REGION_VOXELS:
                break
    ry, rx = min(ry, grid[1]), min(rx, grid[2])
    if flat:
        return grid[0], ry, rx
    rz = max(1, _REGION_VOXELS // (ry * rx))
    if cz > 1:  # whole source chunks along z
        rz = max(cz, rz - rz % cz)
    return min(rz, grid[0]), ry, rx


def _overlap(p: _Placed, region, zrange: Tuple[int, int]):
    """Output-grid ranges ``(k0, k1, j0, j1, i0, i1)`` where tile ``p`` meets ``region``
    (``y0, y1, x0, x1``) within ``zrange`` (``z0, z1``), or ``None``."""
    y0, y1, x0, x1 = region
    oz, oy, ox = p.offset
    sz, sy, sx = p.size
    k0, k1 = max(zrange[0], oz), min(zrange[1], oz + sz)
    j0, j1 = max(y0, oy), min(y1, oy + sy)
    i0, i1 = max(x0, ox), min(x1, ox + sx)
    if k1 <= k0 or j1 <= j0 or i1 <= i0:
        return None
    return k0, k1, j0, j1, i0, i1


def _target(p: _Placed, region, zrange: Tuple[int, int], flat: bool):
    """Canvas slices of ``region`` covered by tile ``p`` (``None`` if they do not overlap)."""
    ov = _overlap(p, region, zrange)
    if ov is None:
        return None
    k0, k1, j0, j1, i0, i1 = ov
    yx = (slice(j0 - region[0], j1 - region[0]), slice(i0 - region[2], i1 - region[2]))
    return yx if flat else (slice(k0 - zrange[0], k1 - zrange[0]),) + yx


def _layout_blocks(index: int, channel: str, placed: Sequence[_Placed], yx: Tuple[int, int], depth: int,
                   region: Tuple[int, int, int], blend: str, axis: int, key: str = "group",
                   order: Optional[Dict] = None) -> List[tuple]:
    """The regions of one channel that hold tiles of the layout ``placed``, see :class:`_RegionSeries`.

    ``region`` is the ``(z, y, x)`` size of a region. Looks up the regions of every tile, so
    the cost follows the tiles and not the regions of the whole output. ``key`` and
    ``order`` name and order the blended groups (see :func:`_ordered_groups`).
    """
    cz, cy, cx = region
    cells: Dict[Tuple[int, int, int], List[int]] = {}
    for i, p in enumerate(placed):
        ranges = []
        for offset, size, stop, step in zip(p.offset, p.size, (depth,) + yx, region):
            lo, hi = max(offset, 0), min(offset + size, stop)
            ranges.append(range(lo // step, (hi - 1) // step + 1) if hi > lo else range(0))
        for k in ranges[0]:
            for j in ranges[1]:
                for n in ranges[2]:
                    cells.setdefault((j, n, k), []).append(i)
    midline = (axis, _midline_ranges(placed, axis, key, order)) if blend in ("midline", "none") else None
    transitions = (axis, _sigmoid_transitions(placed, axis, key, order)) if blend == "sigmoid" else None
    return [(index, channel,
             (j * cy, min((j + 1) * cy, yx[0]), n * cx, min((n + 1) * cx, yx[1])),
             (k * cz, min((k + 1) * cz, depth)),
             midline, transitions, cells[(j, n, k)])
            for j, n, k in sorted(cells)]


def _read_block(job) -> np.ndarray:
    """Read and downsample the part of one tile inside one region (runs in workers).

    Returns float32 ``(h, w)`` for projections, ``(d, h, w)`` otherwise. Positions are
    those of the tile flipped along ``Tile.flip``: the matching data range is read and
    mirrored. With ``exact`` (``blend="none"``) the values keep the tile dtype and are
    downsampled by keeping one voxel per block instead of the mean.
    """
    p, region, zrange, ds, projection = job[:5]
    exact = len(job) > 5 and job[5]
    shrink = _subsample if exact else _downsample
    k0, k1, j0, j1, i0, i1 = _overlap(p, region, zrange)
    oz, oy, ox = p.offset
    dz, dy, dx = ds
    nz, ny, nx = p.tile.shape
    fz, fy, fx = p.tile.flip
    src_y = _source_slice((j0 - oy) * dy, (j1 - oy) * dy, ny, fy)
    src_x = _source_slice((i0 - ox) * dx, (i1 - ox) * dx, nx, fx)
    data = p.tile.data

    def read(z_start: int, z_stop: int) -> np.ndarray:
        raw = np.asarray(data[_source_slice(z_start, z_stop, nz, fz), src_y, src_x])
        return _flip(raw, (fz, fy, fx))

    if projection is not None:  # reduce over z at full resolution first, then downsample in yx
        if k0 == oz and k1 == oz + p.size[0]:
            z_start, z_stop = 0, nz  # whole tile, including trailing planes
        else:  # z crop
            z_start, z_stop = (k0 - oz) * dz, (k1 - oz) * dz
        reduced = None
        for z in range(z_start, z_stop, _SLAB_PLANES):
            raw = read(z, min(z + _SLAB_PLANES, z_stop))
            if projection == "max":
                part = raw.max(axis=0)
                reduced = part if reduced is None else np.maximum(reduced, part)
            else:
                part = raw.sum(axis=0, dtype=np.float32)
                reduced = part if reduced is None else reduced + part
        return shrink(reduced[None], (1, dy, dx))[0]

    out = np.empty((k1 - k0, j1 - j0, i1 - i0), p.tile.dtype if exact else np.float32)
    step = max(1, _SLAB_PLANES // dz)
    for a in range(k0, k1, step):
        b = min(a + step, k1)
        out[a - k0 : b - k0] = shrink(read((a - oz) * dz, (b - oz) * dz), ds)
    return out


def _source_slice(start: int, stop: int, n: int, flipped: bool) -> slice:
    """Data indices of the range ``[start, stop)`` of an axis of length ``n``, counted on
    the flipped axis when ``flipped`` (the data read must then be reversed)."""
    return slice(n - stop, n - start) if flipped else slice(start, stop)


def _flip(arr: np.ndarray, flips: Sequence[bool]) -> np.ndarray:
    """``arr`` reversed along the axes where ``flips`` is true (a view)."""
    axes = tuple(i for i, f in enumerate(flips) if f)
    return np.flip(arr, axes) if axes else arr


def _merge_groups(canvases, midline, region, flat: bool, shape, z0: int = 0) -> np.ndarray:
    """Merge per-group canvases: each group wins on its own side of the cut, others fill gaps."""
    if len(canvases) == 1:
        return next(iter(canvases.values()))[0]
    y0, _, x0, _ = region
    axis, ranges = midline  # axis is an index into (z, y, x)
    start = (y0, x0)[axis - 1] if axis > 0 else z0
    arr_axis = (axis - 1) if flat else axis  # canvas axis of the midline axis
    length = shape[arr_axis]
    pos = start + np.arange(length) + 0.5
    bshape = [1] * len(shape)
    bshape[arr_axis] = length

    result = np.zeros(shape, next(iter(canvases.values()))[0].dtype)
    filled = np.zeros(shape, bool)
    for g, (lo, hi) in ranges.items():
        if g not in canvases:
            continue
        acc, cov = canvases[g]
        m = ((pos >= lo) & (pos < hi)).reshape(bshape) & cov
        result[m] = acc[m]
        filled |= m
    for acc, cov in canvases.values():
        m = ~filled & cov
        result[m] = acc[m]
        filled |= m
    return result


# Sigmoid blending: every voxel is a weighted mean of the tiles that cover it. A
# tile's weight is d**steepness, with d the distance from the voxel to the tile's
# border (multiplied over the axes), so where two tiles overlap the share of one
# is 1 / (1 + (d_other / d_self)**steepness) = sigmoid(steepness * ln(d_self / d_other)):
# 0 at its border, 1/2 in the middle of the overlap and 1 at the other tile's
# border, whatever the overlap width. Groups are then merged the same way across
# each overlap with their neighbour along the midline axis, so the switch happens
# where ``midline`` cuts, but smoothly. Weights are kept as logarithms and summed
# with a running maximum (a streaming softmax), so tiny weights never underflow.

def _log_border_distance(start: int, size: int, lo: int, hi: int) -> np.ndarray:
    """ln of the distance from the centres of output voxels ``lo..hi`` to the nearer
    border of the interval ``[start, start + size)`` (all inside it)."""
    pos = np.arange(lo, hi, dtype=np.float64) + 0.5 - start
    return np.log(np.minimum(pos, size - pos))


def _tile_log_weight(p: _Placed, region, zrange: Tuple[int, int], flat: bool, steepness: float) -> np.ndarray:
    """Log weight of tile ``p`` on its part of ``region`` (shape of :func:`_read_block`)."""
    k0, k1, j0, j1, i0, i1 = _overlap(p, region, zrange)
    ly = _log_border_distance(p.offset[1], p.size[1], j0, j1)[:, None]
    lx = _log_border_distance(p.offset[2], p.size[2], i0, i1)[None, :]
    lw = ly + lx
    if not flat:
        lw = _log_border_distance(p.offset[0], p.size[0], k0, k1)[:, None, None] + lw
    return (steepness * lw).astype(np.float32)


def _softmax_add(state, sel, values: np.ndarray, log_weight: np.ndarray, mask=None) -> None:
    """Add ``values`` with weights ``exp(log_weight)`` to the running weighted sum
    ``state = (acc, wsum, log_max)`` at ``sel`` (a tuple of slices), in place.

    Only voxels where ``mask`` is true are updated (all of them when ``None``).
    ``log_weight`` may be any array broadcastable to the selection.

    Equivalent to ``new = max(old, lw); acc = acc * exp(old - new) + exp(lw - new) * v``
    (and likewise for ``wsum``), but one of the two exponentials is always
    ``exp(0) = 1``, so a single ``exp(-|lw - old|)`` is computed and the updates are
    done in place on the voxels where each case applies. The result is identical.
    """
    acc, wsum, log_max = (a[sel] for a in state)
    d = log_weight - log_max  # +inf where nothing was added yet (log_max = -inf)
    up = d > 0  # the new value carries the largest weight: rescale what is there
    e = np.negative(np.abs(d, out=d), out=d)
    np.exp(e, out=e)
    keep = ~up
    if mask is not None:
        up &= mask
        keep &= mask
    ev = np.multiply(e, values)
    np.multiply(acc, e, out=acc, where=up)
    np.add(acc, values, out=acc, where=up)
    np.add(acc, ev, out=acc, where=keep)
    np.multiply(wsum, e, out=wsum, where=up)
    np.add(wsum, np.float32(1), out=wsum, where=up)
    np.add(wsum, e, out=wsum, where=keep)
    np.copyto(log_max, np.broadcast_to(log_weight, log_max.shape), where=up)


def _runs(flags: np.ndarray) -> List[slice]:
    """Slices of the runs of ``True`` in a 1D boolean array."""
    edges = np.flatnonzero(np.diff(np.concatenate(([False], flags, [False])).astype(np.int8)))
    return [slice(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])]


def _sigmoid_add(state, sl, blk: np.ndarray, log_weight: np.ndarray, previous: List[tuple]) -> None:
    """Add tile block ``blk`` at canvas slices ``sl`` to a group's softmax ``state``.

    Where no tile was added before (most of a tile, away from the overlaps), the
    weighted sum is simply initialised with the tile; the weighted update of
    :func:`_softmax_add` only runs on the boxes where the tile meets the tiles in
    ``previous`` (their canvas slices, to which ``sl`` is then appended). The
    result is identical to running :func:`_softmax_add` on the whole block.
    """
    overlaps = []
    for q in previous:
        inter = [slice(max(a.start, b.start), min(a.stop, b.stop)) for a, b in zip(sl, q)]
        if all(i.stop > i.start for i in inter):
            overlaps.append(tuple(slice(i.start - a.start, i.stop - a.start) for i, a in zip(inter, sl)))
    previous.append(sl)
    acc, wsum, log_max = (a[sl] for a in state)
    if not overlaps:
        acc[...] = blk
        wsum[...] = 1
        log_max[...] = log_weight
        return
    todo = np.zeros(blk.shape, bool)
    for o in overlaps:
        todo[o] = True
    fresh = ~todo
    np.copyto(acc, blk, where=fresh)
    np.copyto(wsum, np.float32(1), where=fresh)
    np.copyto(log_max, log_weight, where=fresh)
    for o in overlaps:  # boxes may overlap each other: every voxel is updated once
        mask = todo[o]
        if mask.any():
            _softmax_add(state, tuple(slice(a.start + b.start, a.start + b.stop) for a, b in zip(sl, o)),
                         blk[o], log_weight[o], mask=mask)
            todo[o] = False


def _new_softmax_state(shape):
    return np.zeros(shape, np.float32), np.zeros(shape, np.float32), np.full(shape, -np.inf, np.float32)


def _group_log_weight(transitions, pos: np.ndarray, steepness: float) -> np.ndarray:
    """Log weight of a group at voxel centres ``pos`` along the midline axis: across
    each overlap with a neighbour, ``steepness * ln`` of the relative distance from the
    side where the group comes in; 0 (full weight) outside its overlaps."""
    lw = np.zeros(pos.shape, np.float64)
    for start, stop, direction in transitions:
        d = pos - start if direction > 0 else stop - pos
        lw += np.log(np.clip(d, 0.5, stop - start - 0.5) / (stop - start - 0.5))
    return steepness * lw


def _merge_sigmoid(canvases, transitions, region, flat: bool, shape, steepness: float,
                   z0: int = 0) -> np.ndarray:
    """Weighted mean of every group, then of the groups across their overlaps."""
    means = {}
    for g, (acc, wsum, _) in canvases.items():
        cov = wsum > 0
        mean = np.zeros(shape, np.float32)
        np.divide(acc, wsum, out=mean, where=cov)
        means[g] = (mean, cov)
    if len(means) == 1:
        return next(iter(means.values()))[0]

    y0, _, x0, _ = region
    axis, per_group = transitions  # axis is an index into (z, y, x)
    start = (y0, x0)[axis - 1] if axis > 0 else z0
    arr_axis = (axis - 1) if flat else axis
    length = shape[arr_axis]
    pos = start + np.arange(length) + 0.5
    bshape = [1] * len(shape)
    bshape[arr_axis] = length
    # Where a single group covers a voxel its weighted mean is its own value; the
    # weighted merge only runs on the slabs (along the midline axis) where groups meet.
    count = np.zeros(shape, np.uint8)
    result = np.zeros(shape, np.float32)
    for mean, cov in means.values():
        count += cov
        np.copyto(result, mean, where=cov)
    shared = count > 1
    other = tuple(i for i in range(len(shape)) if i != arr_axis)
    for run in _runs(shared.any(axis=other)):
        sel = [slice(None)] * len(shape)
        sel[arr_axis] = run
        sel = tuple(sel)
        state = _new_softmax_state(result[sel].shape)
        everything = (slice(None),) * len(shape)
        for g, (mean, cov) in means.items():
            lw = _group_log_weight(per_group[g], pos[run], steepness).astype(np.float32)
            bshape[arr_axis] = run.stop - run.start
            _softmax_add(state, everything, mean[sel], lw.reshape(bshape), mask=cov[sel])
        acc, wsum, _ = state
        merged = np.zeros(acc.shape, np.float32)
        np.divide(acc, wsum, out=merged, where=wsum > 0)
        np.copyto(result[sel], merged, where=shared[sel])
    return result


def _merge_views(canvases, sigmoid: bool, shape, projection: str) -> np.ndarray:
    """Projections of several cameras: the maximum of the views (``projection="max"``) or
    their mean (``"sum"``), where they cover the region."""
    result = np.zeros(shape, np.float32)
    count = np.zeros(shape, np.uint8)
    for canvas in canvases.values():
        if sigmoid:
            acc, wsum, _ = canvas
            cov = wsum > 0
            view = np.zeros(shape, np.float32)
            np.divide(acc, wsum, out=view, where=cov)
        else:
            view, cov = canvas
        if projection == "max":
            np.copyto(result, np.where(count > 0, np.maximum(result, view), view), where=cov)
        else:
            np.add(result, view, out=result, where=cov)
        count += cov
    if projection != "max":
        np.divide(result, count, out=result, where=count > 1)
    return result


def _fuse_region(r: _Region, out, ds, projection, blend, dtype,
                 steepness: float = SIGMOID_STEEPNESS, axes: str = "czyx",
                 data_type: str = "intensity") -> np.ndarray:
    """Read the tiles of region ``r``, merge them, write the region into level 0 of the
    OME-Zarr image at ``out`` and return a small sample of its non-zero values (for the
    display window).

    Runs in the workers: regions are whole write blocks of level 0 (shards, or chunks
    without shards), so two regions never write the same file and need no lock. A
    region is merged ``r.piece`` at a time, which bounds the memory of the canvases,
    and written in one go with :func:`~zarrsmith.utils.write_image_region.write_image_region`
    (:func:`~zarrsmith.utils.write_label_region.write_label_region` for labels), level 0
    only and checked against the block grid; the coarser levels are built afterwards.
    ``axes`` are the axes of the output (singleton axes may have been left out).
    """
    flat = projection is not None
    y0, y1, x0, x1 = r.bounds
    z0, z1 = r.zrange
    shape = (y1 - y0, x1 - x0) if flat else (z1 - z0, y1 - y0, x1 - x0)
    pz, py, px = r.piece or (z1 - z0, y1 - y0, x1 - x0)
    pz = z1 - z0 if flat else pz  # projections: the whole depth is reduced while reading
    if pz >= z1 - z0 and py >= y1 - y0 and px >= x1 - x0:
        block = _merge_region(r, ds, projection, blend, dtype, steepness)
    else:
        block = np.zeros(shape, np.dtype(dtype))
        for a0, b0, c0 in itertools.product(range(z0, z1, pz), range(y0, y1, py), range(x0, x1, px)):
            bounds, zrange = (b0, min(b0 + py, y1), c0, min(c0 + px, x1)), (a0, min(a0 + pz, z1))
            inside = [p for p in r.placed if _overlap(p, bounds, zrange) is not None]
            if not inside:
                continue  # stays 0
            local = (slice(bounds[0] - y0, bounds[1] - y0), slice(bounds[2] - x0, bounds[3] - x0))
            if not flat:
                local = (slice(zrange[0] - z0, zrange[1] - z0),) + local
            piece = dataclasses.replace(r, bounds=bounds, zrange=zrange, placed=inside, piece=None)
            block[local] = _merge_region(piece, ds, projection, blend, dtype, steepness)
    _write_fused_region(out, block, r, flat, axes, data_type)
    values = block.ravel()[:: max(1, block.size // r.samples)]
    return values[values != 0]


#: The output groups the fusion of this process has opened, by path (see :func:`_output_group`).
_OPEN_OUTPUTS: Dict[str, zarr.Group] = {}


def _output_group(out) -> zarr.Group:
    """The output image ``out``, opened once per process for the regions of one fusion, instead of
    once per region: opening reads its metadata, and a fusion writes thousands of regions, from
    worker processes on a network drive. Worker processes end with their fusion; in this process,
    :func:`_fuse_level0` forgets the groups once its regions are written."""
    key = str(out)
    root = _OPEN_OUTPUTS.get(key)
    if root is None:
        root = _OPEN_OUTPUTS[key] = zarr.open_group(key, mode="r+")
    return root


def _write_fused_region(out, block: np.ndarray, r: _Region, flat: bool, axes: str, data_type: str) -> None:
    """Write the fused ``block`` of region ``r`` into level 0 of ``out``, nothing else.

    Selectors of axes the output does not have (singletons left out) are ignored by the
    region writers; ``block`` is given the output's axes, 1 along ``t`` and ``c``. The
    image is the root of ``out`` (``group_name=None``: ``write_label_region`` would
    otherwise look for ``labels/nuclei``).
    """
    y0, y1, x0, x1 = r.bounds
    z0, z1 = r.zrange
    selectors = {"c": slice(r.channel_index, r.channel_index + 1), "y": slice(y0, y1), "x": slice(x0, x1)}
    if r.time_index is not None:
        selectors["t"] = slice(r.time_index, r.time_index + 1)
    if not flat:
        selectors["z"] = slice(z0, z1)
    sizes = {"t": 1, "c": 1, "z": z1 - z0, "y": y1 - y0, "x": x1 - x0}
    data = block.reshape(tuple(sizes[ax] for ax in axes))
    root = _output_group(out)
    writer = write_label_region if data_type == "label" else write_image_region
    # one thread: the region is one worker's task, and the workers already use the cores
    writer(root, "r+", data, level=0, group_name=None, aligned=True, update_pyramid=False, num_workers=1,
           **selectors)


def _merge_region(r: _Region, ds, projection, blend, dtype, steepness: float) -> np.ndarray:
    """Read the tiles of region ``r`` and merge them into one block of ``dtype``."""
    flat = projection is not None
    y0, y1, x0, x1 = r.bounds
    z0, z1 = r.zrange
    shape = (y1 - y0, x1 - x0) if flat else (z1 - z0, y1 - y0, x1 - x0)
    sigmoid = blend == "sigmoid"
    exact = blend == "none"
    canvases: Dict[Optional[str], tuple] = {}
    filled: Dict[Optional[str], List[tuple]] = {}  # sigmoid: canvas slices of the tiles added so far
    best: Dict[Optional[str], np.ndarray] = {}  # none: log border distance of the tile kept at each voxel
    for p in r.placed:
        key = getattr(p.tile, r.key) if blend in ("midline", "sigmoid", "none") else None
        if key not in canvases:
            if sigmoid:
                canvases[key] = _new_softmax_state(shape)
            else:
                canvases[key] = (np.zeros(shape, np.dtype(dtype) if exact else np.float32), np.zeros(shape, bool))
            if exact:
                best[key] = np.full(shape, -np.inf, np.float32)
        sl = _target(p, r.bounds, r.zrange, flat)
        blk = _read_block((p, r.bounds, r.zrange, ds, projection, exact))
        if sigmoid:
            _sigmoid_add(canvases[key], sl, blk, _tile_log_weight(p, r.bounds, r.zrange, flat, steepness),
                         filled.setdefault(key, []))
        elif exact:
            # The voxel goes to the tile whose border is farthest from it (the tile with the
            # largest sigmoid weight, i.e. a sigmoid of infinite steepness); ties keep the
            # tile added first. Values are copied, never mixed.
            acc, cov = canvases[key]
            lw = _tile_log_weight(p, r.bounds, r.zrange, flat, 1.0)
            wins = lw > best[key][sl]
            np.copyto(acc[sl], _cast(blk, acc.dtype), where=wins)
            np.copyto(best[key][sl], lw, where=wins)
            cov[sl] = True
        else:
            acc, cov = canvases[key]
            _combine(acc[sl], cov[sl], blk, blend)
        del blk

    if flat and r.key == "camera" and len(canvases) > 1 and not exact:
        # projected views of opposing cameras cannot be blended along their (projected) detection axis
        merged = _merge_views(canvases, sigmoid, shape, projection)
    elif sigmoid:
        merged = _merge_sigmoid(canvases, r.transitions, r.bounds, flat, shape, steepness, z0=z0)
    else:
        merged = _merge_groups(canvases, r.midline, r.bounds, flat, shape, z0=z0)
    del canvases
    return _cast(merged, dtype)


#: Float32 canvases a worker holds per merged piece (accumulator, weights, and the best
#: weight of ``blend="none"``), counted for the memory of a fusion worker.
_CANVASES_PER_PIECE = 3


def _worker_bytes(region, piece, dtype, flat: bool) -> int:
    """Memory of one fusion worker: its region (a whole level-0 shard, in the output
    dtype, plus its encoded copy while it is written) and the canvases of one piece."""
    spatial = (lambda s: s[1:]) if flat else (lambda s: s)
    block = math.prod(int(v) for v in spatial(region)) * np.dtype(dtype).itemsize
    canvases = math.prod(int(v) for v in spatial(piece)) * 4 * _CANVASES_PER_PIECE
    return 2 * block + canvases


def _workers_that_fit(workers: int, region, piece, dtype, flat: bool, free_mb: Optional[float] = None,
                      warn: bool = True) -> int:
    """``workers``, lowered (with a warning) to as many as fit in the memory budget.

    The number of worker processes to start, and what ``--dry_run`` reports: each worker
    holds one whole region, a shard of level 0 (about ``shard_target_mb`` with
    ``shards="auto"``), so ``workers`` x the region size must fit in the budget of every
    writer (:func:`zarrsmith.utils.block_writer.memory_budget`, or the share of ``free_mb``
    when given). While the regions are fused, :func:`~zarrsmith.utils.block_writer.run_tasks`
    keeps to the same budget as the free memory changes.
    """
    from ..utils.block_writer import memory_budget
    from ..utils.ngff import memory_fraction

    workers = max(1, int(workers))
    per_worker = _worker_bytes(region, piece, dtype, flat)
    budget = memory_budget() if free_mb is None else float(free_mb) * memory_fraction() * 1024 * 1024
    fit = max(1, int(budget // per_worker))
    if fit < workers:
        if warn:
            warnings.warn(
                f"Each fusion worker holds a {per_worker / 1024**2:.0f} MB region (a shard of level 0 and "
                f"its canvases): {fit} of the {workers} workers fit in memory. Use smaller shards "
                "(shard_target_mb or shards) to fuse with more workers.",
                UserWarning, stacklevel=3,
            )
        return fit
    return workers


#: Most fusion workers chosen automatically (``workers=0``): half of the cores, at most this many.
MAX_AUTO_WORKERS = 16


def default_fusion_levels(plan: "FusionPlan", downscale_factor=2) -> int:
    """Default number of pyramid levels of the output of ``plan`` (``levels=None``): the rule
    of ``zarrsmith convert`` (:func:`~zarrsmith.utils.chunks.default_num_levels`), used by
    :func:`fuse_tiles`, ``zarrsmith fuse`` and the napari fusion widget."""
    from ..utils.chunks import default_num_levels

    factor = downscale_factor
    if "z" not in plan.axes and not isinstance(factor, (int, np.integer)) and len(tuple(factor)) == 3:
        factor = tuple(factor)[1:]  # projections: the y and x factors
    return default_num_levels({"axes": plan.axes, "size": [plan.shape], "dtype": str(plan.dtype)}, factor)


def fusion_regions(plan: "FusionPlan", block: Sequence[int]) -> Tuple[tuple, tuple, int]:
    """``(region, piece, n_regions)`` of fusing ``plan`` into write blocks of shape ``block``
    (a level-0 shard, or chunk without shards, in ``plan.axes`` order).

    A region is what one worker fuses and writes at once: whole blocks covering at least
    one ``piece`` (the part merged at a time, see :func:`_region_shape`); ``n_regions`` is
    their number over every timepoint and channel (an upper bound: empty regions are skipped).
    """
    flat = "z" not in plan.axes
    depth = plan.grid_shape[0]
    cz, cy, cx = _region_shape(plan.tiles, plan.grid_shape, plan.ds, flat)
    piece = (depth if flat else cz, cy, cx)
    spatial_block = (depth,) + tuple(block[-2:]) if flat else tuple(block[-3:])
    region = tuple(int(b) * max(1, int(p) // int(b)) for b, p in zip(spatial_block, piece))
    n_spatial = 2 if flat else 3
    spatial_shape = plan.shape[-n_spatial:]
    n_other = math.prod(int(s) for s in plan.shape[:-n_spatial])
    n_regions = n_other * math.prod(-(-int(s) // int(r)) for s, r in zip(spatial_shape, region[-n_spatial:]))
    return region, piece, n_regions


def fusion_workers(plan: "FusionPlan", block: Sequence[int], workers: int = 0, *,
                   n_regions: Optional[int] = None, cores: Optional[int] = None,
                   free_mb: Optional[float] = None) -> int:
    """Number of regions of ``plan`` fused in parallel with write blocks ``block`` (see
    :func:`fusion_regions`): the one rule of :func:`fuse_tiles`, ``zarrsmith fuse`` and the
    napari fusion widget.

    ``workers=0`` chooses automatically: half of the ``cores`` (at most
    :data:`MAX_AUTO_WORKERS`), no more than there are regions, and as many as fit in half of
    the free memory (``free_mb``). A ``workers`` given is lowered, with a warning, to what
    fits in memory.
    """
    region, piece, estimate = fusion_regions(plan, block)
    n_regions = estimate if n_regions is None else int(n_regions)
    flat = "z" not in plan.axes
    if int(workers) > 0:
        return _workers_that_fit(int(workers), region, piece, plan.dtype, flat, free_mb)
    if cores is None:
        import os
        cores = os.cpu_count() or 1
    by_cores = min(max(1, int(cores) // 2), MAX_AUTO_WORKERS)
    wanted = max(1, min(by_cores, max(1, n_regions)))
    return _workers_that_fit(wanted, region, piece, plan.dtype, flat, free_mb, warn=False)


def _process_context():
    """How worker processes are started: ``forkserver`` where the platform has it (Linux), else the
    default (``spawn`` on macOS and Windows). Forking a process that runs threads (zarr, dask) can
    deadlock, which Python 3.12 warns about; ``forkserver`` is also Python 3.14's default on Linux.
    The workers then import their code fresh, as with ``spawn``: a script that fuses must protect
    its entry point with ``if __name__ == "__main__":``."""
    import multiprocessing

    if "forkserver" not in multiprocessing.get_all_start_methods():
        return None
    context = multiprocessing.get_context("forkserver")
    # the server imports zarrsmith's fusion (and numpy, zarr, dask) once; workers start from it warm
    context.set_forkserver_preload([__name__])
    return context


def _fuse_region_task(args: tuple, r: _Region) -> np.ndarray:
    """:func:`_fuse_region` of ``r`` with the fusion's ``args``, as a task of the write engine."""
    return _fuse_region(r, *args)


def _fuse_level0(regions, out, *, ds, projection, blend, dtype, steepness: float,
                 workers: int, executor: str, progress: bool, axes: str,
                 data_type: str = "intensity", task_bytes: float = 0) -> Dict[int, np.ndarray]:
    """Fuse and write every region of level 0 of the image at ``out``; return a sample of
    values per channel index.

    The unit of parallel work is one whole region: a worker reads the tiles that overlap it,
    merges them and writes the result (see :func:`_fuse_region`). Regions are whole write blocks
    of level 0 (shards, or chunks), so concurrent writes never touch the same file. They run as
    tasks of the write engine (:func:`zarrsmith.utils.block_writer.run_tasks`): at most
    ``workers`` at once, and no more than fit in the memory budget at ``task_bytes`` each (see
    :func:`_worker_bytes`), re-checked as the regions are fused.
    """
    from ..utils.block_writer import run_tasks

    samples: Dict[int, List[np.ndarray]] = {}
    args = (str(out), ds, projection, blend, dtype, steepness, str(axes), str(data_type))

    def collect(r, values):
        samples.setdefault(r.channel_index, []).append(values)

    process = executor == "process" and workers > 1
    try:
        run_tasks(regions, functools.partial(_fuse_region_task, args), task_bytes=task_bytes,
                  workers=workers, executor="process" if process else "thread",
                  mp_context=_process_context() if process else None, progress=progress,
                  desc="fusing regions", unit="region", total=len(regions), on_result=collect)
    finally:
        _OPEN_OUTPUTS.pop(str(out), None)  # the output may be moved or replaced next
    return {c: np.concatenate(v) for c, v in samples.items()}


def check_write_regions(write_regions) -> Optional[Tuple[int, int]]:
    """``write_regions`` as ``(k, n)`` with ``1 <= k <= n`` (share ``k`` of ``n``), or ``None``."""
    if write_regions is None:
        return None
    k, n = (int(v) for v in write_regions)
    if not 1 <= k <= n:
        raise ValueError(f"write_regions must be (k, n) with 1 <= k <= n, got {tuple(write_regions)}.")
    return k, n


def _region_share(cells: Sequence[tuple], k: int, n: int) -> List[tuple]:
    """Share ``k`` of ``n`` of the regions ``cells`` (see :func:`_layout_blocks`): a contiguous run of
    them, in the order they are listed, holding about ``1/n`` of the work. A region's work is
    estimated as its volume times the number of tiles that overlap it (each is read and merged), so
    regions on many overlapping tiles count more. Every region falls in exactly one share: the one
    whose part of the cumulated work holds the region's midpoint."""
    weights = [max(1, len(c[6])) * max(1, (c[2][1] - c[2][0]) * (c[2][3] - c[2][2]) * (c[3][1] - c[3][0]))
               for c in cells]
    total = float(sum(weights))
    low, high = (k - 1) * total / n, k * total / n
    share, cumulated = [], 0.0
    for cell, weight in zip(cells, weights):
        middle = cumulated + weight / 2
        if low <= middle < high or (k == n and middle >= low):
            share.append(cell)
        cumulated += weight
    return share


def _write_level0(plan: "FusionPlan", out, block: Sequence[int], axes: str, *, ds, projection,
                  blend, dtype, steepness: float, workers: int, executor: str, progress: bool,
                  data_type: str = "intensity",
                  time_index: Optional[Callable[[int], int]] = None, region: Optional[Sequence[int]] = None,
                  write_regions: Optional[Tuple[int, int]] = None) -> Dict[int, np.ndarray]:
    """Fuse the plan's tiles into level 0 of the OME-Zarr image at ``out``, region by region;
    return a sample of values per channel.

    ``block`` is the write block of level 0 (its shards, or chunks) in ``plan.axes`` order,
    with 1 along the axes level 0 has not. A region is a whole write block, so workers never
    write the same file; it is merged ``piece`` at a time to bound the memory, and written with
    :func:`~zarrsmith.utils.write_image_region.write_image_region` (``write_label_region`` when
    ``data_type`` is ``"label"``), level 0 only. ``axes`` are the axes of the output (singleton
    ``t``, ``c`` and ``z`` may have been left out); ``time_index`` the position of a timepoint on its ``t`` axis (default: its place among the
    fused timepoints). ``region`` is the ``(z, y, x)`` size of the regions (default: from
    :func:`fusion_regions`). ``write_regions=(k, n)`` writes only share ``k`` of ``n`` of the
    regions of every timepoint and channel (see :func:`_region_share`): separate jobs given the
    same plan and ``region`` write ``write_regions=(1, n)`` ... ``(n, n)`` without sharing a
    region, and together write them all.
    """
    n_other = len(plan.axes) - len(plan.scale)
    if any(b != 1 for b in block[:n_other]):
        raise ValueError(f"Chunks and shards must be 1 along {plan.axes[:n_other]!r} to fuse, got "
                         f"{tuple(block)} for axes {plan.axes!r} (see shard_exclude_axes).")
    flat = projection is not None
    depth = plan.grid_shape[0]
    computed, piece, _ = fusion_regions(plan, block)
    region = computed if region is None else tuple(int(r) for r in region)
    cy, cx = piece[1:]
    axis = "zyx".index(plan.midline_axis)

    def layout_blocks(layout: Dict[str, List[_Placed]]) -> List[tuple]:
        blocks = []
        for ci, n in enumerate(plan.channels):
            cells = _layout_blocks(ci, n, layout[n], tuple(plan.shape[-2:]), depth, region, blend, axis,
                                   plan.blend_by, plan.group_order)
            if write_regions is not None:
                cells = _region_share(cells, *write_regions)
            blocks += cells
        return blocks

    regions = _RegionSeries((lambda tp: layout_blocks(plan.layouts[tp])) if plan.per_timepoint
                            else layout_blocks(plan.layout), plan, piece, time_index=time_index)
    logger.info("Fusing %d regions of up to %s voxels (z, y, x), %s at a time", len(regions),
                ("-",) + region[1:] if flat else region, ("-", cy, cx) if flat else piece)
    workers = fusion_workers(plan, block, workers, n_regions=len(regions))

    auto = executor == "auto"
    if auto:
        picklable = all(getattr(t.data, "picklable", False) for t in plan.tiles)
        executor = "process" if workers > 1 and picklable else "thread"
    options = dict(ds=ds, projection=projection, blend=blend, dtype=dtype,
                   steepness=float(steepness), workers=workers, progress=progress,
                   axes=str(axes), data_type=data_type,
                   task_bytes=_worker_bytes(region, piece, dtype, flat))
    try:
        return _fuse_level0(regions, out, executor=executor, **options)
    except WorkersUnavailable as e:
        if not (auto and executor == "process"):
            raise
        # Worker processes cannot be started from this interpreter (some GUI launchers): nothing
        # was fused yet, so threads take over. A worker that dies while fusing (most often out of
        # memory) raises WorkerProcessDied instead: threads would redo every region, slower (h5py
        # serialises reads) and likely out of memory again, so the run stops with what to change.
        logger.warning("Worker processes could not be started (%s); fusing with threads.", e)
        return _fuse_level0(regions, out, executor="thread", **options)


class _RegionSeries:
    """The regions of every fused timepoint, built when they are read, since there can
    be many timepoints.

    ``blocks`` holds ``(channel index, channel, bounds, zrange, midline, transitions,
    indices)`` for one timepoint, where ``indices`` are the tiles of the channel's layout
    that overlap the region. It is a list when every timepoint has the same layout, or a
    function of the timepoint when each has its own. Regions in which a timepoint has no
    tile to read are left out: they keep the fill value (0).
    """

    def __init__(self, blocks: Union[Sequence[tuple], Callable[[int], Sequence[tuple]]], plan: "FusionPlan",
                 piece: Optional[Tuple[int, int, int]] = None,
                 time_index: Optional[Callable[[int], int]] = None):
        self.blocks = blocks
        self.plan = plan
        self.piece = piece  # (z, y, x) size each region is merged by (see _Region.piece)
        self.stacked = "t" in plan.axes
        # position of a timepoint on the output's t axis: its place among the fused timepoints by
        # default; ``time_index`` when fusing into an allocated output (see fuse_tiles(write_regions=...))
        self.time_index = time_index
        self.samples = max(1, _WINDOW_SAMPLES // len(plan.timepoints))
        self.total = sum(any(plan.frames[tp][b[1]][i] is not None for i in b[6])
                         for tp in plan.timepoints for b in self._blocks(tp))

    def _blocks(self, timepoint: int) -> Sequence[tuple]:
        return self.blocks(timepoint) if callable(self.blocks) else self.blocks

    def __len__(self) -> int:
        return self.total

    def __iter__(self) -> Iterator[_Region]:
        for ti, tp in enumerate(self.plan.timepoints):
            frame = self.plan.frames[tp]
            for ci, channel, bounds, zrange, midline, transitions, indices in self._blocks(tp):
                inside = [frame[channel][i] for i in indices if frame[channel][i] is not None]
                if inside:
                    t_index = (self.time_index(tp) if self.time_index is not None
                               else ti if self.stacked else None)
                    yield _Region(ci, bounds, inside, midline, transitions, zrange,
                                  t_index, self.samples, self.plan.blend_by, self.piece)


def _display_windows(samples: Dict[int, np.ndarray], n_channels: int, dtype) -> List[Tuple[float, float]]:
    """``(start, end)`` display window per channel from the fused-value samples
    (:data:`~zarrsmith.utils.display_window.DISPLAY_PERCENTILES`, as every zarrsmith write)."""
    return [window_from_values(samples.get(c, np.empty(0)), DISPLAY_PERCENTILES) for c in range(n_channels)]


def _write_display_windows(path, windows: Sequence[Tuple[float, float]]) -> None:
    """Store the display windows in the OMERO channel metadata (NGFF 0.4 and 0.5)."""
    write_display_windows(zarr.open_group(str(path), mode="r+"), windows)


def tile_sources(tiles: Sequence[Tile]) -> List[str]:
    """Files or folders the ``tiles`` are read from (``attrs["path"]``, else ``attrs["folder"]``)."""
    found = {str(t.attrs.get("path") or t.attrs.get("folder")) for t in tiles
             if t.attrs.get("path") or t.attrs.get("folder")}
    return sorted(found)


def _record_fusion_step(path, plan: "FusionPlan", call: Dict[str, Any], provenance: Optional[Dict[str, Any]],
                        allocate_only: bool) -> None:
    """Append the fusion (or, with ``allocate_only``, the allocation for parallel jobs) to the provenance of
    ``path``: the parameters (``provenance["parameters"]`` from a caller such as the command line, else
    those of the ``fuse_tiles`` call), what the plan resolved (timepoints of the ``t`` axis, the
    reference timepoint, channels, data type, blending) and the tiles read, by file or folder (their
    common folder when there are many). Parallel write jobs record nothing here: the pyramid sums them up."""
    from ..utils.provenance import append_step, data_reference, now, parameters_of, software
    from ..utils.remote import is_remote

    given = dict(provenance or {})
    params = dict(given.get("parameters") or parameters_of(call))
    params.update({"timepoints": [int(t) for t in plan.timepoints], "reference_timepoint": plan.reference_timepoint,
                   "tiles": len(plan.tiles), "channels": list(plan.channels), "data_type": plan.data_type,
                   "blend": plan.blend})
    sources = tile_sources(plan.tiles)
    if len(sources) <= 20:
        inputs = [data_reference(s, "tile") for s in sources]
    else:
        first = sources[0]
        folder = first.rsplit("/", 1)[0] if is_remote(first) else os.path.commonpath(sources)
        inputs = [data_reference(folder, f"{len(sources)} tiles")]
    label = plan.data_type == "label"
    append_step(path, {
        "name": "Allocate for parallel fusion" if allocate_only else ("Fuse label tiles" if label else "Fuse tiles"),
        "category": "Allocation" if allocate_only else "Fusion",
        "software": software(given.get("entry_point") or "zarrsmith.mosaic_manager.fuse_tiles"),
        "parameters": params, **({"inputs": inputs} if inputs else {}), "ended": now()})


def _write_provenance(path, plan: "FusionPlan", allocation: Dict[str, Any]) -> None:
    """Record the working state of an output made by ``fuse_tiles(allocate_only=True)`` for its parallel
    jobs: its ``allocation`` (see :func:`_allocation_record`) and the acquired timepoints its ``t`` axis
    holds. Removed by ``zarrsmith pyramid`` once every job is done (its history is in the provenance)."""
    record = {"timepoints": list(plan.timepoints), "reference_timepoint": plan.reference_timepoint}
    if allocation is not None:
        record["allocation"] = allocation
    zarr.open_group(str(path), mode="r+").attrs[PROVENANCE_KEY] = record


def default_jobs_path(out: str | Path) -> Path:
    """Folder of the job records of an allocated output (see :func:`fusion_status`):
    ``fused.ome.zarr`` -> ``fused.write_regions`` next to it, the folder of every write record
    (:mod:`zarrsmith.utils.write_records`)."""
    from zarrsmith.utils.write_records import records_folder

    return records_folder(out)


def _record_job(out: Path, timepoints: Sequence[int], write_regions: Tuple[int, int]) -> Path:
    """Record that a job wrote ``write_regions`` of ``timepoints`` into ``out``: one small JSON file
    per job (written whole, so jobs never share or half-write one)."""
    folder = default_jobs_path(out)
    folder.mkdir(exist_ok=True)
    tps = sorted(int(tp) for tp in timepoints)
    key = hashlib.sha1(json.dumps(tps).encode()).hexdigest()[:12]
    path = folder / f"t{key}_{write_regions[0]}of{write_regions[1]}.json"
    partial = path.with_name(f".{path.name}.{os.getpid()}.partial")
    partial.write_text(json.dumps({"timepoints": tps, "write_regions": list(write_regions)}))
    os.replace(partial, path)
    return path


def fusion_status(out: str | Path) -> List[str]:
    """What is still to be written into ``out``, an output of ``fuse_tiles(allocate_only=True)``: one
    line per timepoint whose level 0 is not complete, from the records the jobs leave when they
    finish (:func:`default_jobs_path`); ``[]`` when every timepoint is. A timepoint is complete
    once shares ``1/n`` ... ``n/n`` of its regions are written, for one ``n``. ``ValueError`` for an
    output that was not allocated for parallel jobs."""
    record = zarr.open_group(str(out), mode="r").attrs.asdict().get(PROVENANCE_KEY) or {}
    if not record.get("allocation"):
        raise ValueError(f"{out} was not made by allocate_only=True: it has no parallel jobs to check.")
    done: Dict[int, Dict[int, set]] = {}
    folder = default_jobs_path(out)
    for path in sorted(folder.glob("t*.json")) if folder.is_dir() else []:  # r*.json: region records
        job = json.loads(path.read_text())
        k, n = job["write_regions"]
        for tp in job["timepoints"]:
            done.setdefault(int(tp), {}).setdefault(int(n), set()).add(int(k))
    missing = []
    for tp in (int(t) for t in record.get("timepoints") or []):
        shares = done.get(tp, {})
        if any(ks == set(range(1, n + 1)) for n, ks in shares.items()):
            continue
        written = "; ".join(f"{sorted(ks)} of {n}" for n, ks in sorted(shares.items())) or "nothing"
        missing.append(f"timepoint {tp}: written {written}")
    return missing


def finish_fusion_jobs(out: str | Path) -> Dict[str, Any]:
    """Once every job has written ``out``, an output of ``fuse_tiles(allocate_only=True)``: remove its
    working state, the allocation record and the job records (needed only until now), and return a
    summary for its provenance (the allocation and the jobs). ``{}`` for an output that was not allocated."""
    root = zarr.open_group(str(out), mode="r+")
    record = dict(root.attrs.asdict().get(PROVENANCE_KEY) or {})
    if not record.get("allocation"):
        return {}
    folder = default_jobs_path(out)
    jobs = sorted(folder.glob("t*.json")) if folder.is_dir() else []
    summary = {"allocation": record["allocation"], "jobs": [json.loads(path.read_text()) for path in jobs]}
    for path in jobs:
        path.unlink()
    with contextlib.suppress(OSError):
        folder.rmdir()
    del root.attrs[PROVENANCE_KEY]
    return summary


def _allocation_record(plan: "FusionPlan", region: Sequence[int]) -> Dict[str, Any]:
    """What an output allocated for ``plan`` was made for: its grid (shape of the channels and
    spatial axes, voxel size, origin), dtype, data type, blending and read downsampling, and the
    ``region`` size every job cuts level 0 into. Jobs that fuse into it must match it; their
    timepoints may be any of the output's."""
    n_spatial = len(plan.scale)
    return {"axes": plan.axes.replace("t", ""), "shape": [int(s) for s in plan.shape[-(n_spatial + 1):]],
            "scale": [float(s) for s in plan.scale], "origin": [float(o) for o in plan.origin],
            "dtype": str(plan.dtype), "data_type": plan.data_type, "blend": plan.blend,
            "ds": [int(d) for d in plan.ds], "region": [int(r) for r in region]}


def _same_record_value(a, b) -> bool:
    numbers = (int, float, np.integer, np.floating)
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b) and all(
            isinstance(v, numbers) for v in a + b):
        return bool(np.allclose(a, b, rtol=1e-6, atol=1e-9))
    return a == b


def _write_sources(path, plan: "FusionPlan") -> None:
    """Record the files or folders of the fused tiles (:data:`SOURCES_KEY`)."""
    zarr.open_group(str(path), mode="r+").attrs[SOURCES_KEY] = tile_sources(plan.tiles)


def display_windows(path) -> List[Tuple[float, float]]:
    """Display window ``(start, end)`` of every channel of an OME-Zarr image, from its
    OMERO metadata (written by :func:`fuse_tiles` from the fused values)."""
    return read_display_windows(zarr.open_group(str(path), mode="r"))


# ---------------------------------------------------------------------------
# planning
# ---------------------------------------------------------------------------

def fused_position(plan: "FusionPlan") -> Dict[str, float]:
    """Position of voxel ``[0, 0, 0]`` of the fused image, the NGFF ``translation`` of the output.

    The fused grid starts at ``plan.origin``: the corner of the fused tiles (the field,
    or the given tiles), moved to the ``crop`` when there is one, in the frame the
    mosaic reader places its tiles in. An output voxel is the mean of ``ds`` input
    voxels, so its centre is ``(ds - 1) / 2`` input voxels further. A projection has no
    ``z`` axis, hence no ``z`` position.
    """
    vox = np.array(plan.tiles[0].voxel_size, float)
    centre = np.array(plan.origin, float) + (np.array(plan.ds) - 1) / 2 * vox
    position = dict(zip("zyx", (float(v) for v in centre)))
    if "z" not in plan.axes:
        position.pop("z")
    return position


@dataclass
class FusionPlan:
    """Level-0 geometry of a fusion, computed without reading any pixel data."""

    tiles: List[Tile]  # tiles that are read, at every timepoint (skipped tiles excluded)
    placed: Dict[str, List[_Placed]]  # per output channel, offsets relative to the output grid
    layout: Dict[str, List[_Placed]]  # like ``placed`` but including skipped tiles: the geometry of every timepoint,
    # or with reference_timepoint="all" the tiles of all fused timepoints (see ``layouts``)
    channels: List[str]
    ds: Tuple[int, int, int]
    blend: str
    dtype: np.dtype
    axes: str  # "czyx" or "cyx", with a leading "t" for several timepoints
    grid_shape: Tuple[int, int, int]  # (z, y, x) of the 3D output grid
    shape: Tuple[int, ...]  # level 0, in ``axes`` order
    scale: Tuple[float, ...]  # level-0 voxel size of the spatial axes
    origin: Tuple[float, float, float]  # sample position of output voxel [0, 0, 0]
    n_skipped: int = 0  # tiles left blank
    fields: List[str] = dataclasses.field(default_factory=list)  # fields of the tiles (skipped ones included)
    timepoints: List[int] = dataclasses.field(default_factory=list)  # fused timepoints, in output order
    reference_timepoint: Union[int, str] = 0  # timepoint whose tiles set the geometry, or ALL_TIMEPOINTS
    # per timepoint and channel, the tiles aligned with ``layout``; None where a tile is skipped or missing
    frames: Dict[int, Dict[str, List[Optional[_Placed]]]] = dataclasses.field(default_factory=dict)
    n_missing: int = 0  # tiles of ``layout`` that a timepoint does not have
    n_available: int = 1  # timepoints of the tiles the plan was made from
    # reference_timepoint="all": the layout of every timepoint, aligned with ``frames``; empty otherwise
    layouts: Dict[int, Dict[str, List[_Placed]]] = dataclasses.field(default_factory=dict)
    # tile attribute naming the groups blended by sigmoid/midline: "group" (e.g. illumination
    # side) or "camera" (opposing camera views); and their rank along ``midline_axis``
    blend_by: str = "group"
    group_order: Dict[Optional[str], float] = dataclasses.field(default_factory=dict)
    midline_axis: str = "x"  # axis along which the groups are blended
    data_type: str = "intensity"  # "intensity" or "label" (see tile_data_type)
    projection: Optional[str] = None  # "max" or "sum" for a 2D projection, None for a 3D volume

    @property
    def cameras(self) -> List[Optional[str]]:
        """Cameras of the fused tiles, in order of first appearance."""
        return list(dict.fromkeys(t.camera for t in self.tiles))

    @property
    def voxel_size(self) -> Dict[str, Optional[float]]:
        """Level-0 voxel size of every spatial axis, ``None`` where a tile's file did not record
        it (``Tile.attrs[UNRECORDED_SCALE_KEY]``; ``scale`` then holds a 1.0 placeholder)."""
        from ..utils.axes import UNRECORDED_SCALE_KEY

        unrecorded = {ax for t in self.tiles for ax in (t.attrs.get(UNRECORDED_SCALE_KEY) or ())}
        spatial = spatial_axes_in_order(self.axes)
        return {ax: (None if ax in unrecorded else float(s)) for ax, s in zip(spatial, self.scale)}

    @property
    def per_timepoint(self) -> bool:
        """Whether every timepoint is placed at its own positions."""
        return self.reference_timepoint == ALL_TIMEPOINTS

    @property
    def nbytes(self) -> int:
        """Size of level 0 in bytes."""
        return math.prod(self.shape) * self.dtype.itemsize

    def summary(self, with_error: bool = True) -> str:
        """One line such as ``2 ch x 260 x 1100 x 1500 px (czyx), 1.71 GB, voxel 12 x 11.7 x 11.7 micrometer`` (MB below 0.1 GB);
        ``5 t x 2 ch x ...`` for several timepoints, followed by the reference timepoint
        or by ``own positions per timepoint``. ``with_error=False`` leaves out the
        ``ERROR`` of tiles from separate fields (see :attr:`error`), for a caller that shows it apart."""
        dims = " x ".join(str(v) for v in self.shape[-len(self.scale):])
        vox = " x ".join(f"{v:.3g}" for v in self.scale)
        size = f"{self.nbytes / 1e9:.2f} GB" if self.nbytes >= 1e8 else f"{self.nbytes / 1e6:.1f} MB"
        blank = f", {self.n_skipped} tile(s) left blank" if self.n_skipped else ""
        missing = f", {self.n_missing} tile(s) missing at some timepoints (blank)" if self.n_missing else ""
        time = f"{len(self.timepoints)} t x " if "t" in self.axes else ""
        reference = ""
        if self.n_available > 1:
            reference = (", own positions per timepoint" if self.per_timepoint
                         else f", reference timepoint {self.reference_timepoint}")
        fields = f"; ERROR: {len(self.fields)} separate fields ({', '.join(self.fields)}), cannot be fused" \
            if with_error and len(self.fields) > 1 else ""
        cameras = ""
        if self.blend_by == "camera":
            views = sorted(self.cameras, key=lambda c: self.group_order.get(c, 0))
            how = (f"blended along {self.midline_axis}, {' -> '.join(views)}" if len(self.scale) == 3
                   else "projections merged")
            cameras = f", {len(views)} cameras ({how})"
        return (f"{time}{len(self.channels)} ch x {dims} px ({self.axes}), {size}, voxel {vox} {self.tiles[0].units}"
                f"{reference}{cameras}{blank}{missing}{fields}")

    @property
    def multiple_fields(self) -> bool:
        """Whether the fused tiles come from more than one field (such a plan is not fused)."""
        return len(self.fields) > 1

    @property
    def error(self) -> Optional[str]:
        """Why the plan cannot be fused (tiles from separate fields), or ``None``."""
        return multiple_fields_message(self.fields) if self.multiple_fields else None


def _select_timepoints(tiles: Sequence[Tile], timepoints, reference_timepoint) -> Tuple[List[int], Union[int, str], List[int]]:
    """``(fused timepoints, reference timepoint or ALL_TIMEPOINTS, available timepoints)``, validated."""
    available = sorted({t.timepoint for t in tiles})
    if timepoints is None:
        selected = available
    else:
        selected = sorted({int(tp) for tp in timepoints})
        missing = [tp for tp in selected if tp not in available]
        if missing:
            raise ValueError(f"Timepoints {missing} not found; available: {available}.")
        if not selected:
            raise ValueError("No timepoint selected.")
    if reference_timepoint == ALL_TIMEPOINTS:
        return selected, ALL_TIMEPOINTS, available
    if isinstance(reference_timepoint, str) and not reference_timepoint.strip().lstrip("-").isdigit():
        raise ValueError(f"reference_timepoint must be a timepoint or {ALL_TIMEPOINTS!r}, got {reference_timepoint!r}.")
    reference = available[0] if reference_timepoint is None else int(reference_timepoint)
    if reference not in available:
        raise ValueError(f"Reference timepoint {reference} not found; available: {available}.")
    return selected, reference, available


def _build_frames(tiles: Sequence[Tile], layout: Dict[str, List[_Placed]], timepoints: Sequence[int],
                  reference: int, skipped: set) -> Tuple[dict, int, int]:
    """Place the tiles of every timepoint with the geometry of the reference timepoint.

    Returns ``(frames, n_skipped, n_missing)``, see :attr:`FusionPlan.frames`. A tile that
    has another shape, voxel size or unit than its reference tile cannot be placed the
    same way and raises ``ValueError``.
    """
    keys = series_keys(tiles)
    at = {(k, t.timepoint): t for k, t in zip(keys, tiles)}
    key_of = {id(t): k for k, t in zip(keys, tiles)}
    known = {k for k, t in zip(keys, tiles) if t.timepoint == reference}
    wanted = set(timepoints)
    ignored = sum(t.timepoint in wanted and k not in known for k, t in zip(keys, tiles))
    if ignored:
        logger.warning("%d tile(s) have no counterpart at reference timepoint %d: they are not fused.",
                       ignored, reference)

    frames: Dict[int, Dict[str, List[Optional[_Placed]]]] = {}
    n_skipped = n_missing = 0
    for tp in timepoints:
        frames[tp] = {}
        for channel, placed in layout.items():
            row: List[Optional[_Placed]] = []
            for p in placed:
                t = at.get((key_of[id(p.tile)], tp))
                if t is None:
                    n_missing += 1
                    row.append(None)
                    continue
                if (t.shape != p.tile.shape or t.units != p.tile.units
                        or not np.allclose(t.voxel_size, p.tile.voxel_size, rtol=1e-3)):
                    raise ValueError(
                        f"Tile {t.attrs.get('stack')!r} of channel {t.channel!r} at timepoint {tp} (shape {t.shape}, "
                        f"voxel {t.voxel_size} {t.units}) does not match reference timepoint {reference} "
                        f"(shape {p.tile.shape}, voxel {p.tile.voxel_size} {p.tile.units}): leave this "
                        "timepoint out with timepoints=..."
                    )
                if id(t) in skipped:
                    n_skipped += 1
                    row.append(None)
                    continue
                row.append(_Placed(t, p.offset, p.size))
            frames[tp][channel] = row
    if n_missing:
        logger.warning("%d tile(s) are missing at some timepoints: they stay blank there.", n_missing)
    return frames, n_skipped, n_missing


def _build_own_frames(tiles: Sequence[Tile], placed: Sequence[_Placed], names: Sequence[str],
                      timepoints: Sequence[int], skipped: set) -> Tuple[dict, dict, int, int]:
    """Split ``placed`` into the tiles of every timepoint, each at its own position.

    Returns ``(layouts, frames, n_skipped, n_missing)``, see :attr:`FusionPlan.layouts`. A
    position that a timepoint does not have is missing there; one cropped away is not.
    """
    layouts = {tp: {n: [] for n in names} for tp in timepoints}
    frames = {tp: {n: [] for n in names} for tp in timepoints}
    n_skipped = 0
    for p in placed:
        tp, channel = p.tile.timepoint, p.tile.channel
        layouts[tp][channel].append(p)
        blank = id(p.tile) in skipped
        n_skipped += blank
        frames[tp][channel].append(None if blank else p)
    keys = series_keys(tiles)
    present = {(k, t.timepoint) for k, t in zip(keys, tiles)}
    n_missing = sum((k, tp) not in present for k in set(keys) for tp in timepoints)
    if n_missing:
        logger.warning("%d tile(s) are missing at some timepoints: they stay blank there.", n_missing)
    return layouts, frames, n_skipped, n_missing


def tile_data_type(tile: Tile) -> Optional[str]:
    """``"label"`` for a tile of label data (``attrs["data_type"]``, set by the readers of
    label stores), ``"intensity"`` for an image tile, ``None`` when the reader does not say."""
    return tile.attrs.get("data_type")


def _select_data_type(tiles: Sequence[Tile], data_type: Optional[str]) -> Tuple[List[Tile], str]:
    """``(tiles, data type)`` of a fusion.

    ``data_type=None`` is ``"label"`` when every tile is marked as label data, else
    ``"intensity"``. Tiles marked as the other type are left out (with a message);
    unmarked tiles are taken as the requested type.
    """
    if data_type is not None and data_type not in DATA_TYPES:
        raise ValueError(f"data_type must be one of {DATA_TYPES}, got {data_type!r}.")
    kinds = [tile_data_type(t) for t in tiles]
    if data_type is None:
        data_type = "label" if kinds and all(k == "label" for k in kinds) else "intensity"
    keep = [t for t, k in zip(tiles, kinds) if k in (None, data_type)]
    if len(keep) < len(tiles):
        other = "label" if data_type == "intensity" else "intensity"
        logger.info("Leaving out %d %s tile(s): fusing %s data (choose with data_type).",
                    len(tiles) - len(keep), other, data_type)
        if not keep:
            raise ValueError(f"No {data_type} tile to fuse: the tiles are {other} data.")
    return keep, data_type


def plan_fusion(
    tiles: Sequence[Tile],
    *,
    ds: Sequence[int] = (1, 1, 1),
    projection: Optional[str] = None,
    blend: Optional[str] = None,
    channels: Optional[Sequence[str]] = None,
    crop: Optional[dict] = None,
    skip: Optional[Sequence[Tile]] = None,
    out_dtype=None,
    midline_axis: Optional[str] = None,
    timepoints: Optional[Sequence[int]] = None,
    reference_timepoint: Union[int, str, None] = None,
    data_type: Optional[str] = None,
) -> FusionPlan:
    """Validate fusion arguments and compute the level-0 geometry (see :func:`fuse_tiles`).

    The geometry comes from the tiles as they are: ``Tile.origin``, ``voxel_size``,
    ``shape`` and ``flip``, so it follows a transforms file or a camera registration
    applied to them beforehand. ``blend=None`` is ``"none"`` for label data and
    ``"sigmoid"`` otherwise; ``data_type`` as in :func:`fuse_tiles`.
    """
    tiles = list(tiles)
    if not tiles:
        raise ValueError("No tiles to fuse.")
    tiles, data_type = _select_data_type(tiles, data_type)
    if blend is None:
        blend = "none" if data_type == "label" else "sigmoid"
    if blend not in BLENDS:
        raise ValueError(f"blend must be one of {BLENDS}, got {blend!r}.")
    if data_type == "label" and blend != "none":
        raise ValueError(f"Labels must be fused with blend='none' (blend={blend!r} would mix label IDs).")
    if projection not in PROJECTIONS:
        raise ValueError(f"projection must be one of {PROJECTIONS}, got {projection!r}.")
    ds = tuple(int(v) for v in ds)
    if len(ds) != 3 or min(ds) < 1:
        raise ValueError(f"ds must be three positive integers (z, y, x), got {ds}.")
    flat = projection is not None
    rotations = {t.attrs.get("rotation_deg") for t in tiles}
    if len(rotations) > 1:
        raise ValueError(f"Tiles were acquired at several stage rotations ({sorted(rotations, key=str)}): "
                         "fuse one rotation (one stack/field) at a time.")
    blend_by, order = _blend_groups(tiles, blend)
    if midline_axis is None:  # opposing cameras: blended along their detection axis
        midline_axis = "z" if blend_by == "camera" and not flat else "x"
    if midline_axis not in ("x", "y", "z"):
        raise ValueError("midline_axis must be 'x', 'y' or 'z'.")
    if flat and midline_axis == "z":
        raise ValueError("midline_axis='z' is not available for projections.")
    if blend == "none" and flat and blend_by == "camera":
        raise ValueError("blend='none' cannot merge the projections of several cameras: fuse one camera "
                         "at a time (cameras=...) or fuse a 3D volume.")
    if blend_by == "camera" and not flat:
        order = _camera_order(tiles, "zyx".index(midline_axis))

    names = list(dict.fromkeys(t.channel for t in tiles))
    if channels is not None:
        missing = [c for c in channels if c not in names]
        if missing:
            raise ValueError(f"Channels {missing} not found; available: {names}.")
        names = list(channels)
        if not names:
            raise ValueError("No channel selected.")
    tiles = [t for n in names for t in tiles if t.channel == n]
    selected, reference, available = _select_timepoints(tiles, timepoints, reference_timepoint)

    per_timepoint = reference == ALL_TIMEPOINTS
    # With own positions the grid fits all available timepoints, so parts fused separately line up.
    placed, grid, out_vox, origin = _place_tiles(tiles if per_timepoint else
                                                 [t for t in tiles if t.timepoint == reference], ds)
    if per_timepoint:
        placed = [p for p in placed if p.tile.timepoint in selected]
    if crop:  # shift the grid to the crop and drop the tiles outside it
        bounds = _crop_bounds(crop, grid)
        start = tuple(b[0] for b in bounds)
        grid = tuple(b[1] - b[0] for b in bounds)
        origin = tuple(o + s * v for o, s, v in zip(origin, start, out_vox))
        placed = [_Placed(p.tile, tuple(o - s for o, s in zip(p.offset, start)), p.size) for p in placed]
        placed = [p for p in placed if _overlap(p, (0, grid[1], 0, grid[2]), (0, grid[0])) is not None]
        if not placed:
            raise ValueError("No tile intersects the crop.")
    layout = {n: [p for p in placed if p.tile.channel == n] for n in names}
    fields = fields_of([p.tile for p in placed])
    # skipped tiles keep their place in the geometry (the output does not shrink) but are not read
    skipped = {id(t) for t in skip or ()}
    layouts = {}
    if per_timepoint:
        layouts, frames, n_skipped, n_missing = _build_own_frames(tiles, placed, names, selected, skipped)
    else:
        frames, n_skipped, n_missing = _build_frames(tiles, layout, selected, reference, skipped)
    read = [p.tile for tp in selected for n in names for p in frames[tp][n] if p is not None]
    if not read:
        raise ValueError("Every tile is skipped: nothing to fuse.")
    placed_by_channel = {n: [p for p in layout[n] if id(p.tile) not in skipped] for n in names}

    if blend == "midline" and all(getattr(t, blend_by) is None for t in tiles):
        logger.warning("blend='midline' but tiles have no group; falling back to 'max'.")
        blend = "max"

    if out_dtype is None:
        out_dtype = np.float32 if blend == "sum" else np.result_type(*{t.dtype for t in tiles})
    out_dtype = np.dtype(out_dtype)
    if data_type == "label" and not np.issubdtype(out_dtype, np.integer):
        raise ValueError(f"Labels need an integer dtype, got {out_dtype} (set out_dtype).")

    spatial = grid[1:] if flat else grid
    leading = (len(selected), len(names)) if len(selected) > 1 else (len(names),)
    return FusionPlan(
        tiles=read,
        placed=placed_by_channel,
        layout=layout,
        channels=names,
        ds=ds,
        blend=blend,
        dtype=out_dtype,
        axes=("t" if len(selected) > 1 else "") + ("cyx" if flat else "czyx"),
        grid_shape=grid,
        shape=leading + tuple(spatial),
        scale=tuple(out_vox[1:] if flat else out_vox),
        origin=origin,
        n_skipped=n_skipped,
        fields=fields,
        timepoints=selected,
        reference_timepoint=reference,
        frames=frames,
        n_missing=n_missing,
        n_available=len(available),
        layouts=layouts,
        blend_by=blend_by,
        group_order=order,
        midline_axis=midline_axis,
        data_type=data_type,
        projection=projection,
    )


def _blend_groups(tiles: Sequence[Tile], blend: str) -> Tuple[str, Dict]:
    """``(tile attribute naming the blended groups, empty order)``: ``"camera"`` when the
    tiles come from several cameras (opposing views), ``"group"`` otherwise."""
    cameras = {t.camera for t in tiles}
    if len(cameras) < 2:
        return "group", {}
    if None in cameras:
        raise ValueError("Some tiles have a camera and others not: they cannot be fused together.")
    if blend in ("sigmoid", "midline", "none") and any(t.group is not None for t in tiles):
        raise ValueError("Tiles come from several cameras and several groups (e.g. illumination sides): "
                         "blending both is not supported yet. Fuse one group at a time (--groups).")
    return "camera", {}


def _camera_order(tiles: Sequence[Tile], axis: int) -> Dict[Optional[str], float]:
    """Rank of every camera along ``axis``: the component of its detection direction
    (``attrs["detection_direction"]``), so each camera is given the side it images
    sharply, towards which its detection direction points. Empty (cameras ordered by
    position) when a tile has no detection direction."""
    found: Dict[Optional[str], List[float]] = {}
    for t in tiles:
        d = t.attrs.get("detection_direction")
        if d is None:
            logger.warning("Tile %s of camera %s has no detection direction: the cameras are blended "
                           "in the order of their positions.", t.attrs.get("stack"), t.camera)
            return {}
        found.setdefault(t.camera, []).append(float(d[axis]))
    order = {c: float(np.mean(v)) for c, v in found.items()}
    if len(set(np.sign(list(order.values())))) < len(order):
        logger.warning("Cameras %s do not look along opposite directions on %s: blended in the order of "
                       "their positions.", sorted(order, key=str), "zyx"[axis])
        return {}
    return order


def _spatial_factor(value, flat: bool):
    """Pyramid downscale factor for the output axes (``(z, y, x)`` given; z dropped for projections)."""
    if value is None:
        return 2
    if isinstance(value, (list, tuple)):
        value = tuple(int(v) for v in value)
        if len(value) == 1:
            return value[0]
        if flat and len(value) == 3:
            return value[1:]
    return value


def _check_write_options(options: dict) -> None:
    fields = {f.name for f in dataclasses.fields(ZarrWriteConfig)}
    unknown = set(options) - fields
    if unknown:
        raise TypeError(f"Unknown OME-Zarr option(s) {sorted(unknown)}; valid ones are {sorted(fields - _RESERVED_WRITE_OPTIONS)}.")
    reserved = set(options) & _RESERVED_WRITE_OPTIONS
    if reserved:
        raise TypeError(f"Option(s) {sorted(reserved)} are set by fuse_tiles and cannot be passed.")
    _resolve_format(ZarrWriteConfig(**options))  # before hours of fusion, not after


# ---------------------------------------------------------------------------
# transforms: where every tile goes, written before it is fused
# ---------------------------------------------------------------------------

def default_transforms_path(out: str | Path) -> Path:
    """Transforms file of a fused output: ``fused.ome.zarr`` -> ``fused.transforms.json`` next to it."""
    out = Path(out)
    name = out.name
    for suffix in (".ome.zarr", ".zarr"):
        if name.lower().endswith(suffix):
            name = name[: -len(suffix)]
            break
    return out.with_name(f"{name}.transforms.json")


def _default_tile_id(t: Tile) -> str:
    stack = t.attrs.get("stack")
    return "/".join(str(v) for v in (t.channel, "?" if stack is None else stack, t.camera) if v is not None)


def transforms_document(plan: FusionPlan, tile_id: Optional[Callable[[Tile], str]] = None,
                        source: Optional[str] = None) -> Dict:
    """The transforms of a fusion plan, as a JSON-ready dict.

    Positions are ``(z, y, x)`` in ``units``, in the frame of the tile origins (for
    Luxendo, the stage frame). ``output`` is the fused grid: ``origin`` (position of output
    voxel ``[0, 0, 0]``), ``voxel_size``, ``shape`` and the ``downsampling`` of the tiles.
    ``tiles`` lists every fused tile at every fused timepoint:

    * ``id`` (``tile_id(tile)``, default ``channel/stack[/camera]``) and ``timepoint``
      identify it (see :meth:`MosaicManager.apply_transforms
      <zarrsmith.mosaic_manager.MosaicManager.apply_transforms>`), ``channel``,
      ``camera``, ``group``, ``stack``, ``field`` and ``path`` describe it;
    * ``translation`` is the position of voxel ``[0, 0, 0]`` of the tile after its ``flip``
      (``Tile.origin``), ``stage_translation`` the one given by the reader, and
      ``method`` how ``translation`` was obtained (``"stage"``, or the method of a
      transforms file that was applied);
    * ``offset`` is the output voxel where the tile starts and ``placed_at`` the matching
      position: with a reference timepoint, the tiles of every timepoint are placed where
      their reference tile is;
    * ``affine`` (4 x 4) maps a voxel index ``(z, y, x, 1)`` of the raw tile data to its
      position as fused (``placed_at``, with the flips, and the rotation of a registration);
    * ``registration`` (tiles registered on the images, see
      :meth:`MosaicManager.register_cameras <zarrsmith.mosaic_manager.MosaicManager.register_cameras>`):
      ``matrix``, the 4 x 4 transform from a reference position to the stage-placed tile,
      and for a rotation ``grid``, the grid the raw data is resampled on (``origin``,
      ``voxel_size``, ``shape``, ``flip``: ``translation``, ``shape`` and ``flip`` above are
      then those of the resampled tile, ``source_shape`` the raw one).
    """
    tile_id = tile_id or _default_tile_id
    out_vox = np.array(plan.tiles[0].voxel_size) * np.array(plan.ds)
    origin = np.array(plan.origin)
    entries = []
    for tp in plan.timepoints:
        for channel in plan.channels:
            for p in plan.frames[tp][channel]:
                if p is None:
                    continue
                t = p.tile
                placed_at = origin + np.array(p.offset) * out_vox
                affine = np.eye(4)
                for a in range(3):
                    v = t.voxel_size[a]
                    affine[a, a] = -v if t.flip[a] else v
                    affine[a, 3] = placed_at[a] + ((t.shape[a] - 1) * v if t.flip[a] else 0.0)
                resampled = getattr(t.data, "matrix", None) is not None and "registration" in t.attrs
                if resampled:  # AffineArray: raw voxel -> resampled voxel -> placed
                    affine = affine @ np.linalg.inv(t.data.matrix)
                entry = {
                    "id": tile_id(t),
                    "timepoint": int(tp),
                    "channel": t.channel,
                    "camera": t.camera,
                    "group": t.group,
                    "stack": t.attrs.get("stack"),
                    "field": t.field,
                    "path": t.attrs.get("path"),
                    "shape": list(t.shape),
                    "voxel_size": list(t.voxel_size),
                    "flip": list(t.flip),
                    "translation": [float(v) for v in t.origin],
                    "stage_translation": [float(v) for v in t.attrs.get("stage_origin", t.origin)],
                    "method": t.attrs.get("transform_method", "stage"),
                    "offset": [int(v) for v in p.offset],
                    "placed_at": [float(v) for v in placed_at],
                    "affine": affine.tolist(),
                }
                if "registration" in t.attrs:
                    entry["registration"] = t.attrs["registration"]
                    if resampled:
                        entry["source_shape"] = [int(v) for v in t.data.source.shape]
                entries.append(entry)
    methods = sorted({e["method"] for e in entries})
    return {
        "format": TRANSFORMS_FORMAT,
        "version": TRANSFORMS_VERSION,
        "source": source,
        "axes": "zyx",
        "units": plan.tiles[0].units,
        "method": methods[0] if len(methods) == 1 else "mixed",
        "reference_timepoint": plan.reference_timepoint,
        "timepoints": [int(tp) for tp in plan.timepoints],
        "blend_by": plan.blend_by,
        "output": {
            "origin": [float(v) for v in origin],
            "voxel_size": [float(v) for v in out_vox],
            "shape": [int(v) for v in plan.grid_shape],
            "downsampling": [int(v) for v in plan.ds],
        },
        "tiles": entries,
    }


def write_transforms(path: str | Path, document: Dict) -> Path:
    """Write a :func:`transforms_document` to ``path`` (JSON); returns the path."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=1))
    return path


def load_transforms(transforms) -> Dict:
    """A transforms document from a JSON file (or the dict itself), checked."""
    doc = transforms if isinstance(transforms, dict) else json.loads(Path(transforms).read_text())
    if doc.get("format") != TRANSFORMS_FORMAT:
        raise ValueError(f"{transforms!r} is not a ZarrSmith transforms file (format {doc.get('format')!r}).")
    if int(doc.get("version", 0)) > TRANSFORMS_VERSION:
        raise ValueError(f"Transforms version {doc['version']} is newer than this ZarrSmith "
                         f"(reads up to {TRANSFORMS_VERSION}).")
    return doc


# ---------------------------------------------------------------------------
# public entry point
# ---------------------------------------------------------------------------

def _open_allocated(plan: "FusionPlan", out):
    """For ``fuse_tiles(write_regions=...)``: ``(level0, block, drop, time_index, region, manager)`` of
    ``out``, an output made for ``plan``'s tiles by ``fuse_tiles(allocate_only=True)``; see
    :func:`_write_level0` for the values. Refused when ``out`` records another grid, dtype, data
    type, blending or read downsampling (another plan), or does not hold the plan's timepoints."""
    from ..microscope_manager.zarr_manager import ZarrManager

    refuse_remote_output(out)
    out = Path(out)
    if not has_content(out):
        raise FileNotFoundError(f"{out} does not exist: make it first with allocate_only=True "
                                "(zarrsmith fuse --allocate_only, with the same tiles and options).")
    root = zarr.open_group(str(out), mode="r+")
    record = root.attrs.asdict().get(PROVENANCE_KEY) or {}
    allocated = record.get("allocation")
    if not allocated:
        raise ValueError(f"{out} was not made by allocate_only=True (zarrsmith fuse --allocate_only), so its "
                         "grid may not be the tiles': fusing into it is refused.")
    expected = _allocation_record(plan, allocated["region"])
    differ = [k for k in expected if not _same_record_value(expected[k], allocated.get(k))]
    if differ:
        found = "; ".join(f"{k} {allocated.get(k)}, now {expected[k]}" for k in differ)
        raise ValueError(f"{out} was allocated for other tiles or options ({found}). Give every job the tiles "
                         "and options of the allocation: only the timepoints and write_regions may differ.")
    recorded = [int(tp) for tp in record.get("timepoints") or []]
    outside = [tp for tp in plan.timepoints if tp not in recorded]
    if outside:
        raise ValueError(f"Timepoint(s) {outside} are not in {out}, which holds timepoint(s) {recorded}.")

    zm = ZarrManager(str(out), mode="r")
    level0 = root[zm._get_multiscales(zm.root)[0]["datasets"][0]["path"]]
    axes = "".join(zm.metadata["axes"]).lower()
    # the index of a region is (t,) c, (z,) y, x; the allocation left out singleton t, c and z
    key_axes = ("t" if "t" in axes else "") + plan.axes.replace("t", "")
    drop = [i for i, ax in enumerate(key_axes) if ax not in axes]
    time_index = {tp: recorded.index(tp) for tp in plan.timepoints}.__getitem__ if "t" in axes else None
    store_block = dict(zip(axes, level0.shards or level0.chunks))
    block = [store_block.get(ax, 1) for ax in plan.axes]
    return level0, block, drop, time_index, allocated["region"], zm

def fuse_tiles(
    tiles: Sequence[Tile],
    out: str | Path,
    *,
    ds: Sequence[int] = (1, 1, 1),
    projection: Optional[str] = None,
    blend: Optional[str] = None,
    channels: Optional[Sequence[str]] = None,
    channel_names: Optional[Sequence[str]] = None,
    channel_colors: Optional[Sequence[str]] = None,
    crop: Optional[dict] = None,
    skip: Optional[Sequence[Tile]] = None,
    levels: Optional[int] = 1,
    downscale_factor=2,
    pyramid_method: Optional[str] = None,
    workers: int = 1,
    executor: str = "auto",
    out_dtype=None,
    data_type: Optional[str] = None,
    midline_axis: Optional[str] = None,
    sigmoid_steepness: float = SIGMOID_STEEPNESS,
    timepoints: Optional[Sequence[int]] = None,
    reference_timepoint: Union[int, str, None] = None,
    overwrite: bool = False,
    name: Optional[str] = None,
    temp_dir: str | Path | None = None,
    temp_compression: bool = False,
    progress: bool = True,
    transforms_path: str | Path | bool | None = True,
    tile_id: Optional[Callable[[Tile], str]] = None,
    source: Optional[str] = None,
    allocate_only: bool = False,
    write_regions: Optional[Tuple[int, int]] = None,
    plan: Optional["FusionPlan"] = None,
    provenance: Optional[Dict[str, Any]] = None,
    **write_options,
):
    """Fuse ``tiles`` into an OME-Zarr image and return it as a ``ZarrManager``.

    Parameters
    ----------
    tiles
        Tiles to fuse (all must share voxel size and unit).
    out
        Output ``.ome.zarr`` path.
    ds
        ``(z, y, x)`` integer downsampling factors applied while reading the tiles
        (each output voxel is the mean of its block).
    projection
        ``None`` for a 3D volume, ``"max"``/``"sum"`` for a 2D projection along z.
    blend
        How tiles that overlap are merged:

        * ``"sigmoid"`` (default for intensity data) -- smooth transition: across an overlap, the
          share of each tile follows a sigmoid of the log ratio of the distances
          to the two tile borders, from 0 at a tile's border through 1/2 in the
          middle of the overlap to 1 at the other tile's border, so no seam is
          visible. The tiles of each ``group`` are fused separately, then the
          groups are merged the same way across their overlap along
          ``midline_axis`` (the switch is centred where ``"midline"`` cuts);
        * ``"max"`` -- keep the brighter value;
        * ``"sum"`` -- add the values, so overlaps show up as brighter bands;
        * ``"midline"`` -- ``max`` within each tile ``group``; where groups
          overlap, the image switches sharply from one group to the next at the
          middle of their overlap, along ``midline_axis``;
        * ``"none"`` (default for label data) -- no blending: every voxel is copied unchanged from exactly
          one tile, the one whose border is farthest from it (so two tiles of the
          same size meet in the middle of their overlap; on a tie the earlier
          tile wins). Values keep the tile dtype (no float32 round trip) and ``ds``
          keeps one voxel per block instead of the mean, so label IDs are never
          mixed or rounded. Groups and cameras switch sharply as for
          ``"midline"``. Required for ``data_type="label"``.

        Tiles of several **cameras** (``Tile.camera``, e.g. the opposing views of a
        MuVi SPIM) are blended like groups, one view per camera: the tiles of each
        camera are fused first, then the views are blended along ``midline_axis``
        (default ``z``, the detection axis), each camera on the side its
        ``attrs["detection_direction"]`` points to, where it images sharply. Tiles
        with several cameras and several groups are refused. Projections of several
        cameras are merged with the maximum (``projection="max"``) or the mean
        (``"sum"``) of the views. With ``"max"``/``"sum"`` the cameras are merged like
        any other tiles.
    channels
        Tile channels to fuse, in output order. Default: all, in tile order.
    channel_names, channel_colors
        Names and colours (hex or matplotlib names) written for the output
        channels. Default: the tile channel names and the ZarrSmith palette.
    crop
        Part of the output to write, in output voxels (after ``ds``), e.g.
        ``{"y": slice(100, 900), "z": slice(0, 50)}``. For projections, a ``z``
        crop limits the planes that are projected.
    skip
        Tiles to leave blank: they are not read, but the output keeps the size and
        position it has with them, so their area stays 0 (where no other tile
        covers it). With ``blend="midline"``/``"sigmoid"`` they still count for
        the position of the switch between groups.
    levels
        Number of pyramid levels. ``None``: as many as ``zarrsmith convert`` makes, until no
        axis of the coarsest level is above 2048 voxels (:func:`default_fusion_levels`).
    downscale_factor
        Factor between pyramid levels: one integer or ``(z, y, x)``.
    pyramid_method
        Downsampling of the pyramid levels: ``"mean"``, ``"nearest"`` or ``"mode"``.
        ``None`` (default): ``"mean"`` for intensity, ``"nearest"`` for labels
        (``"mean"`` is refused for labels).
    workers
        Number of regions fused in parallel (threads or processes, see ``executor``);
        ``0`` chooses automatically from the cores, the regions and the free memory
        (:func:`fusion_workers`, the choice of ``zarrsmith fuse`` and of the napari widget).
        Each worker holds one region, a whole shard of level 0 (about ``shard_target_mb``,
        256 MB by default), twice over while it is written: memory is about
        ``workers x 2 x shard size``. Fewer workers are used, with a warning, when they
        would not fit in half of the free memory; smaller shards allow more of them.
    executor
        ``"process"``, ``"thread"`` or ``"auto"`` (processes when ``workers > 1`` and
        every tile's data is picklable, e.g. :class:`~zarrsmith.mosaic_manager.H5Array`;
        threads otherwise). h5py serialises reads inside one process, so processes
        are what actually speeds up reading from HDF5 tiles.
    out_dtype
        Output dtype. Default: input dtype for ``sigmoid``/``max``/``midline``/``none``,
        ``float32`` for ``sum``.
    data_type
        ``"intensity"`` or ``"label"``: write the output as a label image
        (segmentation, e.g. tiles of label IDs that already agree across tiles). Labels
        need ``blend="none"`` (their default) and an integer dtype; their pyramid levels
        sample voxels instead of averaging them, and no display window is written.
        ``None`` (default): ``"label"`` when every tile is label data (tiles of label
        stores, see :func:`tile_data_type`), else ``"intensity"``. Tiles of the other
        type are left out.
    midline_axis
        ``"x"``, ``"y"`` or ``"z"``: axis along which groups (or cameras) are separated
        (``midline`` and ``sigmoid``). Default: ``"z"`` for the views of several cameras
        in 3D, ``"x"`` otherwise.
    sigmoid_steepness
        Steepness of the ``sigmoid`` transition (> 0). The share of a tile
        goes from 10% to 90% over the central ``1 - 2 / (1 + 9 ** (1 / s))``
        of the overlap: about 27% for the default 4, 14% for 8, 50% for 2.
    timepoints
        Timepoints to fuse (``Tile.timepoint`` values). Default: all. With more than
        one, the output has a leading ``t`` axis (``tczyx``, or ``tcyx`` for
        projections), in increasing order; with one, it has none.
    reference_timepoint
        Timepoint whose tiles set the geometry (output grid, tile offsets, transitions
        between tiles and groups); it need not be among ``timepoints``. Every timepoint
        is fused with this geometry, so ``crop``, tile selections and the output shape
        hold for all of them, and timepoints fused in separate runs line up. Default:
        the first timepoint of ``tiles``. Tiles are matched across timepoints with
        :func:`~zarrsmith.mosaic_manager.tile.series_keys`. A tile missing at a timepoint
        stays blank there (with a warning), a tile without a counterpart at the reference
        is not fused (with a warning), and a tile with another shape, voxel size or
        unit than its reference tile raises ``ValueError``.

        ``"all"`` places every timepoint at its own positions instead. The output grid
        covers the tiles of all timepoints of ``tiles``, also those not in ``timepoints``,
        so ``crop`` and the output shape hold for all of them and timepoints fused in
        separate runs line up. Tile offsets and transitions are computed for each
        timepoint, so tiles and the overlaps between them follow the reported positions.
        A tile missing at a timepoint stays blank there (with a warning).
    overwrite
        Replace ``out`` if it is an existing Zarr store (with a warning, once the
        fusion has succeeded). Otherwise an existing non-empty ``out`` raises
        ``FileExistsError``.
    name
        Image name stored in the metadata.
    temp_dir, temp_compression
        Deprecated and ignored (with a warning): level 0 is fused directly into the output.
    transforms_path
        Where to write the transforms of the fusion (JSON, see :func:`transforms_document`):
        the position and flips of every fused tile at every timepoint, before anything
        is fused. ``True`` (default): next to ``out``, see :func:`default_transforms_path`;
        ``False``/``None``: not written. Load it back with
        :meth:`MosaicManager.apply_transforms <zarrsmith.mosaic_manager.MosaicManager.apply_transforms>`.
    tile_id, source
        Name of every tile in the transforms (default: ``channel/stack[/camera]``) and
        the mosaic they come from; :meth:`MosaicManager.fuse` sets both.
    plan
        The :func:`plan_fusion` of ``tiles``, when the caller already made it (e.g. to show it
        first): it is fused as it is, without planning again. It holds the planning arguments
        (``ds``, ``projection``, ``blend``, ``channels``, ``crop``, ``skip``, ``out_dtype``,
        ``midline_axis``, ``timepoints``, ``reference_timepoint``, ``data_type``), so giving any
        of them too raises ``TypeError``. Make it after anything that moves the tiles (camera
        registration, a transforms file).
    progress
        Show progress bars.
    allocate_only, write_regions
        Fuse in parallel jobs, in three steps:

        1. ``allocate_only=True`` creates ``out`` as this call would, with every pyramid level,
           its metadata and the transforms, but writes no data: level 0 and the coarser levels
           stay empty (0). ``out`` records the timepoints it holds and what it was made for.
        2. Jobs given the same tiles and options, except ``timepoints`` and ``write_regions``,
           each run with ``write_regions=(k, n)``: they write into ``out`` share ``k`` of ``n``
           (``k`` from 1 to ``n``) of the level-0 regions of their timepoints (any of ``out``'s),
           and change nothing else. Level 0 is cut into regions of whole write blocks (shards,
           or chunks), the same in every job, so jobs never write the same file, and shares
           ``(1, n)`` ... ``(n, n)`` together cover every timepoint they are given;
           ``(1, 1)`` writes every region, for jobs split by timepoint only. ``out`` must have
           been allocated for the same grid, dtype, data type, blending and ``ds``.
        3. ``populate_pyramid`` (``zarrsmith pyramid``) once every job is done: it builds the
           allocated levels with the recorded method and sets the display windows. Every job
           leaves a record next to ``out`` (:func:`default_jobs_path`); :func:`fusion_status`
           lists what is still missing, and ``zarrsmith pyramid`` checks it first. Regions are
           shared by estimated work (:func:`_region_share`), so the jobs take about as long.

        The result is the image a single call makes, except for the display windows, which
        step 3 estimates from the coarsest level instead of from the fused values.
    **write_options
        Any other :meth:`~zarrsmith.microscope_manager.MicroscopeManager.to_zarr`
        option, as for ``zarrsmith convert``: ``chunks``, ``shards``, ``shard_target_mb``,
        ``shard_exclude_axes``, ``zarr_format``, ``ngff_version``, ``compressor``,
        ``compressor_level``, ``drop_singleton``, ``num_workers`` (threads building the
        pyramid). ``chunks`` and ``shards`` are given in the output axis order (``c, z, y, x``,
        or ``c, y, x`` for projections, after a leading ``t`` for several timepoints),
        and must be 1 along ``t`` and ``c``. ``chunks`` defaults to the chunks of ``convert``
        (:func:`~zarrsmith.utils.chunks.auto_chunk_shape`: about 4 MB, from the output voxel
        size). ``shard_target_mb`` defaults to
        :data:`FUSION_SHARD_TARGET_MB` (256 MB) instead of ``convert``'s 512 MB: smaller
        shards keep each worker's memory low and give more of them work.

    The output is allocated first, with every level and its metadata (see
    :func:`~zarrsmith.utils.allocate.build_allocation_metadata`); level 0 is fused
    straight into it, region by region, with
    :func:`~zarrsmith.utils.write_image_region.write_image_region` (or
    :func:`~zarrsmith.utils.write_label_region.write_label_region`) and
    ``update_pyramid=False, aligned=True``, and the coarser levels are then built from it
    on disk (see :func:`~zarrsmith.utils.populate_pyramid.populate_pyramid`), so level 0
    is written once. Each fused region is one shard of level 0 (one or more whole chunks without
    shards): a worker holds one shard, in the output dtype, plus the canvases of the
    piece it is merging, and the number of shards bounds the parallelism. An existing
    output is replaced at the end: the fusion is written next to it (``.NAME.partial.zarr``).

    The display window of every channel (OMERO ``window`` metadata) is set to the
    0.5th-99.9th percentile of the fused values of all timepoints, ignoring blank
    areas, so viewers open the result with a usable contrast; see :func:`display_windows`.

    When ``tiles`` hold several timepoints, the root attribute ``zarrsmith_fusion``
    records the acquired timepoints of the output's ``t`` axis and the reference. The root
    attribute ``zarrsmith_sources`` lists the files or folders of the fused tiles
    (:class:`~zarrsmith.mosaic_manager.ZarrMosaicManager` uses it to leave out a fusion of
    its own stores). The NGFF ``translation`` is the position of the fused field (see
    :func:`fused_position`). Tiles from a plate (e.g. Opera) also give the root attribute
    ``zarrsmith_hcs``: the plate, well and field (see :mod:`zarrsmith.utils.hcs`), used by
    ``zarrsmith plate`` to arrange fields into an OME-Zarr plate or wells.

    Use :func:`plan_fusion` with the same arguments to get the output shape and
    size without reading or writing anything.

    ``tiles`` must come from one field (``Tile.field``, set by
    :class:`~zarrsmith.mosaic_manager.MosaicManager`; skipped tiles count): tiles of
    separate fields are not fused, a
    :class:`~zarrsmith.mosaic_manager.fields.MultipleFieldsError` is raised before
    anything is read or written.
    """
    # the call as received, for the output's provenance (callers such as the command line may give their
    # own parameters and entry point in ``provenance``)
    call = {k: v for k, v in locals().items() if k not in ("tiles", "skip", "plan", "tile_id", "provenance")}
    from ..microscope_manager.zarr_manager import ZarrManager

    if executor not in ("auto", "process", "thread"):
        raise ValueError("executor must be 'auto', 'process' or 'thread'.")
    if not sigmoid_steepness > 0:
        raise ValueError(f"sigmoid_steepness must be positive, got {sigmoid_steepness!r}.")
    _check_write_options(write_options)
    planning = dict(ds=ds, projection=projection, blend=blend, channels=channels, crop=crop, skip=skip,
                    out_dtype=out_dtype, midline_axis=midline_axis, timepoints=timepoints,
                    reference_timepoint=reference_timepoint, data_type=data_type)
    if plan is None:
        plan = plan_fusion(tiles, **planning)
    else:  # made by the caller: the planning arguments are in it, and given again they could disagree
        given = [k for k, v in planning.items() if v is not None and not (k == "ds" and tuple(v) == (1, 1, 1))]
        if given:
            raise TypeError(f"plan holds the planning arguments: give either plan or {', '.join(given)}.")
        projection = plan.projection
    data_type = plan.data_type
    resolve_downsampling_method(pyramid_method, data_type, dtype=plan.dtype)  # before hours of fusion, not after
    check_single_field([p.tile for ps in plan.layout.values() for p in ps])
    blend, out_dtype, names, ds = plan.blend, plan.dtype, plan.channels, plan.ds
    flat = projection is not None
    n_ch = len(names)
    for label, values in (("channel_names", channel_names), ("channel_colors", channel_colors)):
        if values is not None and len(values) != n_ch:
            raise ValueError(f"{label} has {len(values)} entries but {n_ch} channels are fused ({names}).")
    write_regions = check_write_regions(write_regions)
    if allocate_only and write_regions is not None:
        raise ValueError("allocate_only creates the output and write_regions fuses into it: give one of them.")
    if write_regions is not None:
        _, block, _, time_index, region, zm = _open_allocated(plan, out)
        logger.info("Fusing timepoint(s) %s, regions %d of %d, into %s", plan.timepoints, *write_regions, out)
        _write_level0(plan, out, block, "".join(zm.metadata["axes"]).lower(), ds=ds, projection=projection,
                      blend=blend, dtype=out_dtype, steepness=float(sigmoid_steepness), workers=workers,
                      executor=executor, progress=progress, data_type=data_type, time_index=time_index,
                      region=region, write_regions=write_regions)
        _record_job(Path(out), plan.timepoints, write_regions)
        return zm

    chunks = write_options.get("chunks")
    if chunks is None:  # the default chunks of zarrsmith convert, from the output's voxel size
        chunks = auto_chunk_shape(plan.axes, plan.shape, out_dtype, voxel_size=plan.voxel_size)
    chunks = tuple(int(c) for c in chunks)
    if len(chunks) != len(plan.axes):
        raise ValueError(f"chunks must have {len(plan.axes)} values for axes {plan.axes!r}, got {chunks}.")
    chunks = tuple(max(1, min(c, s)) for c, s in zip(chunks, plan.shape))
    logger.info("Fusing %d tiles: %s, blend=%s, projection=%s", len(plan.tiles), plan.summary(), blend, projection)

    if temp_dir or temp_compression:
        warnings.warn("temp_dir and temp_compression are deprecated and ignored: level 0 is fused "
                      "directly into the output.", DeprecationWarning, stacklevel=2)
    write_options = {"shard_target_mb": FUSION_SHARD_TARGET_MB, **write_options}
    cfg = ZarrWriteConfig(**write_options)
    if cfg.storage_options:
        raise TypeError("storage_options is not supported by fuse_tiles.")
    ngff_version, zarr_format = _resolve_format(cfg)

    # Singleton t/c/z axes are left out of the output (drop_singleton), as zarrsmith convert does.
    drop = [i for i, ax in enumerate(plan.axes) if cfg.drop_singleton and ax in "tcz" and plan.shape[i] == 1]
    keep = [i for i in range(len(plan.axes)) if i not in drop]
    out_axes = "".join(plan.axes[i] for i in keep)
    spatial = spatial_axes_in_order(plan.axes)
    factor = _spatial_factor(downscale_factor, flat or "z" not in out_axes)
    metadata, _, _ = build_allocation_metadata(
        size=[plan.shape[i] for i in keep],
        axes=out_axes,
        scale=[s for ax, s in zip(spatial, plan.scale) if ax in out_axes],
        units=plan.tiles[0].units,
        dtype=str(out_dtype),
        data_type=data_type,
        channel_names=list(channel_names or names) if "c" in out_axes else None,
        channel_colors=channel_colors if "c" in out_axes else None,
        chunk_size=[chunks[i] for i in keep],
        num_levels=max(1, int(default_fusion_levels(plan, downscale_factor) if levels is None else levels)),
        downscale_factor=factor,
        translation={ax: v for ax, v in fused_position(plan).items() if ax in out_axes},
        zarr_format=zarr_format,
        name=name or "fused mosaic",
        method=pyramid_method,
    )
    # Without a c axis, the OMERO metadata still names the one channel.
    metadata["channel_names"] = list(channel_names or names)
    if channel_colors is not None:
        metadata["channel_colors"] = list(channel_colors)

    out = Path(out)
    refusal = output_refusal(out, overwrite=overwrite)
    if refusal is not None:
        raise FileExistsError(refusal)
    if not has_zarr_name(out):
        warnings.warn(f"The output {out} is not named .zarr or .ome.zarr.", UserWarning, stacklevel=2)
    # An existing output is only replaced at the end, once the fusion has succeeded.
    replace = has_content(out)
    target = out.with_name(f".{out.name}.partial.zarr") if replace else out
    if replace and target.exists():
        shutil.rmtree(target)
    if transforms_path:  # the transforms first: they are what the fusion applies
        path = default_transforms_path(out) if transforms_path is True else Path(transforms_path)
        write_transforms(path, transforms_document(plan, tile_id=tile_id, source=source))
        logger.info("Transforms written to %s", path)

    done = False
    try:
        # ----- 1. the empty OME-Zarr (every level, with its metadata) -----
        root = zarr.open_group(str(target), mode="w", zarr_format=zarr_format)
        create_empty_dataset(root, metadata, ngff_version=ngff_version, zarr_format=zarr_format,
                             compressor=cfg.compressor, compressor_level=cfg.compressor_level,
                             data_type=data_type,
                             shards=_drop_axes_from_config_shapes(cfg.shards, keep, len(plan.axes)),
                             shard_target_mb=cfg.shard_target_mb, shard_exclude_axes=cfg.shard_exclude_axes)
        level0 = root["0"]

        block = list(level0.shards or level0.chunks)
        for i in drop:
            block.insert(i, 1)
        allocation = None
        if allocate_only:  # level 0 is written by jobs fusing into it (write_regions), see _open_allocated
            allocation = _allocation_record(plan, fusion_regions(plan, block)[0])
        else:
            # ----- 2. level 0, region by region, straight into the output -----
            samples = _write_level0(plan, target, block, out_axes, ds=ds, projection=projection, blend=blend,
                                    dtype=out_dtype, steepness=float(sigmoid_steepness), workers=workers,
                                    executor=executor, progress=progress, data_type=data_type)
            windows = _display_windows(samples, n_ch, out_dtype)

            # ----- 3. the coarser levels, in place, from level 0 on disk -----
            if len(metadata["size"]) > 1:
                populate_pyramid(root, num_levels=len(metadata["size"]), downscale_factor=factor,
                                 method=pyramid_method, num_workers=cfg.num_workers, progress=progress)
            if data_type == "intensity":
                # Sensible display range for viewers (the writer's default is the whole dtype range).
                _write_display_windows(target, windows)
                logger.info("Display window per channel: %s", windows)
        _write_sources(target, plan)
        write_field_identity(target, field_identity(plan.tiles))  # where the field sits on its plate, if any
        if allocation is not None:  # working state, for the parallel jobs and the pyramid
            _write_provenance(target, plan, allocation)
        _record_fusion_step(target, plan, call, provenance, allocate_only)
        done = True
    finally:
        if not done:
            shutil.rmtree(target, ignore_errors=True)

    if replace:
        warnings.warn(f"Replacing the existing Zarr store {out}: its content is deleted.", UserWarning, stacklevel=2)
        shutil.rmtree(out)
        target.rename(out)
    if allocate_only:  # a new allocation: the records of jobs that wrote into an earlier one no longer apply
        shutil.rmtree(default_jobs_path(out), ignore_errors=True)
    return ZarrManager(str(out), mode="r")
