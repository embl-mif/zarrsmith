from __future__ import annotations

import contextlib
import itertools
import math
import os
import warnings
from dataclasses import dataclass
from typing import Any, Literal, Sequence

import dask
import dask.array as da
import numpy as np
import zarr
from numcodecs import Blosc, GZip
from ome_zarr.format import Format, FormatV04, FormatV05
from ome_zarr.writer import add_metadata, get_metadata, write_multiscales_metadata

from .chunks import get_chunks as _get_chunks
from .chunks import rechunk_to_shape as _rechunk_to_shape
from .chunks import shape_tuple as _shape_tuple
from .colors import (  # noqa: F401  (re-exported: historical import location)
    default_channel_color,
    ome_color_to_hex,
    parse_channel_color,
    parse_color,
)
from .units import normalize_unit
from .translation import has_translation, normalize_translations, translation_vector
from .downsampling import downsampling_record
from .axes import (
    DATA_TYPES,
    SPATIAL_AXIS_SET,
    normalize_axes,
    normalize_data_type,
    spatial_axes_in_order,
)

SPATIAL_AXES = SPATIAL_AXIS_SET

_NGFF_FORMATS: dict[str, type[Format]] = {"0.4": FormatV04, "0.5": FormatV05}

# NGFF keys of an image group that every write replaces. ``data_type`` was a
# zarrsmith-specific key of older versions, dropped so it does not go stale.
_IMAGE_METADATA_KEYS: tuple[str, ...] = ("multiscales", "omero", "image-label", "data_type")

# Group attributes that belong to NGFF (or to zarr itself) rather than to the user.
# On zarr v3 every NGFF key is inside ``ome``; on v2 they sit next to the user's keys.
_NGFF_ATTRIBUTE_KEYS: frozenset[str] = frozenset(
    {
        "ome", "multiscales", "omero", "image-label", "labels", "plate", "well",
        "bioformats2raw.layout", "data_type", "_ARRAY_DIMENSIONS",
    }
)

# Axes that `shards="auto"` never merges chunks along by default. Timepoints
# and channels are typically read/processed independently, so keeping each
# one in its own shard (or unsharded chunk) preserves that access pattern;
# the spatial axes (z/y/x) get consolidated automatically.
DEFAULT_SHARD_EXCLUDE_AXES: tuple[str, ...] = ("t", "c")
# Default target (uncompressed, MB) of a shard with `shards="auto"`, for zarrsmith convert,
# allocate and the napari convert widget (fusion: FUSION_SHARD_TARGET_MB). A write thread
# holds one shard twice (raw and encoded), so this sets the memory of every write thread.
DEFAULT_SHARD_TARGET_MB = 512.0

# Default codec: Blosc with zstd and byte shuffle, the best size/speed compromise
# measured on uint16 light-sheet, mosaic and organoid data. Higher levels mostly
# cost write speed: Blosc also grows its block size with the level, and level 3
# was usually slightly larger than level 1 with byte shuffle.
DEFAULT_COMPRESSOR = "blosc"
DEFAULT_COMPRESSOR_LEVEL = 1

# Default write parallelism: this fraction of the available cores, capped.
# Beyond ~8 threads writes stop getting faster (compression and disk I/O
# saturate) while memory use keeps growing.
DEFAULT_WORKER_FRACTION = 0.5
DEFAULT_MAX_WORKERS = 8
# Share of free RAM the in-flight shard-sized blocks may use, and the fallback
# budget (MB) when psutil is unavailable.
DEFAULT_MEMORY_FRACTION = 0.5
FALLBACK_MEMORY_BUDGET_MB = 4096.0


@dataclass(slots=True)
class ZarrWriteConfig:
    """Configuration container for NGFF/OME-Zarr writing operations.

    Parameters
    ----------
    ngff_version, zarr_format
        ``0.4``/Zarr v2 and ``0.5``/Zarr v3 are the supported pairs.
    compressor
        Codec of the written chunks. ``"blosc"`` (default) is Blosc with zstd and
        byte shuffle; ``"gzip"`` is only available with zarr v2; ``None`` stores
        the chunks uncompressed.
    compressor_level
        Compression level, 0 to 9 (default 1). Higher levels write much more
        slowly and rarely make the output noticeably smaller.
    data_type
        Optional dataset semantic type.  Use ``"intensity"`` for regular image
        intensities or ``"label"`` for integer segmentation/annotation data.
    overwrite
        If ``False`` (default), an existing non-empty output raises
        ``FileExistsError``. If ``True``, an existing Zarr store is deleted and
        replaced, with a warning; any other non-empty folder is still refused
        (see :func:`zarrsmith.utils.output_path.output_refusal`).
    chunks
        Requested on-disk chunk shape, overriding whatever chunking the input
        dask arrays already have. One of:

        - ``None`` (default): write each level with its existing dask
          chunking, unchanged.
        - A single chunk shape matching the array's ndim: used for every
          level, clipped so no chunk axis exceeds that level's extent.
        - A sequence of chunk shapes, one per pyramid level.

        Applies to both zarr v2 and v3. This only changes the write-time
        chunk shape; it does not touch ``metadata['chunksize']``, which is
        only used when a pyramid is built via
        :func:`~zarrsmith.utils.pyramid.build_pyramid`.
    shards
        Zarr v3 sharding configuration, applied per pyramid level. One of:

        - ``"auto"`` (default): pick a shard shape per level automatically so each
          shard is as large as fits within ``shard_target_mb`` (uncompressed),
          grouping whole chunks along the axes with the most chunks first.
          Levels that are already small (few chunks, or a chunk already at
          or above the target size) are left unsharded.
        - A single shape tuple matching the array's ndim: used as the
          requested shard shape for every level, snapped to the nearest
          multiple of that level's chunk shape and clipped so it never
          exceeds the level's extent.
        - A sequence of shape tuples, one per pyramid level, each resolved
          the same way.
        - ``None``: no sharding, one file per chunk.

        Only valid when writing zarr v3 (``ngff_version="0.5"``); sharding
        has no zarr v2 equivalent, so for zarr v2 a warning is issued and
        sharding is set to ``None``. ``shard_exclude_axes`` only constrains
        ``"auto"``; an explicit shard shape always applies exactly as given.
    shard_target_mb
        Target *uncompressed* shard size in megabytes used by
        ``shards="auto"``.
    shard_exclude_axes
        Axis names that ``shards="auto"`` never merges chunks along, even if
        doing so would help reach ``shard_target_mb``. Defaults to
        ``("t", "c")`` so each timepoint and channel stays independently
        addressable; the spatial axes (``z``/``y``/``x``) are consolidated
        automatically. Pass ``()`` to allow every axis to grow.
    drop_singleton
        If ``True`` (default), ``t``, ``c`` and ``z`` axes of size 1 are
        removed from the written arrays and metadata (``y`` and ``x`` are
        always kept). ``chunks``/``shards`` given for the full axis set are
        trimmed accordingly. Pass ``False`` to keep every axis.
    num_workers
        Number of threads used to compress and write blocks in parallel.
        ``None`` (default) uses half of the available cores, capped at 8.
        For sharded levels the count is further reduced so the shard-sized
        blocks held in memory at once fit in about half of the free RAM.
        Only applies when ``compute=True``; with ``compute=False`` the caller
        controls the scheduler when computing the returned tasks.
    progress
        If ``True`` (default), show a ``tqdm`` progress bar (terminal or
        notebook) while the arrays are written. Only applies when
        ``compute=True`` and a local (threaded) dask scheduler is used.
        Pass ``False`` for silent writes, e.g. in batch jobs or tests.
    display_window
        If ``True`` (default), the OMERO display window (``start``/``end``) of every
        channel of intensity data is set to the 0.5th-99.9th percentile of its
        non-zero values, sampled from the coarsest level once it is written (see
        :mod:`zarrsmith.utils.display_window`), so viewers open it with a usable
        contrast. ``False`` keeps the whole range of the data type. Only applies
        when ``compute=True``.
    """

    ngff_version: Literal["0.4", "0.5"] | None = None
    zarr_format: Literal[2, 3] | None = None
    overwrite: bool = False
    compute: bool = True
    storage_options: dict[str, Any] | None = None
    compressor: Literal["blosc", "gzip"] | None = DEFAULT_COMPRESSOR
    compressor_level: int = DEFAULT_COMPRESSOR_LEVEL
    data_type: Literal["intensity", "label"] | None = None
    chunks: Sequence[int] | Sequence[Sequence[int]] | None = None
    shards: Literal["auto"] | Sequence[int] | Sequence[Sequence[int]] | None = "auto"
    shard_target_mb: float = DEFAULT_SHARD_TARGET_MB  # in MB
    shard_exclude_axes: Sequence[str] = DEFAULT_SHARD_EXCLUDE_AXES
    drop_singleton: bool = True
    num_workers: int | None = None
    progress: bool = True
    display_window: bool = True

def _infer_ngff_version(group: zarr.Group) -> str:
    """Infer the NGFF metadata layout used by an existing group."""
    attrs = group.attrs.asdict()
    if "ome" in attrs:
        return attrs["ome"].get("version", "0.5")
    return "0.4"

def _ngff_format(ngff_version: str) -> Format:
    """ome-zarr-py ``Format`` object of an NGFF version (``"0.4"`` or ``"0.5"``)."""
    try:
        return _NGFF_FORMATS[str(ngff_version)]()
    except KeyError:
        raise ValueError(
            f"Unsupported ngff_version {ngff_version!r}; use '0.4' or '0.5'."
        ) from None


def _drop_ngff_keys(group: zarr.Group, fmt: Format, keys: Sequence[str]) -> None:
    """Remove ``keys`` from the NGFF metadata of ``group`` (``attrs["ome"]`` for v0.5)."""
    if fmt.zarr_format == 3:
        ome = group.attrs.get("ome")
        if isinstance(ome, dict) and any(k in ome for k in keys):
            group.attrs["ome"] = {k: v for k, v in ome.items() if k not in keys}
    else:
        for key in keys:
            if key in group.attrs:
                del group.attrs[key]


def _labels_contains(labels: Sequence[Any], label_name: str) -> bool:
    label_path = f"labels/{label_name}"
    for item in labels:
        if item == label_name or item == label_path:
            return True
        if isinstance(item, dict) and item.get("name") == label_name:
            return True
        if isinstance(item, dict) and item.get("path") == label_path:
            return True
    return False

def _register_label_on_labels_group(root: zarr.Group, label_name: str, ngff_version: str) -> None:
    """Register a label image on the ``labels`` container group.

    Written with ome-zarr-py's ``add_metadata``; unlike its ``write_label_metadata``
    an already registered name is not listed twice.
    """
    fmt = _ngff_format(ngff_version)
    labels_group = root.require_group("labels")
    labels = list(get_metadata(labels_group).get("labels", []))
    if not _labels_contains(labels, label_name):
        labels.append(label_name)
    entry: dict[str, Any] = {"labels": labels}
    if fmt.zarr_format == 3:
        entry["version"] = fmt.version  # every v0.5 "ome" block carries its version
    add_metadata(labels_group, entry, fmt=fmt)

    # Older zarrsmith versions also listed the labels on the image root.
    _drop_ngff_keys(root, fmt, ("labels",))


def _extra_group_attributes(group: zarr.Group) -> dict[str, Any]:
    """Group attributes that are not NGFF metadata (e.g. a pipeline's ``t_range``).

    These are the top-level attributes other than ``ome`` on zarr v3, and the
    attributes next to ``multiscales`` other than the NGFF keys on zarr v2. ZarrSmith's working state
    (``provenance.STATE_KEYS``) is left out: it belongs to this image, not to the ones made from it.
    """
    from .provenance import STATE_KEYS

    return {k: v for k, v in group.attrs.asdict().items() if k not in _NGFF_ATTRIBUTE_KEYS and k not in STATE_KEYS}


def _write_extra_attributes(group: zarr.Group, extra: dict[str, Any] | None) -> None:
    """Store ``extra`` on ``group`` next to the NGFF metadata (outside ``ome`` on v3)."""
    if not extra:
        return
    clash = sorted(set(extra) & _NGFF_ATTRIBUTE_KEYS)
    if clash:
        raise ValueError(f"Extra attributes cannot use NGFF metadata keys: {', '.join(clash)}.")
    group.attrs.update(dict(extra))


def _set_multiscales(group: zarr.Group, multiscales: list[dict[str, Any]], ngff_version: str) -> None:
    """Replace the ``multiscales`` block of ``group``, leaving every other key as it is.

    Written with ome-zarr-py's ``add_metadata``, so the NGFF version decides the
    layout (flat attributes on 0.4, inside ``ome`` on 0.5).
    """
    fmt = _ngff_format(ngff_version)
    entry: dict[str, Any] = {"multiscales": multiscales}
    if fmt.zarr_format == 3:
        entry["version"] = fmt.version
    add_metadata(group, entry, fmt=fmt)


def _get_group_ome_attrs(group: zarr.Group) -> dict[str, Any]:
    """Return the effective OME-NGFF metadata mapping for a group."""
    attrs = group.attrs.asdict()
    ome = attrs.get("ome")
    return ome if isinstance(ome, dict) else attrs

def _get_group_multiscales(group: zarr.Group):
    """Compatibility helper returning the stored multiscales block for a group."""
    return _get_group_ome_attrs(group).get("multiscales")

def _infer_data_type_from_group(group: zarr.Group) -> str:
    """Infer ``intensity`` or ``label`` from explicit and legacy metadata."""
    attrs = group.attrs.asdict()
    image_meta = _get_group_ome_attrs(group)

    explicit = image_meta.get("data_type") or attrs.get("data_type")
    if explicit is not None:
        return normalize_data_type(explicit)

    if "image-label" in image_meta or "image-label" in attrs:
        return "label"

    multiscales = image_meta.get("multiscales", [])
    if multiscales:
        ms_type = multiscales[0].get("type")
        if ms_type in DATA_TYPES or ms_type in {"image", "labels"}:
            return normalize_data_type(ms_type)

    return "intensity"

def _write_ngff_metadata(
    group: zarr.Group,
    metadata: dict[str, Any],
    axes: Sequence[str],
    level0: Any,
    *,
    ngff_version: str,
    name: str,
    label_source: dict[str, Any] | None = None,
) -> None:
    """Write the NGFF metadata of the pyramid stored in ``group`` (arrays ``0``, ``1``, ...).

    The ``multiscales`` block (and the OMERO channels of intensity data) is written by
    ome-zarr-py, which also validates the axes and coordinate transformations against
    the spec. Label data gets an ``image-label`` block: ``label_source`` is its
    ``source`` entry, e.g. ``{"source": {"image": "../../"}}`` for labels nested under
    ``<image>/labels/<name>``, and is left out for a standalone label store.

    ``level0`` is the first pyramid level (anything with ``shape``, ``ndim`` and
    ``dtype``), used for the channel count and the default display window. NGFF keys
    from an earlier write are replaced; any other key on the group is kept.

    ``metadata['translations']`` (one spatial origin per level, optional) adds a
    ``translation`` after each level's ``scale``; ``metadata['extra_attributes']``
    (a dict, optional) is stored next to the NGFF metadata.
    """
    fmt = _ngff_format(ngff_version)
    axes = normalize_axes(axes)
    data_type = normalize_data_type(metadata.get("data_type"))
    _drop_ngff_keys(group, fmt, _IMAGE_METADATA_KEYS)

    transforms = _build_coordinate_transformations(
        axes=axes,
        scales=metadata["scales"],
        time_increment=metadata.get("time_increment"),
        translations=metadata.get("translations"),
    )
    extra: dict[str, Any] = {}
    if data_type == "intensity":
        extra["metadata"] = {"omero": _build_omero_metadata(level0, axes, metadata)}
    write_multiscales_metadata(
        group,
        [{"path": str(i), "coordinateTransformations": ct} for i, ct in enumerate(transforms)],
        fmt=fmt,
        axes=_axes_entries(axes, metadata),
        name=name,
        **extra,
    )
    _record_downsampling(group, metadata, ngff_version)
    if data_type == "label":
        add_metadata(
            group,
            {"image-label": {"version": fmt.version, **(label_source or {})}},
            fmt=fmt,
        )
    _write_extra_attributes(group, metadata.get("extra_attributes"))


def _record_downsampling(group: zarr.Group, metadata: dict[str, Any], ngff_version: str) -> None:
    """Name ``metadata['downsampling_method']`` in the ``multiscales`` of a pyramid.

    ome-zarr-py does not pass ``type`` through, so it is added afterwards (see
    :func:`zarrsmith.utils.downsampling.downsampling_record`). Region writes read it
    back to refresh the coarser levels with the same method. A single level, or a
    pyramid of unknown method, records nothing. Labels never record ``"mean"``: an
    image's method carried over to its labels (e.g. metadata copied from the image
    for a label group) becomes their default, ``"nearest"``.
    """
    method = metadata.get("downsampling_method")
    scales = metadata.get("scales") or []
    if not method or len(scales) < 2:
        return
    if method == "mean" and normalize_data_type(metadata.get("data_type")) == "label":
        method = "nearest"
    factors = []
    for fine, coarse in zip(scales[0], scales[1]):
        ratio = float(coarse) / float(fine) if float(fine) else 1.0
        factors.append(int(round(ratio)) if abs(ratio - round(ratio)) < 1e-6 else ratio)
    multiscales = _get_group_multiscales(group)
    if not multiscales:
        return
    multiscales[0].update(downsampling_record(method, factors))
    _set_multiscales(group, multiscales, ngff_version)


def _resolve_format(cfg: ZarrWriteConfig) -> tuple[str, int]:
    """Resolve and validate the NGFF version / zarr format pair to use."""
    ngff_version = cfg.ngff_version or ("0.5" if cfg.zarr_format in (None, 3) else "0.4")
    zarr_format = cfg.zarr_format or (3 if ngff_version == "0.5" else 2)

    if (ngff_version, zarr_format) not in {("0.4", 2), ("0.5", 3)}:
        raise ValueError(
            f"Incompatible ngff_version/zarr_format pair: {ngff_version}/{zarr_format}. "
            "Use 0.4 with zarr v2 or 0.5 with zarr v3."
        )
    _check_compressor(cfg.compressor, cfg.compressor_level, zarr_format)

    return ngff_version, zarr_format


def _resolve_write_chunks(
    data_levels: Sequence[da.Array],
    chunks: Sequence[int] | Sequence[Sequence[int]] | None,
) -> list[da.Array]:
    """Rechunk each pyramid level to the requested write-time ``chunks``.

    ``chunks`` is either ``None`` (levels are written with whatever chunking
    they already have), a single chunk shape applied to every level, or one
    chunk shape per level. Mirrors how ``shards`` accepts a single shape or a
    per-level list.
    """
    if chunks is None:
        return list(data_levels)

    n_levels = len(data_levels)
    ndim = data_levels[0].ndim

    flat = _shape_tuple(chunks, ndim)
    if flat is not None:
        return [_rechunk_to_shape(arr, flat) for arr in data_levels]

    if len(chunks) != n_levels:
        raise ValueError(
            "chunks must be a single chunk shape or contain one entry per "
            f"pyramid level ({n_levels}), got {len(chunks)}."
        )
    return [_rechunk_to_shape(arr, c) for arr, c in zip(data_levels, chunks)]


_PROC_CGROUP = "/proc/self/cgroup"
_CGROUP_ROOT = "/sys/fs/cgroup"


def _read_int(path: str) -> int | None:
    try:
        with open(path, encoding="ascii") as handle:
            text = handle.read().strip()
    except OSError:
        return None
    return int(text) if text.isdigit() else None  # "max" (cgroup v2) means no limit


def _stat_value(path: str, key: str) -> int:
    try:
        with open(path, encoding="ascii") as handle:
            for line in handle:
                name, _, value = line.partition(" ")
                if name == key:
                    return int(value)
    except (OSError, ValueError):
        pass
    return 0


def _cgroup_available_bytes() -> int | None:
    """Memory this process may still use under its cgroup limits (a Slurm job's ``--mem``, a
    container's limit), or ``None`` without a limit. The whole machine's free memory, which
    psutil reports, can be far more than a job is allowed to use. Reclaimable file cache
    counts as free, as in psutil's figure."""
    try:
        with open(_PROC_CGROUP, encoding="ascii") as handle:
            lines = handle.read().splitlines()
    except OSError:
        return None
    candidates = []
    for line in lines:
        _, controllers, path = line.split(":", 2)
        if controllers == "":  # cgroup v2
            root, files = _CGROUP_ROOT, ("memory.max", "memory.current", "memory.stat", "inactive_file")
        elif "memory" in controllers.split(","):  # cgroup v1
            root, files = f"{_CGROUP_ROOT}/memory", ("memory.limit_in_bytes", "memory.usage_in_bytes",
                                                     "memory.stat", "total_inactive_file")
        else:
            continue
        parts = [p for p in path.split("/") if p]
        # the limit may be set on the group or on any group above it (e.g. the Slurm job above its step)
        for depth in range(len(parts), -1, -1):
            folder = "/".join([root, *parts[:depth]])
            limit = _read_int(f"{folder}/{files[0]}")
            usage = _read_int(f"{folder}/{files[1]}")
            if limit is None or usage is None or limit >= 1 << 60:
                continue
            candidates.append(max(0, limit - usage + _stat_value(f"{folder}/{files[2]}", files[3])))
    return min(candidates) if candidates else None


def _available_memory_mb() -> float:
    """Free RAM in MB, within this process's cgroup limit (e.g. a Slurm job's ``--mem``), or a
    fixed fallback budget when neither psutil nor a limit is known."""
    free = []
    try:
        import psutil

        free.append(psutil.virtual_memory().available)
    except Exception:
        pass
    limited = _cgroup_available_bytes()
    if limited is not None:
        free.append(limited)
    if not free:
        return FALLBACK_MEMORY_BUDGET_MB / DEFAULT_MEMORY_FRACTION
    return min(free) / (1024 * 1024)


def _resolve_num_workers(cfg: ZarrWriteConfig, block_bytes: int = 0) -> int:
    """Number of write threads for ``cfg``, limited by the in-flight block size.

    ``block_bytes`` is the uncompressed size of the largest block a worker
    holds at once (a whole shard for sharded levels, ``0`` otherwise). Each
    worker may also hold a compressed copy, hence the factor of 2.
    """
    if cfg.num_workers is not None:
        if int(cfg.num_workers) < 1:
            raise ValueError(f"num_workers must be >= 1, got {cfg.num_workers}.")
        workers = int(cfg.num_workers)
    else:
        cores = os.cpu_count() or 1
        workers = min(max(1, int(cores * DEFAULT_WORKER_FRACTION)), DEFAULT_MAX_WORKERS)

    if block_bytes > 0:
        budget = _available_memory_mb() * DEFAULT_MEMORY_FRACTION * 1024 * 1024
        fit = max(1, int(budget // (2 * block_bytes)))
        if fit < workers:
            if cfg.num_workers is not None or fit == 1:
                warnings.warn(
                    f"Blocks of {block_bytes / 1024**2:.0f} MB (a shard, or a chunk without "
                    f"shards) limit write parallelism to {fit} worker(s) (requested {workers}). "
                    "Use smaller shards (shard_target_mb / shards) or chunks to write in parallel.",
                    stacklevel=3,
                )
            workers = fit
    return workers


@contextlib.contextmanager
def _progress_bar(enabled: bool, desc: str | None):
    """Show a tqdm progress bar for the dask computation run inside the block."""
    if not enabled:
        yield
        return
    try:
        from tqdm.dask import TqdmCallback
    except ImportError:  # tqdm is optional at runtime: just skip the bar
        yield
        return
    with TqdmCallback(desc=desc or "Writing zarr", unit="task"):
        yield


def _run_stores(tasks, cfg: ZarrWriteConfig, block_bytes: int = 0, desc: str | None = None):
    """Run (or return) the per-level store tasks of one multiscale dataset.

    All levels are computed in a single dask pass so shared upstream work (for
    example reading the source file) happens once instead of once per level.
    The writers of zarrsmith do not use it (see :func:`_store_by_slabs`).
    With ``cfg.compute`` false the unevaluated tasks are returned unchanged.
    ``desc`` labels the progress bar (see ``ZarrWriteConfig.progress``).
    """
    if not cfg.compute:
        return list(tasks)
    with dask.config.set(num_workers=_resolve_num_workers(cfg, block_bytes)), _progress_bar(cfg.progress, desc):
        dask.compute(*tasks)
    return []


def _write_block_shape(shape: Sequence[int], chunks: Sequence[int], shards: Sequence[int] | None,
                       itemsize: int, cfg: ZarrWriteConfig, axes: Sequence[str] | None) -> tuple[int, ...]:
    """The region one write task computes and stores: a shard, or, without shards, whole
    chunks grouped up to ``cfg.shard_target_mb`` (as ``shards="auto"`` would group them),
    so a task is neither a tiny chunk nor larger than a shard would be. Either way the
    region is made of whole files, so no two tasks write the same file."""
    if shards is not None:
        return tuple(int(s) for s in shards)
    grouped = _auto_shard_for_level(shape, chunks, itemsize, int(cfg.shard_target_mb * 1024 * 1024),
                                    axes=axes, exclude_axes=cfg.shard_exclude_axes)
    return tuple(int(c) for c in (grouped or chunks))


def _block_regions(shape: Sequence[int], block: Sequence[int]):
    """The regions of a ``block`` grid over ``shape``, in C order (clipped at the edges)."""
    ranges = [range(0, int(n), int(b)) for n, b in zip(shape, block)]
    for starts in itertools.product(*ranges):
        yield tuple(slice(s, min(s + int(b), int(n))) for s, b, n in zip(starts, block, shape))


def _write_block(target: zarr.Array, region: tuple[slice, ...], data: np.ndarray) -> None:
    """Write ``data``, the values of ``region`` (whole files of ``target``), in one go: every
    write of :func:`_store_by_slabs` goes through here."""
    target[region] = data


def _region_pixels(region: Sequence[slice]) -> int:
    return math.prod(r.stop - r.start for r in region)


def _region_blocks(region: Sequence[slice], block: Sequence[int]) -> int:
    return math.prod(-(-(r.stop - r.start) // int(b)) for r, b in zip(region, block))


def _halve_region(region: tuple[slice, ...], block: Sequence[int]):
    """Split ``region`` (whole blocks, on the block grid) in two along its outermost axis
    that spans more than one block, or ``None`` if it is a single block. Cutting the outer
    axes first keeps a slab whole in the inner ones (planes of z-slabs), so few source
    chunks straddle two slabs."""
    for axis, (r, b) in enumerate(zip(region, block)):
        n = -(-(r.stop - r.start) // int(b))
        if n > 1:
            cut = r.start + -(-n // 2) * int(b)
            first, second = list(region), list(region)
            first[axis], second[axis] = slice(r.start, cut), slice(cut, r.stop)
            return tuple(first), tuple(second)
    return None


class _PeakMemory:
    """Highest resident memory of this process while the ``with`` block runs, sampled by a
    thread (``None`` without psutil)."""

    def __init__(self, interval: float = 0.05):
        self.interval = interval
        self.start = self.peak = None

    def __enter__(self):
        import threading

        try:
            import psutil

            self._process = psutil.Process()
            self.start = self.peak = self._process.memory_info().rss
        except Exception:
            return self
        self._stop = threading.Event()

        def sample():
            while not self._stop.wait(self.interval):
                try:
                    self.peak = max(self.peak, self._process.memory_info().rss)
                except Exception:
                    return

        self._thread = threading.Thread(target=sample, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        if self.start is not None:
            self._stop.set()
            self._thread.join()
            self.peak = max(self.peak, self._process.memory_info().rss)
        return False

    @property
    def used(self) -> int | None:
        return None if self.start is None else self.peak - self.start


class _SlabProgress:
    """Moves ``bar`` by ``share`` over the tasks of the dask computations run inside the
    ``with`` block (nothing without a bar)."""

    def __init__(self, bar, share: float):
        self.bar, self.share, self.done = bar, float(share), 0.0
        self._callback = None
        if bar is not None:
            from dask.callbacks import Callback

            outer = self

            class _Callback(Callback):
                def _start_state(self, dsk, state):
                    self.step = outer.share / max(1, len(dsk))

                def _posttask(self, key, result, dsk, state, worker_id):
                    outer._advance(min(self.step, outer.share - outer.done))

            self._callback = _Callback()

    def _advance(self, amount: float) -> None:
        amount = min(amount, self.bar.total - self.bar.n)
        if amount > 0:
            self.done += amount
            self.bar.update(amount)

    def __enter__(self):
        if self._callback is not None:
            self._callback.__enter__()
        return self

    def __exit__(self, *exc):
        if self._callback is not None:
            self._callback.__exit__(*exc)
        return False

    def undo(self) -> None:
        """Take back what was shown, for a slab computed again in halves."""
        if self.bar is not None and self.done:
            self.bar.update(-self.done)
            self.done = 0.0


class _BlockTarget:
    """Where dask stores a slab: each computed block goes to :func:`_write_block`, at its place
    in ``target`` (the slab is ``region`` of it)."""

    def __init__(self, target: zarr.Array, region: tuple[slice, ...]):
        self.target = target
        self.offset = tuple(r.start for r in region)
        self.shape = tuple(r.stop - r.start for r in region)
        self.dtype = target.dtype
        self.ndim = len(self.shape)

    def __setitem__(self, index, value) -> None:
        where = tuple(slice(o + i.start, o + i.stop) for o, i in zip(self.offset, index))
        _write_block(self.target, where, np.asarray(value))


def _store_by_slabs(stores, cfg: ZarrWriteConfig, desc: str | None = None,
                    pixel_bytes: float | None = None) -> None:
    """Write each ``(source, zarr array, block shape)`` of ``stores`` slab by slab, each slab
    as large as the free memory allows.

    ``source`` is a dask array of the zarr array's shape, or a function returning the data of
    a region (a dask or NumPy array of the region's shape). ``block`` is the unit of a write,
    whole files (a shard, or whole chunks, see :func:`_write_block_shape`). ``pixel_bytes`` is
    the memory a pixel holds while it is computed (per pixel of the source chunks a dask
    source reads, per output pixel for a function), when the caller knows it better than the
    default estimate (the source chunk and the pieces cut from it).

    A slab is a box of whole blocks, written in one dask pass on all threads: its source is
    rechunked to the blocks, so each task assembles one block and writes it, a whole file
    (no lock needed). Inside a slab every source chunk is read once and shared by the blocks
    it feeds; only the chunks crossing a slab border are read again. A level that fits in
    memory is one slab.

    The slab size follows the memory, not the image. One dask pass reads source chunks
    ahead of the blocks they feed and, when they do not line up with the blocks, holds them
    until every such block is written: over a whole level of a few TB that outgrows the RAM
    of a large server. So before each slab the free RAM (within the process's cgroup limit,
    e.g. a Slurm job's ``--mem``) is read again, and a slab whose estimated peak (the source
    it reads, and the blocks being assembled and encoded) exceeds ``DEFAULT_MEMORY_FRACTION``
    of it is halved, outer axes first, down to one block. The first slab gets half of that,
    and the peak it measures corrects the estimate for the next ones. A slab that still
    raises ``MemoryError`` is halved and written again.
    """
    import gc

    stores = [(src, target, tuple(min(int(b), int(n)) for b, n in zip(block, target.shape)))
              for src, target, block in stores if target.size]
    if not stores:
        return
    workers = _resolve_num_workers(cfg)
    total = sum(_region_blocks(tuple(slice(0, int(n)) for n in t.shape), b) for _, t, b in stores)

    bar = None
    if cfg.progress:
        try:
            from tqdm.auto import tqdm

            # A share, not a count: the bar moves with the tasks of a slab.
            bar = tqdm(total=total, desc=desc or "Writing zarr",
                       bar_format="{desc}: {percentage:3.0f}%|{bar}| [{elapsed}<{remaining}]")
        except ImportError:  # tqdm is optional at runtime
            bar = None
    warned = False
    completed = 0  # blocks written, to keep the bar exact despite its fractional steps
    try:
        for src, target, block in stores:
            out_size = np.dtype(target.dtype).itemsize
            block_bytes = math.prod(block) * out_size
            lazy = not callable(src)
            if pixel_bytes is not None:
                base = float(pixel_bytes)
            else:  # the source chunks read and the pieces cut from them, in flight
                base = 2.0 * max(out_size, np.dtype(src.dtype).itemsize if lazy else out_size)
            # the chunk edges of the source along each axis: a slab reads the chunks it touches whole
            edges = [np.cumsum((0, *c)) for c in src.chunks] if lazy else None
            per_pixel = base  # raised by what the slabs written so far measured
            first = True

            def read_pixels(region):
                if edges is None:
                    return _region_pixels(region)
                return math.prod(int(e[np.searchsorted(e, r.stop, "left")] - e[np.searchsorted(e, r.start, "right") - 1])
                                 for r, e in zip(region, edges))

            def cost(region, threads):
                # each thread assembles a block and holds its encoded copy
                return read_pixels(region) * per_pixel + threads * 2 * block_bytes

            pending = [tuple(slice(0, int(n)) for n in target.shape)]
            while pending:
                region = pending.pop()
                budget = _available_memory_mb() * DEFAULT_MEMORY_FRACTION * 1024 * 1024
                threads = max(1, min(workers, int(budget / 2 // (2 * block_bytes))))
                limit = budget / 2 if first else budget  # a smaller first slab measures the cost
                halves = _halve_region(region, block)
                if halves is not None and cost(region, threads) > limit:
                    pending.extend(reversed(halves))  # C order: the first half next
                    continue
                if halves is None and cost(region, threads) > budget and not warned:
                    warned = True
                    warnings.warn(
                        f"One write block ({block_bytes / 1024**2:.0f} MB, a shard or whole chunks) "
                        f"needs about {cost(region, threads) / 1024**2:.0f} MB, more than the "
                        f"{budget / 1024**2:.0f} MB this write may use. Use smaller shards "
                        "(shard_target_mb / shards) or chunks.",
                        stacklevel=3,
                    )
                n_blocks = _region_blocks(region, block)
                progress = _SlabProgress(bar, n_blocks)
                try:
                    with _PeakMemory() as peak:
                        data = src[region] if lazy else src(region)
                        if isinstance(data, da.Array):
                            with progress:
                                da.store(data.rechunk(block), _BlockTarget(target, region), lock=False,
                                         scheduler="threads", num_workers=threads)
                        else:
                            data = np.asarray(data)
                            for local in _block_regions(data.shape, block):
                                where = tuple(slice(r.start + s.start, r.start + s.stop)
                                              for r, s in zip(region, local))
                                _write_block(target, where, data[local])
                        del data
                except MemoryError:
                    data = None
                    progress.undo()
                    gc.collect()
                    if halves is None:
                        raise
                    pending.extend(reversed(halves))
                    first = False
                    continue
                if peak.used is not None and peak.used > 0:
                    per_pixel = max(base, 1.25 * peak.used / read_pixels(region))
                first = False
                completed += n_blocks
                if bar is not None:
                    bar.n = completed
                    bar.refresh()
    finally:
        if bar is not None:
            bar.close()


def _write_pyramid_v2(
    *,
    root: zarr.Group,
    data_levels: Sequence[da.Array],
    cfg: ZarrWriteConfig,
    axes: Sequence[str] | None = None,
    desc: str | None = None,
):
    """Create and populate zarr v2 arrays for each pyramid level."""
    if cfg.shards is not None:
        warnings.warn(
            f"Sharding (shards={cfg.shards!r}) is only supported for zarr_format=3 "
            "(NGFF v0.5) datasets; it will be set to None (no sharding) for "
            "zarr_format=2.",
            UserWarning,
            stacklevel=4,
        )

    data_levels = _resolve_write_chunks(data_levels, cfg.chunks)
    tasks = []
    stores = []

    for i, arr in enumerate(data_levels):
        chunks = _get_chunks(arr)
        create_kwargs = _array_create_kwargs(
            str(i), arr.shape, arr.dtype, chunks,
            zarr_format=2,
            compressor=cfg.compressor,
            compressor_level=cfg.compressor_level,
            storage_options=cfg.storage_options,
        )

        z = root.create_array(**create_kwargs)

        if cfg.compute:
            block = _write_block_shape(arr.shape, chunks, None, np.dtype(arr.dtype).itemsize, cfg, axes)
            stores.append((arr, z, block))
        else:
            tasks.append(da.store(arr, z, lock=False, compute=False))

    if not cfg.compute:
        return list(tasks)
    _store_by_slabs(stores, cfg, desc=desc)
    return []


def _write_pyramid_v3(
    *,
    root: zarr.Group,
    data_levels: Sequence[da.Array],
    cfg: ZarrWriteConfig,
    axes: Sequence[str] | None = None,
    desc: str | None = None,
):
    """Create and populate zarr v3 arrays for each pyramid level."""
    data_levels = _resolve_write_chunks(data_levels, cfg.chunks)
    tasks = []
    stores = []

    chunks_per_level = [_get_chunks(arr) for arr in data_levels]
    shard_shapes = _resolve_shards_for_levels(
        [tuple(arr.shape) for arr in data_levels],
        chunks_per_level,
        data_levels[0].dtype,
        cfg.shards,
        zarr_format=3,
        target_bytes=int(cfg.shard_target_mb * 1024 * 1024),
        axes=axes,
        exclude_axes=cfg.shard_exclude_axes,
    )

    for i, arr in enumerate(data_levels):
        create_kwargs = _array_create_kwargs(
            str(i), arr.shape, arr.dtype, chunks_per_level[i],
            zarr_format=3,
            compressor=cfg.compressor,
            compressor_level=cfg.compressor_level,
            shards=shard_shapes[i],
            dimension_names=axes,
            storage_options=cfg.storage_options,
            always_pass_compressors=True,
        )

        z = root.create_array(**create_kwargs)

        if cfg.compute:
            # Written slab by slab in whole shards (or groups of whole chunks), see _store_by_slabs: no two
            # threads write the same file, so no lock is needed.
            block = _write_block_shape(arr.shape, chunks_per_level[i], shard_shapes[i],
                                       np.dtype(arr.dtype).itemsize, cfg, axes)
            stores.append((arr, z, block))
            continue

        # compute=False: dask store tasks, run with the caller's scheduler. When a level is
        # sharded, several chunks land in the same shard file, so threads writing different
        # chunks of one shard would race (zarr read-modify-writes the shard on every partial
        # write). Instead make each dask block exactly one shard: a block then encodes and
        # writes a whole shard file, and no two blocks ever touch the same file, so no lock
        # is needed.
        to_store = arr
        if shard_shapes[i] is not None:
            to_store = arr.rechunk(tuple(shard_shapes[i]))
        tasks.append(da.store(to_store, z, lock=False, compute=False))

    if not cfg.compute:
        return list(tasks)
    _store_by_slabs(stores, cfg, desc=desc)
    return []


def _auto_shard_for_level(
    shape: Sequence[int],
    chunk: Sequence[int],
    itemsize: int,
    target_bytes: int,
    *,
    axes: Sequence[str] | None = None,
    exclude_axes: Sequence[str] = (),
) -> tuple[int, ...] | None:
    """Pick a shard shape for one pyramid level of at most ``target_bytes`` per shard.

    Whole chunks are grouped into a shard, growing the axes with the most
    available chunks first (typically the spatial ``z``/``y``/``x`` axes), one
    chunk at a time and only while the shard stays within ``target_bytes``: the
    target is a ceiling, so the memory a write thread or fusion worker holds (one
    shard) never exceeds what was asked for.
    Axes whose name is in ``exclude_axes`` (requires ``axes`` to be given)
    are never grown, so e.g. timepoints or channels can be kept one-per-shard
    even while z/y/x is merged. Levels with no growable axis holding more
    than one chunk, or whose chunk is already at or above the target size,
    are left unsharded (``None``).
    """
    ndim = len(chunk)
    chunks_per_axis = [max(1, -(-int(s) // int(c))) for s, c in zip(shape, chunk)]

    if axes is not None and exclude_axes:
        growable = [i for i in range(ndim) if axes[i] not in exclude_axes]
    else:
        growable = list(range(ndim))

    if not growable or all(chunks_per_axis[i] <= 1 for i in growable):
        return None

    chunk_bytes = itemsize
    for c in chunk:
        chunk_bytes *= int(c)
    if chunk_bytes <= 0 or chunk_bytes >= target_bytes:
        return None

    max_chunks = target_bytes // chunk_bytes  # whole chunks that fit in the target
    if max_chunks < 2:
        return None

    multiplier = [1] * ndim
    order = sorted(growable, key=lambda a: chunks_per_axis[a], reverse=True)
    total = 1
    progressed = True
    while progressed:
        progressed = False
        for axis in order:
            m = multiplier[axis]
            if m < chunks_per_axis[axis] and total // m * (m + 1) <= max_chunks:
                multiplier[axis] = m + 1
                total = total // m * (m + 1)
                progressed = True

    if all(m == 1 for m in multiplier):
        return None

    return tuple(int(c) * int(m) for c, m in zip(chunk, multiplier))


def _snap_shard_shape(
    spec: Any,
    shape: Sequence[int],
    chunk: Sequence[int],
) -> tuple[int, ...] | None:
    """Round a requested shard shape to a valid multiple of ``chunk``.

    The request is rounded to the nearest whole number of chunks per axis
    (minimum one) and clipped so the shard never spans more chunks than the
    level actually has. Returns ``None`` when the result collapses back to
    the plain chunk shape (i.e. sharding would add no value at this level).
    """
    ndim = len(chunk)
    parsed = _shape_tuple(spec, ndim)
    if parsed is None:
        raise ValueError(
            f"Invalid shard shape {spec!r}; expected a length-{ndim} sequence "
            "of positive ints."
        )

    out = []
    for value, c, s in zip(parsed, chunk, shape):
        c = int(c)
        s = int(s)
        chunks_per_axis = max(1, -(-s // c))
        mult = min(max(1, round(value / c)), chunks_per_axis)
        out.append(c * mult)

    result = tuple(out)
    if result == tuple(int(c) for c in chunk):
        return None
    return result


def _resolve_shards_for_levels(
    shapes: Sequence[Sequence[int]],
    chunks: Sequence[Sequence[int]],
    dtype: Any,
    shards: Literal["auto"] | Sequence[int] | Sequence[Sequence[int]] | None,
    *,
    zarr_format: int,
    target_bytes: int,
    axes: Sequence[str] | None = None,
    exclude_axes: Sequence[str] = (),
) -> list[tuple[int, ...] | None]:
    """Resolve a per-pyramid-level shard shape (or ``None``) for zarr v3 writes.

    ``axes``/``exclude_axes`` only affect ``shards="auto"``; an explicit
    shard shape (single tuple or per-level list) always applies exactly as
    requested.
    """
    n_levels = len(shapes)
    if shards is None:
        return [None] * n_levels

    if zarr_format != 3:
        raise ValueError(
            "Sharding is only supported for zarr_format=3 (NGFF v0.5) datasets; "
            f"got zarr_format={zarr_format}."
        )

    ndim = len(chunks[0])
    itemsize = np.dtype(dtype).itemsize

    if isinstance(shards, str):
        if shards != "auto":
            raise ValueError(
                f"Unsupported shards value {shards!r}; use 'auto', an explicit "
                "shard shape, or one shard shape per pyramid level."
            )
        return [
            _auto_shard_for_level(
                shape, chunk, itemsize, target_bytes,
                axes=axes, exclude_axes=exclude_axes,
            )
            for shape, chunk in zip(shapes, chunks)
        ]

    flat = _shape_tuple(shards, ndim)
    if flat is not None:
        return [_snap_shard_shape(flat, shape, chunk) for shape, chunk in zip(shapes, chunks)]

    if len(shards) != n_levels:
        raise ValueError(
            "shards must be 'auto', a single shard shape, or contain one "
            f"entry per pyramid level ({n_levels}), got {len(shards)}."
        )
    return [
        _snap_shard_shape(spec, shape, chunk)
        for spec, shape, chunk in zip(shards, shapes, chunks)
    ]


def _check_compressor(compressor: str | None, level: int, zarr_format: int) -> None:
    """Refuse an unusable codec before anything is deleted, created or computed."""
    if compressor is None:
        return
    if isinstance(level, bool) or not isinstance(level, (int, np.integer)) or not 0 <= level <= 9:
        raise ValueError(f"compressor_level must be an integer from 0 to 9, got {level!r}.")
    build = _build_v2_compressor if zarr_format == 2 else _build_v3_compressors
    build(compressor, level)


def _build_v2_compressor(compressor: str | None, level: int):
    """Construct a zarr v2-compatible compressor configuration."""
    if compressor is None:
        return None
    if compressor == "blosc":
        return Blosc(cname="zstd", clevel=level, shuffle=Blosc.SHUFFLE)
    if compressor == "gzip":
        return GZip(level=level)
    raise ValueError(f"Unsupported compressor for zarr v2: {compressor}")


def _build_v3_compressors(compressor: str | None, level: int):
    """Construct a zarr v3-compatible compressor chain."""
    if compressor is None:
        return None
    if compressor == "blosc":
        return [
            zarr.codecs.BloscCodec(
                cname="zstd",
                clevel=level,
                shuffle="shuffle",
            )
        ]
    raise ValueError(f"Unsupported compressor for zarr v3: {compressor}")


def _array_create_kwargs(
    name: str,
    shape: Sequence[int],
    dtype: Any,
    chunks: Sequence[int],
    *,
    zarr_format: int,
    compressor: str | None,
    compressor_level: int,
    shards: Sequence[int] | None = None,
    dimension_names: Sequence[str] | None = None,
    storage_options: dict[str, Any] | None = None,
    always_pass_compressors: bool = False,
) -> dict[str, Any]:
    """Keyword arguments for ``Group.create_array`` of one pyramid level.

    Single place that knows the differences between zarr v2 (compressor +
    ``/``-separated v2 chunk keys) and v3 (codec chain + optional sharding +
    the ``dimension_names`` NGFF v0.5 requires in every array's ``zarr.json``).
    For v3, ``compressors`` is only passed when a compressor is requested,
    unless ``always_pass_compressors`` is set (the writer passes ``None``
    explicitly, which stores uncompressed chunks).
    """
    kwargs: dict[str, Any] = {
        "name": name,
        "shape": tuple(shape),
        "dtype": dtype,
        "chunks": tuple(chunks),
    }
    if zarr_format == 2:
        kwargs["compressor"] = _build_v2_compressor(compressor, compressor_level)
        kwargs["chunk_key_encoding"] = {"name": "v2", "separator": "/"}
    else:
        compressors = _build_v3_compressors(compressor, compressor_level)
        if compressors is not None or always_pass_compressors:
            kwargs["compressors"] = compressors
        if shards is not None:
            kwargs["shards"] = tuple(shards)
        if dimension_names is not None:
            kwargs["dimension_names"] = tuple(str(name) for name in dimension_names)
    if storage_options is not None:
        kwargs.update(storage_options)
    return kwargs


def _resolve_creation_shards(
    metadata: dict[str, Any],
    sizes: Sequence[Sequence[int]],
    chunks: Sequence[Sequence[int]],
    axes: Sequence[str],
    *,
    zarr_format: int,
    shards: Any = None,
    shard_target_mb: float = DEFAULT_SHARD_TARGET_MB,
    shard_exclude_axes: Sequence[str] | None = None,
) -> list[tuple[int, ...] | None]:
    """Per-level shard shapes for creating empty arrays from metadata.

    Falls back to ``metadata['shards']`` / ``metadata['shard_exclude_axes']``
    when not given explicitly. Shards inherited from metadata whose rank does
    not match the new arrays (for example image metadata reused for a label
    group without channel axis) are ignored with a warning instead of failing.

    Zarr v2 has no sharding: an explicit shard shape raises, while ``"auto"`` and
    shards inherited from metadata (e.g. of a v3 template) are dropped with a warning.
    """
    inherited = shards is None and metadata.get("shards") is not None
    if shards is None:
        shards = metadata.get("shards")
    if zarr_format == 2 and shards is not None:
        if not inherited and not isinstance(shards, str):
            raise ValueError(
                f"shards={shards!r}: sharding needs zarr_format=3 (NGFF 0.5); zarr v2 has no shards."
            )
        if not inherited or any(s is not None for s in _as_level_list(shards)):
            warnings.warn(
                f"Sharding ({'inherited ' if inherited else ''}shards={shards!r}) is not supported "
                "by zarr_format=2: the arrays are written without shards.",
                UserWarning,
                stacklevel=3,
            )
        return [None] * len(sizes)
    if inherited and not isinstance(shards, str):
        ndim = len(chunks[0])
        per_level = shards if isinstance(shards[0], (list, tuple)) else [shards]
        if any(s is not None and len(s) != ndim for s in per_level):
            warnings.warn(
                f"Ignoring metadata['shards'] {shards!r}: it does not match the "
                f"{ndim} axes of the new arrays.",
                UserWarning,
                stacklevel=3,
            )
            shards = None
    if shard_exclude_axes is None:
        shard_exclude_axes = metadata.get("shard_exclude_axes", DEFAULT_SHARD_EXCLUDE_AXES)
    return _resolve_shards_for_levels(
        sizes,
        chunks,
        metadata.get("dtype", "uint16"),
        shards,
        zarr_format=zarr_format,
        target_bytes=int(shard_target_mb * 1024 * 1024),
        axes=axes,
        exclude_axes=shard_exclude_axes,
    )


def _as_level_list(shards: Any) -> list[Any]:
    """A shards spec as one entry per level (a single shape counts as one level)."""
    if shards is None or isinstance(shards, str):
        return [shards]
    shards = list(shards)
    if shards and all(isinstance(s, (int, np.integer)) for s in shards):
        return [tuple(shards)]
    return shards


def _create_level_arrays(
    parent: zarr.Group,
    sizes: Sequence[Sequence[int]],
    chunks: Sequence[Sequence[int]],
    dtype: Any,
    shard_shapes: Sequence[Sequence[int] | None],
    *,
    axes: Sequence[str],
    zarr_format: int,
    compressor: str | None,
    compressor_level: int,
) -> None:
    """Create the empty array of every pyramid level (``0``, ``1``, ...) in ``parent``."""
    for i, (shape, chunk) in enumerate(zip(sizes, chunks)):
        parent.create_array(
            **_array_create_kwargs(
                str(i), shape, dtype, chunk,
                zarr_format=zarr_format,
                compressor=compressor,
                compressor_level=compressor_level,
                shards=shard_shapes[i],
                dimension_names=axes,
            )
        )


def _validate_metadata(
    data_levels: Sequence[da.Array],
    metadata: dict[str, Any],
    axes: tuple[str, ...],
) -> None:
    """Validate the minimal metadata contract required for NGFF writing."""
    if not data_levels:
        raise ValueError("data_levels cannot be empty.")

    ndim = data_levels[0].ndim
    axes = normalize_axes(axes, ndim=ndim)

    for arr in data_levels[1:]:
        if arr.ndim != ndim:
            raise ValueError("All pyramid levels must have the same ndim.")

    data_type = normalize_data_type(metadata.get("data_type"))
    if data_type == "label" and not np.issubdtype(np.dtype(data_levels[0].dtype), np.integer):
        raise ValueError("Label datasets must use an integer dtype.")

    sizes = metadata.get("size")
    if sizes is not None and len(sizes) != len(data_levels):
        raise ValueError("metadata['size'] must contain one entry per pyramid level.")

    chunks = metadata.get("chunksize")
    if chunks is not None and len(chunks) != len(data_levels):
        raise ValueError("metadata['chunksize'] must contain one entry per pyramid level.")

    scales = metadata.get("scales")
    if scales is None or len(scales) != len(data_levels):
        raise ValueError("metadata['scales'] must contain one entry per pyramid level.")

    spatial_axes = spatial_axes_in_order(axes)
    for scale in scales:
        if len(scale) != len(spatial_axes):
            raise ValueError(
                "Each scale entry must match the number of spatial axes "
                f"({len(spatial_axes)}), got {len(scale)}."
            )

    # Raises on a translation that does not fit the axes or the number of levels.
    normalize_translations(metadata.get("translations"), axes, len(data_levels))

    extra = metadata.get("extra_attributes")
    if extra is not None and not isinstance(extra, dict):
        raise TypeError("metadata['extra_attributes'] must be a dict.")

    spatial_units = list(metadata.get("units", ()))
    if spatial_units and len(spatial_units) != len(spatial_axes):
        raise ValueError(
            "metadata['units'] must match the number of spatial axes "
            f"({len(spatial_axes)})."
        )

    if "t" in axes and metadata.get("time_increment") is None:
        raise ValueError("A 't' axis requires metadata['time_increment'].")


def _axes_units(axes: Sequence[str], metadata: dict[str, Any]) -> dict[str, str]:
    """Unit of every axis that has one (``{"t": "second", "z": "micrometer", ...}``).

    ome-zarr-py turns these into the NGFF ``axes`` entries (and fills in each
    axis type); axes without a unit, such as ``c``, are left out.
    """
    axes = normalize_axes(axes)
    units = dict(
        zip(spatial_axes_in_order(axes), (normalize_unit(u) for u in metadata.get("units") or ()))
    )
    if "t" in axes:
        units["t"] = normalize_unit(metadata.get("time_increment_unit"))
    return {axis: unit for axis, unit in units.items() if unit}


#: NGFF ``type`` of every axis zarrsmith writes.
_AXIS_TYPES = {"t": "time", "c": "channel", "z": "space", "y": "space", "x": "space"}


def _axes_entries(axes: Sequence[str], metadata: dict[str, Any]) -> list[dict[str, str]]:
    """The NGFF ``axes`` entries: ``name``, ``type`` and, where known, ``unit``.

    Built here rather than through ome-zarr-py's ``axes_units`` (0.17+), which older
    ome-zarr-py versions silently drop.
    """
    units = _axes_units(axes, metadata)
    entries = []
    for axis in normalize_axes(axes):
        entry = {"name": axis, "type": _AXIS_TYPES[axis]}
        if axis in units:
            entry["unit"] = units[axis]
        entries.append(entry)
    return entries


def _build_coordinate_transformations(
    *,
    axes: tuple[str, ...] | str,
    scales: Sequence[Sequence[float]],
    time_increment: float | None,
    translations: Sequence[dict[str, float]] | None = None,
) -> list[list[dict[str, Any]]]:
    """Generate the NGFF coordinate transformations of every pyramid level.

    Each level gets a ``scale``, followed by a ``translation`` when ``translations``
    (one dict per level, see :mod:`zarrsmith.utils.translation`) puts any level away
    from the origin. A dataset without a position keeps the scale-only metadata.
    """
    axes = normalize_axes(axes)
    translations = normalize_translations(translations, axes, len(scales))
    with_translation = has_translation(translations)
    out = []
    for level, spatial_scale in enumerate(scales):
        spatial_iter = iter(spatial_scale)
        full_scale = []
        for ax in axes:
            if ax == "t":
                full_scale.append(float(time_increment if time_increment is not None else 1.0))
            elif ax in SPATIAL_AXIS_SET:
                full_scale.append(float(next(spatial_iter)))
            else:
                full_scale.append(1.0)
        transforms = [{"type": "scale", "scale": full_scale}]
        if with_translation:
            transforms.append({"type": "translation", "translation": translation_vector(translations[level], axes)})
        out.append(transforms)
    return out


def _build_omero_metadata(
    arr: da.Array,
    axes: tuple[str, ...] | str,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    """Create OMERO channel display metadata for an intensity array."""
    axes = normalize_axes(axes, ndim=arr.ndim)
    c_size = arr.shape[axes.index("c")] if "c" in axes else 1
    ch_names = list(metadata.get("channel_names") or [])
    ch_colors = list(metadata.get("channel_colors") or [])

    lo, hi = _default_window(arr.dtype)
    channels = []
    for i in range(c_size):
        label = ch_names[i] if i < len(ch_names) else f"channel_{i}"
        color = ch_colors[i] if i < len(ch_colors) else default_channel_color(i)
        channels.append(
            {
                "label": label,
                "color": parse_color(color),
                "window": {"start": lo, "end": hi, "min": lo, "max": hi},
                "active": True,
                "inverted": False,
                "coefficient": 1.0,
                "family": "linear",
            }
        )

    return {"channels": channels, "rdefs": {"model": "color"}}


def _default_window(dtype: np.dtype | str) -> tuple[float, float]:
    """Return a default display range for the provided dtype."""
    dt = np.dtype(dtype)
    if np.issubdtype(dt, np.bool_):
        return 0.0, 1.0
    if np.issubdtype(dt, np.integer):
        info = np.iinfo(dt)
        return float(info.min), float(info.max)
    return 0.0, 1.0
