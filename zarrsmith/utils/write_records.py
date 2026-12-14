"""Records of the regions parallel jobs write into one OME-Zarr image, so its pyramid is built only
once level 0 is complete.

An image allocated for parallel writers is *tracked* (:func:`track_writes`, ``zarrsmith allocate
--track_writes``): it records which timepoints are expected and the shape of the write blocks of
level 0 (a write block is the part of an array stored as one file: a shard, or a chunk when the array
has no shards). Every writer then records each region of level 0 it wrote
(:func:`record_region`; ZarrSmith's own region writers do it themselves), one small JSON file per
region in a folder next to the image (``img.ome.zarr`` -> ``img.write_regions/``, the folder the
records of ``zarrsmith fuse-labels --write_regions`` also use). :func:`write_status` lists what is
still missing; ``zarrsmith pyramid`` builds a tracked image anyway, but warns about what is missing
and keeps the records until level 0 is complete.

A region counts for the write blocks it covers whole (a write block cut at the image's edge counts
whole when the region reaches the edge), so jobs must write whole write blocks, as they must anyway so
that they never share a file. Writing a region again replaces its record: a retried job leaves the same record.
"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import zarr

from .region import selection_bounds

#: Group attribute of a tracked image: the expected timepoints and the write blocks of level 0.
TRACK_KEY = "zarrsmith_write_records"

Region = Mapping[str, Union[int, slice, Tuple[int, int], Sequence[int]]]


def records_folder(image: Union[str, Path], group: Optional[str] = None) -> Path:
    """Folder of the write records of ``image`` (``img.ome.zarr`` -> ``img.write_regions`` next to it),
    or of its image ``group`` (a sub-folder named after the group)."""
    image = Path(image)
    name = image.name
    for suffix in (".ome.zarr", ".zarr"):
        if name.lower().endswith(suffix):
            name = name[: -len(suffix)]
            break
    folder = image.with_name(f"{name}.write_regions")
    return folder / group.strip("/").replace("/", "__") if group else folder


def _level0(root: zarr.Group, group: Optional[str]) -> Tuple[zarr.Group, zarr.Array, List[str]]:
    """``(image group, its level-0 array, the array's axis names)``."""
    from .downsampling import axis_names_from_multiscales
    from .ngff import _get_group_multiscales

    image = root[group.strip("/")] if group else root
    multiscales = (_get_group_multiscales(image) or [None])[0]
    if not multiscales or not multiscales.get("datasets"):
        raise ValueError(f"{group or 'the root'} is not an OME-Zarr image (no multiscales).")
    array = image[multiscales["datasets"][0]["path"]]
    axes = list(axis_names_from_multiscales(multiscales) or [])
    if len(axes) != array.ndim:
        raise ValueError(f"The axes of {group or 'the root image'} ({axes}) do not match its level 0 ({array.ndim}D).")
    return image, array, axes


def _write_block(array: zarr.Array) -> List[int]:
    """The shape of a write block of ``array``: its shard, or its chunk without shards."""
    shards = getattr(array, "shards", None)
    return [int(b) for b in (shards or array.chunks)]


def track_writes(image: Union[str, Path], timepoints: Optional[Sequence[int]] = None,
                 group: Optional[str] = None) -> Dict[str, Any]:
    """Mark ``image`` (or its image ``group``) as written by parallel jobs that record their regions
    (:func:`record_region`): its pyramid is then built only once every write block of level 0 is
    recorded for every expected timepoint, ``timepoints`` (indices along ``t``; default every one).
    Earlier records are removed. Returns the tracking record."""
    root = zarr.open_group(str(image), mode="r+")
    target, array, axes = _level0(root, group)
    n_t = int(array.shape[axes.index("t")]) if "t" in axes else 1
    expected = list(range(n_t)) if timepoints is None else sorted({int(t) for t in timepoints})
    if not expected or any(not 0 <= t < n_t for t in expected):
        raise ValueError(f"Expected timepoints must be within [0, {n_t}), got {list(timepoints or [])}.")
    record = {"axes": axes, "shape": [int(s) for s in array.shape], "block": _write_block(array),
              "timepoints": expected}
    target.attrs[TRACK_KEY] = record
    folder = records_folder(image, group)
    if folder.is_dir():
        for path in folder.glob("r*.json"):
            path.unlink()
    return record


def tracking(image: Union[str, Path, zarr.Group], group: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """The tracking record of ``image`` (:func:`track_writes`), or ``None`` when it is not tracked."""
    root = image if isinstance(image, zarr.Group) else zarr.open_group(str(image), mode="r")
    target = root[group.strip("/")] if group else root
    return target.attrs.asdict().get(TRACK_KEY)


def _bounds(region: Region, axes: Sequence[str], shape: Sequence[int]) -> Dict[str, List[int]]:
    """``{axis: [start, stop)}`` of every axis of level 0; an axis not in ``region`` is whole."""
    unknown = set(region) - set(axes)
    if unknown:
        raise ValueError(f"Unknown axes {sorted(unknown)} in the region; the image has {list(axes)}.")
    out = {}
    for ax, n in zip(axes, shape):
        sel = region.get(ax, slice(None))
        if isinstance(sel, (int, np.integer, slice)):
            start, stop, step = selection_bounds(sel, n)
            if step != 1:
                raise ValueError(f"A region is contiguous: step {step} along {ax}.")
        else:
            start, stop = (int(v) for v in sel)
        if not 0 <= start < stop <= n:
            raise ValueError(f"Region [{start}, {stop}) along {ax} is outside [0, {n}).")
        out[ax] = [start, stop]
    return out


def record_region(image: Union[str, Path], region: Region, group: Optional[str] = None,
                  _root: Optional[zarr.Group] = None) -> Optional[Path]:
    """Record that ``region`` of level 0 of ``image`` (or of its image ``group``) is written:
    ``{axis: slice | index | (start, stop)}``, an axis left out meaning all of it, e.g.
    ``{"t": (10, 20), "y": (0, 2048), "x": (2048, 4096)}``. Call it once the data is on disk. Does
    nothing (``None``) when the image is not tracked; else returns the record file. Each region has
    its own file, written whole: writing the same region again (a retried job) replaces its record."""
    root = _root if _root is not None else zarr.open_group(str(image), mode="r")
    track = tracking(root, group)
    if not track:
        return None
    bounds = _bounds(region, track["axes"], track["shape"])
    folder = records_folder(image, group)
    folder.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha1(json.dumps(bounds, sort_keys=True).encode()).hexdigest()[:16]
    path = folder / f"r{key}.json"
    partial = path.with_name(f".{path.name}.{os.getpid()}.partial")
    partial.write_text(json.dumps({"region": bounds}))
    os.replace(partial, path)
    return path


def _covered_blocks(start: int, stop: int, block: int, size: int) -> range:
    """Indices of the write blocks along one axis that ``[start, stop)`` covers whole (the last one, cut by
    the edge, is whole when the region reaches the edge)."""
    first = -(-start // block)
    last = (size - 1) // block + 1 if stop >= size else stop // block
    return range(first, max(first, last))


def write_status(image: Union[str, Path], group: Optional[str] = None, max_listed: int = 5) -> List[str]:
    """What is still to be written into the tracked ``image`` (:func:`track_writes`): one line per
    expected timepoint whose level 0 has write blocks no record covers, ``[]`` when every one is
    complete. ``ValueError`` for an image that is not tracked."""
    track = tracking(image, group)
    if not track:
        raise ValueError(f"{image} is not tracked for parallel writes (zarrsmith allocate --track_writes).")
    axes, shape, block = track["axes"], track["shape"], track["block"]
    space = [i for i, ax in enumerate(axes) if ax != "t"]
    grid = tuple(-(-shape[i] // block[i]) for i in space)
    covered: Dict[int, np.ndarray] = {}
    folder = records_folder(image, group)
    for path in sorted(folder.glob("r*.json")) if folder.is_dir() else []:
        bounds = json.loads(path.read_text())["region"]
        ranges = [_covered_blocks(*bounds[axes[i]], block[i], shape[i]) for i in space]
        if any(len(r) == 0 for r in ranges):
            continue
        sel = tuple(slice(r.start, r.stop) for r in ranges)
        t0, t1 = bounds["t"] if "t" in axes else (0, 1)
        for t in range(t0, t1):
            covered.setdefault(t, np.zeros(grid, dtype=bool))[sel] = True
    missing = []
    total = int(np.prod(grid))
    for t in track["timepoints"]:
        done = covered.get(t)
        n_done = int(done.sum()) if done is not None else 0
        if n_done == total:
            continue
        where = "" if "t" not in axes else f"timepoint {t}: "
        if n_done == 0:
            missing.append(f"{where}nothing written")
            continue
        holes = np.argwhere(~done)[:max_listed]
        listed = "; ".join(
            ", ".join(f"{axes[i]}={b * block[i]}:{min((b + 1) * block[i], shape[i])}" for i, b in zip(space, hole))
            for hole in holes)
        more = f" (and {total - n_done - len(holes)} more)" if total - n_done > len(holes) else ""
        missing.append(f"{where}{total - n_done} of {total} write blocks missing: {listed}{more}")
    return missing


def finish_tracking(image: Union[str, Path], group: Optional[str] = None) -> Dict[str, Any]:
    """Once level 0 of the tracked ``image`` is complete: remove the tracking (its attribute and the
    region records, which were only needed until now) and return a summary for its provenance (the
    expected timepoints, the write blocks and how many regions the jobs recorded)."""
    track = tracking(image, group)
    if not track:
        return {}
    folder = records_folder(image, group)
    records = sorted(folder.glob("r*.json")) if folder.is_dir() else []
    summary = {"timepoints": track["timepoints"], "write_block": track["block"], "regions_recorded": len(records)}
    for path in records:
        path.unlink()
    with contextlib.suppress(OSError):
        folder.rmdir()  # only when nothing else (e.g. fusion job records) is left in it
    root = zarr.open_group(str(image), mode="r+")
    target = root[group.strip("/")] if group else root
    del target.attrs[TRACK_KEY]
    return summary
