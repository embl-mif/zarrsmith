"""Read one dataset with one reader, in a process of its own, and save what it found.

Started by ``run.py``, once per dataset, reader and repeat: a crash, a hang, an open file or a
cache of one reader then cannot change the result of another. Writes ``<out>.json`` (metadata,
cost) and ``<out>.npz`` (sample planes). The data is only read, never changed.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import logging
import os
import re
import sys
import time
import traceback
import warnings
from pathlib import Path

import numpy as np

#: The readers compared. ``zarrsmith`` is the reference: the dedicated reader of the microscope.
READERS = {
    "zarrsmith": "the dedicated zarrsmith reader",
    "micro-reader": "micro-reader alone (zarrsmith's per-format additions switched off)",
    "micro-reader+zarrsmith": "MicroReaderManager as shipped: micro-reader plus zarrsmith's per-format additions",
}
SECONDS = {"second": 1.0, "millisecond": 1e-3, "microsecond": 1e-6, "minute": 60.0, "hour": 3600.0, "day": 86400.0}
CROP = 512  # pixels (y and x) of the sample planes, from the centre
MAX_TILES = 300  # tiles whose pixels are read, to pair the tiles of two readers
BLOCK_BYTES = 512 * 1024 ** 2  # most data read by the throughput test
#: names readers invent for a channel the file does not name
DEFAULT_NAME = re.compile(r"(C|ch|ch:|channel[ _:-]?)\d+", re.IGNORECASE)


# ---------------------------------------------------------------------------
# cost
# ---------------------------------------------------------------------------

def counters():
    """``(bytes read, read calls)`` of this process so far. Data served by the cache of the
    computer counts too, so the numbers do not depend on what was read before."""
    if os.path.exists("/proc/self/io"):
        io = dict(line.split(": ") for line in Path("/proc/self/io").read_text().splitlines())
        return int(io["rchar"]), int(io["syscr"])
    import psutil
    io = psutil.Process().io_counters()
    return io.read_bytes, io.read_count


def peak_memory() -> int:
    """Most memory this process used, in bytes."""
    try:
        import resource
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    except ImportError:
        import psutil
        return psutil.Process().memory_info().peak_wset


def measured(function):
    """``(result, {"seconds", "bytes", "reads"})`` of ``function()``."""
    b0, r0 = counters()
    start = time.perf_counter()
    result = function()
    seconds = time.perf_counter() - start
    b1, r1 = counters()
    return result, {"seconds": seconds, "bytes": b1 - b0, "reads": r1 - r0}


def drop_from_cache(path: Path) -> bool:
    """Ask Linux to forget the cached content of the dataset, so that it is read from the disk or
    the server again. ``False`` where this is not possible (Windows, macOS)."""
    if not hasattr(os, "posix_fadvise"):
        return False
    files = [path] if path.is_file() else [p for p in path.rglob("*") if p.is_file()]
    if path.suffix.lower() == ".vsi":  # its pixels are in the folder next to it
        files += [p for p in (path.parent / f"_{path.stem}_").rglob("*") if p.is_file()]
    for p in files:
        fd = os.open(p, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)
    return True


# ---------------------------------------------------------------------------
# whole images (zarrsmith convert)
# ---------------------------------------------------------------------------

def record_build_metadata():
    """Keep what the readers pass to ``build_metadata``, before it fills in default colours: the
    metadata alone does not tell a recorded value from a default one."""
    from zarrsmith.utils import metadata as module

    calls = []
    original = module.build_metadata

    def recorder(**kwargs):
        kwargs["channels"] = list(kwargs["channels"])
        calls.append(kwargs)
        return original(**kwargs)

    for name, m in list(sys.modules.items()):
        if name.startswith("zarrsmith.microscope_manager.") and hasattr(m, "build_metadata"):
            m.build_metadata = recorder
    return calls


def image_opener(reader: str, microscope: str, path: Path, scene):
    """A function that opens the dataset as ``zarrsmith convert`` does."""
    import zarrsmith.microscope_manager as mm
    from zarrsmith.microscope_manager import micro_reader_manager
    from zarrsmith.microscope_manager.readers import READERS as MANAGERS

    if reader == "zarrsmith":
        manager = MANAGERS[microscope]
        if microscope in ("zeiss", "evident"):
            return lambda: manager(path, scene_index=scene)
        return lambda: manager(path)
    if reader == "micro-reader":
        micro_reader_manager.details_for = lambda p: micro_reader_manager.FormatDetails()
    return lambda: mm.MicroReaderManager(path, scene_index=scene)


def recorded_position(m, passed) -> dict:
    """Position (um) of the first pixel along the axes the reader finds it for. The metadata alone
    does not tell: an axis without a position is 0 there, and so are all of them for a pyramid."""
    if hasattr(m, "image"):  # MicroReaderManager passes the positions of the levels, already filled in
        native = {a: float(q.to("micrometer").value) for a, q in m.image.metadata.position.items() if a in "zyx"}
        return m.details.position(m, native or None, m.metadata["scales"][0]) or {}
    given = passed.get("translations") or {}
    return dict(given if isinstance(given, dict) else given[0])


def image_record(m, passed) -> dict:
    """The metadata of an open image; ``None`` is what the reader did not find in the file."""
    from zarrsmith.utils.axes import UNRECORDED_SCALE_KEY

    md = m.metadata
    unrecorded = set(md.get(UNRECORDED_SCALE_KEY) or ())
    position = recorded_position(m, passed)
    step = md["time_increment"] * SECONDS.get(md["time_increment_unit"], float("nan"))
    record = {
        "shape": list(md["size"][0]),
        "dtype": str(np.dtype(md["dtype"])),
        "level_shapes": [list(s) for s in md["size"]],
        "scenes": [str(s) for s in getattr(m, "scenes", [])] or None,
        "channel_names": [None if DEFAULT_NAME.fullmatch(n.strip()) else n for n in md["channel_names"]],
        "channel_colors": [c if given.color is not None else None
                           for c, given in zip(md["channel_colors"], passed["channels"])],
        # 1 s is what the readers write when the file records no interval
        "time_increment": None if md["time_increment"] == 1.0 else step,
    }
    for n, axis in enumerate("zyx"):
        record[f"pixel_size_{axis}"] = None if axis in unrecorded else md["scales"][0][n]
        record[f"position_{axis}"] = position.get(axis)
    if hasattr(m, "image"):  # what else micro-reader finds
        record["native"] = native_record(m.file, m.image)
    return record


def native_record(file, image) -> dict:
    """Everything micro-reader itself says of the image, as text."""
    md = image.metadata
    channels = [{a: str(getattr(ch, a)) for a in ("name", "color", "emission_wavelength", "excitation_wavelength")
                 if getattr(ch, a) is not None} for ch in md.channels]
    return {"backend": file.backend, "format": file.format, "index": dict(image.index),
            "pixel_sizes": {a: str(q) for a, q in md.pixel_sizes.items()},
            "position": {a: str(q) for a, q in md.position.items()},
            "stage_position": {a: str(q) for a, q in md.stage_position.items()},
            "coordinate_system": md.coordinate_system, "channels": channels, "plates": len(file.plates)}


def centre(n: int) -> slice:
    start = max(0, (n - CROP) // 2)
    return slice(start, min(n, start + CROP))


def image_samples(levels) -> dict:
    """Centre crops: first and last timepoint, first, middle and last plane, every channel of the
    full resolution, and the middle plane of every other level."""
    samples = {}
    for n, level in enumerate(levels):
        nt, nc, nz, ny, nx = level.shape
        ts = sorted({0, nt - 1}) if n == 0 else [0]
        zs = sorted({0, nz // 2, nz - 1}) if n == 0 else [nz // 2]
        for t in ts:
            for c in range(min(nc, 8)):
                for z in zs:
                    samples[f"level{n}_t{t}_c{c}_z{z}"] = np.asarray(level[t, c, z, centre(ny), centre(nx)].compute())
    return samples


def read_image(reader, microscope, path, scene):
    opener = image_opener(reader, microscope, path, scene)
    calls = record_build_metadata()
    m, cost = measured(opener)
    cost["peak_memory"] = peak_memory()
    record = image_record(m, calls[-1])
    costs = {"open": cost}
    full = m.data[0]
    nt, nc, nz, ny, nx = full.shape
    _, costs["plane"] = measured(lambda: full[0, 0, nz // 2].compute())
    planes = max(1, min(nz, BLOCK_BYTES // (ny * nx * full.dtype.itemsize)))
    block, costs["block"] = measured(lambda: full[0, 0, :planes].compute())
    costs["block"]["pixels_bytes"] = int(block.nbytes)
    del block
    samples = image_samples(m.data)
    m.close()
    return record, costs, samples


# ---------------------------------------------------------------------------
# raw tiles (zarrsmith fuse)
# ---------------------------------------------------------------------------

def tiles_opener(reader: str, microscope: str, path: Path):
    """A function that scans the acquisition as ``zarrsmith fuse`` does. Harmony's flat-field
    correction is off: it would change the pixels the tiles are paired by."""
    from zarrsmith.mosaic_manager import MOSAIC_READERS, MicroReaderMosaicManager
    from zarrsmith.mosaic_manager import micro_reader_mosaic_manager as module

    if reader == "zarrsmith":
        options = {"flatfield": False} if microscope == "opera" else {}
        return lambda: MOSAIC_READERS[microscope](path, **options)
    if reader == "micro-reader":
        module.layout_for = lambda name: None
        MicroReaderMosaicManager._scan_delegate = lambda self: None
    return lambda: MicroReaderMosaicManager(path, flatfield=False)


def fingerprint(data):
    """Identifies a tile by the pixels of its middle plane; ``None`` when they are all equal."""
    nz, ny, nx = data.shape
    crop = np.ascontiguousarray(data[nz // 2, centre(ny), centre(nx)])
    if crop.size == 0 or crop.min() == crop.max():
        return None
    return hashlib.blake2b(crop.tobytes(), digest_size=12).hexdigest()


def read_tiles(reader, microscope, path, scene):
    from zarrsmith.utils.axes import UNRECORDED_SCALE_KEY

    m, cost = measured(tiles_opener(reader, microscope, path))
    cost["peak_memory"] = peak_memory()
    first = [t for t in m.tiles if t.timepoint == m.timepoints[0]]
    sample = sorted(first, key=lambda t: (t.channel != first[0].channel, t.origin))[:MAX_TILES]
    prints, read = measured(lambda: [fingerprint(t.data) for t in sample])
    tile = m.tiles[0]
    unrecorded = set(tile.attrs.get(UNRECORDED_SCALE_KEY) or ())
    record = {
        "n_tiles": len(m.tiles), "n_timepoints": len(m.timepoints), "n_fields": len(m.fields),
        "tile_shapes": sorted({t.shape for t in m.tiles}), "dtype": str(tile.dtype),
        "channel_names": [None if DEFAULT_NAME.fullmatch(c.strip()) else c for c in m.channels],
        "tiles": [{"fingerprint": p, "origin": list(t.origin), "channel": t.channel, "field": t.field,
                   "stack": str(t.attrs.get("stack"))} for t, p in zip(sample, prints)],
        "tiles_of_first_timepoint": len(first),
    }
    for n, axis in enumerate("zyx"):
        record[f"pixel_size_{axis}"] = None if axis in unrecorded else tile.voxel_size[n]
    m.close()
    return record, {"open": cost, "tiles": read}, {}


# ---------------------------------------------------------------------------

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("path", type=Path)
    parser.add_argument("--reader", choices=list(READERS), required=True)
    parser.add_argument("--microscope", required=True)
    parser.add_argument("--kind", choices=["image", "tiles"], default="image")
    parser.add_argument("--scene", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True, help="output files, without suffix")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, stream=sys.stderr)

    # load the libraries first, so that opening the file does not pay for it
    import zarrsmith.microscope_manager  # noqa: F401
    import zarrsmith.mosaic_manager  # noqa: F401
    for name in ("micro_reader", "tifffile", "imagecodecs", "h5py", "bioio", "bioio_czi", "pylibCZIrw.czi", "slideio"):
        try:
            importlib.import_module(name)
        except ImportError:
            pass

    result = {"reader": args.reader, "cache_dropped": drop_from_cache(args.path), "warnings": []}
    samples = {}
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            read = read_image if args.kind == "image" else read_tiles
            result["metadata"], result["cost"], samples = read(args.reader, args.microscope, args.path, args.scene)
            result["cost"]["peak_memory"] = peak_memory()
        except Exception as e:
            result["error"] = f"{type(e).__name__}: {e}"
            result["traceback"] = traceback.format_exc()
    result["warnings"] = sorted({f"{w.category.__name__}: {w.message}" for w in caught
                                 if not issubclass(w.category, (DeprecationWarning, ResourceWarning))})
    np.savez_compressed(f"{args.out}.npz", **samples)
    Path(f"{args.out}.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
