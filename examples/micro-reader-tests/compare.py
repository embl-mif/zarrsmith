"""Compare what the readers found in one dataset. No file is opened here: ``run.py`` gives the
results of ``read_one.py``."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np

REFERENCE = "zarrsmith"

IMAGE_FIELDS = ("shape", "dtype", "level_shapes", "scenes", "pixel_size_z", "pixel_size_y", "pixel_size_x",
                "position_z", "position_y", "position_x", "channel_names", "channel_colors", "time_increment")
TILE_FIELDS = ("n_tiles", "n_timepoints", "n_fields", "tile_shapes", "dtype", "pixel_size_z", "pixel_size_y",
               "pixel_size_x", "channel_names")

#: Verdicts. Those in PROBLEMS need a look before micro-reader can replace the reader.
OK, MISSING, DIFFERENT, WRONG, FAILED, COSTLY = "ok", "MISSING", "DIFFERENT", "WRONG", "FAILED", "COSTLY"
EXTRA, ABSENT, NOT_COMPARED = "extra", "absent", "not compared"
PROBLEMS = (MISSING, DIFFERENT, WRONG, FAILED, COSTLY)

PIXEL_SIZE_TOLERANCE = 1e-4  # relative
POSITION_TOLERANCE = 0.5  # pixels
TIME_TOLERANCE = 1e-2  # relative
#: cost: a problem when both the factor and the amount are exceeded
COST_FACTOR, COST_BYTES, COST_SECONDS, COST_MEMORY = 3.0, 50e6, 2.0, 300e6


def row(field: str, reader: str, value: Any, reference: Any, verdict: str, note: str = "") -> Dict[str, Any]:
    return {"field": field, "reader": reader, "value": value, "reference": reference, "verdict": verdict, "note": note}


def is_missing(value) -> bool:
    """``None``, or a list with nothing but ``None``."""
    return value is None or (isinstance(value, list) and all(v is None for v in value))


def same(field: str, a, b, pixel_size: Optional[float] = None) -> bool:
    if field.startswith("pixel_size"):
        return bool(np.isclose(a, b, rtol=PIXEL_SIZE_TOLERANCE, atol=0))
    if field.startswith("position"):
        return abs(a - b) <= POSITION_TOLERANCE * (pixel_size or 1.0)
    if field == "time_increment":
        return bool(np.isclose(a, b, rtol=TIME_TOLERANCE, atol=0))
    if field == "channel_colors":
        return [None if c is None else str(c).lstrip("#").upper() for c in a] == \
               [None if c is None else str(c).lstrip("#").upper() for c in b]
    if field == "dtype":
        return np.dtype(a) == np.dtype(b)
    return a == b


def compare_field(field: str, reader: str, value, reference, pixel_size=None) -> Dict[str, Any]:
    """``value`` of ``reader`` against the one of the dedicated reader."""
    if is_missing(value) and is_missing(reference):
        return row(field, reader, value, reference, ABSENT, "neither reader finds it")
    if is_missing(value):
        return row(field, reader, value, reference, MISSING)
    if is_missing(reference):
        return row(field, reader, value, reference, EXTRA, "the dedicated reader does not find it")
    if same(field, value, reference, pixel_size):
        return row(field, reader, value, reference, OK)
    note = ""
    if field == "level_shapes" and value[:len(reference)] == reference:
        return row(field, reader, value, reference, EXTRA, f"{len(value)} levels instead of {len(reference)}")
    if field.startswith("position") and pixel_size:
        note = f"{value - reference:+.4g} um ({(value - reference) / pixel_size:+.1f} pixels)"
    elif field == "level_shapes":
        note = f"{len(value)} level(s) instead of {len(reference)}"
    return row(field, reader, value, reference, DIFFERENT, note)


def check_expected(reader: str, metadata: Dict[str, Any], expected: Dict[str, Any]) -> List[Dict[str, Any]]:
    """The metadata of ``reader`` against the values checked by hand in ``datasets.yaml``."""
    rows = []
    for field, truth in expected.items():
        value = metadata.get(field)
        if truth is None:  # the file does not record it
            verdict = OK if is_missing(value) else WRONG
        elif is_missing(value):
            verdict = MISSING
        else:
            verdict = OK if same(field, value, truth, metadata.get(f"pixel_size_{field[-1]}")) else WRONG
        rows.append(row(f"expected {field}", reader, value, truth, verdict))
    return rows


def compare_pixels(reader: str, samples: Dict[str, np.ndarray], reference: Dict[str, np.ndarray]) -> List[Dict[str, Any]]:
    """The sample planes, one row per resolution level."""
    rows = []
    for level in sorted({k.split("_")[0] for k in (*samples, *reference)}):
        mine = {k for k in samples if k.startswith(level + "_")}
        theirs = {k for k in reference if k.startswith(level + "_")}
        field = f"pixels {level}"
        if not theirs or not mine:
            who = "the dedicated reader" if not theirs else "micro-reader"
            rows.append(row(field, reader, None, None, NOT_COMPARED, f"{who} has no such level"))
            continue
        if mine != theirs or any(samples[k].shape != reference[k].shape for k in mine):
            rows.append(row(field, reader, None, None, NOT_COMPARED, "the shapes differ"))
            continue
        differing = total = 0
        largest = 0.0
        for k in mine:
            d = np.abs(samples[k].astype(np.float64) - reference[k].astype(np.float64))
            differing, total, largest = differing + int((d > 0).sum()), total + d.size, max(largest, float(d.max(initial=0)))
        note = f"{len(mine)} planes" if not differing else \
            f"{100 * differing / total:.2g}% of the pixels differ, by up to {largest:g} ({len(mine)} planes)"
        rows.append(row(field, reader, None, None, DIFFERENT if differing else OK, note))
    return rows


def compare_tile_positions(reader: str, metadata, reference) -> List[Dict[str, Any]]:
    """Positions of the tiles, paired by their pixels. Each field may start elsewhere (a constant
    offset) and an axis may be mirrored: both are reported, neither hides a wrong layout."""
    def by_pixels(tiles):
        seen: Dict[str, List[dict]] = {}
        for t in tiles:
            if t["fingerprint"]:
                seen.setdefault(t["fingerprint"], []).append(t)
        return {k: v[0] for k, v in seen.items() if len(v) == 1}

    mine, theirs = by_pixels(metadata["tiles"]), by_pixels(reference["tiles"])
    pairs = [(mine[k], theirs[k]) for k in mine if k in theirs]
    if not pairs:
        return [row("tile positions", reader, None, None, NOT_COMPARED, "no tile has the same pixels in both readers")]
    rows = []
    a = np.array([p[0]["origin"] for p in pairs])
    b = np.array([p[1]["origin"] for p in pairs])
    fields = np.array([p[1]["field"] for p in pairs])
    for n, axis in enumerate("zyx"):
        size = reference.get(f"pixel_size_{axis}") or 1.0
        residual, offsets = {}, {}
        for sign in (1, -1):
            difference = a[:, n] - sign * b[:, n]
            offsets[sign] = {f: float(np.median(difference[fields == f])) for f in set(fields)}
            residual[sign] = float(max(abs(d - offsets[sign][f]) for d, f in zip(difference, fields)) / size)
        sign = 1 if residual[1] <= max(residual[-1], POSITION_TOLERANCE) else -1
        offset = max(offsets[sign].values(), key=abs)
        notes = [f"{len(pairs)} tiles paired", f"up to {residual[sign]:.2f} pixels apart"]
        if sign < 0:
            notes.append("axis mirrored")
        if abs(offset) > POSITION_TOLERANCE * size:
            notes.append(f"constant offset up to {offset:+.4g} um")
        bad = sign < 0 or residual[sign] > POSITION_TOLERANCE or abs(offset) > POSITION_TOLERANCE * size
        rows.append(row(f"tile positions {axis}", reader, None, None, DIFFERENT if bad else OK, ", ".join(notes)))
    return rows


def summarise_cost(runs: List[Dict[str, Any]]) -> Dict[str, Dict[str, float]]:
    """For every step, the fewest seconds (best case) and most seconds of the repeats, and the bytes and
    calls of the most expensive one."""
    steps = [k for k in runs[0]["cost"] if k != "peak_memory"]
    out: Dict[str, Any] = {}
    for step in steps:
        costs = [r["cost"][step] for r in runs]
        out[step] = {"fastest": min(c["seconds"] for c in costs), "slowest": max(c["seconds"] for c in costs),
                     "bytes": max(c["bytes"] for c in costs), "reads": max(c["reads"] for c in costs),
                     "peak_memory": max(c.get("peak_memory", 0) for c in costs)}
    out["peak_memory"] = max(r["cost"]["peak_memory"] for r in runs)
    return out


def compare_cost(reader: str, cost, reference) -> List[Dict[str, Any]]:
    rows = []
    for step in (k for k in cost if k != "peak_memory"):
        mine, theirs = cost[step], reference[step]
        more_bytes = mine["bytes"] > COST_FACTOR * theirs["bytes"] and mine["bytes"] - theirs["bytes"] > COST_BYTES
        slower = mine["fastest"] > COST_FACTOR * theirs["fastest"] and mine["fastest"] - theirs["fastest"] > COST_SECONDS
        more_memory = mine["peak_memory"] - theirs["peak_memory"] > COST_MEMORY
        note = " and ".join(w for w, bad in (("reads much more data", more_bytes), ("much slower", slower),
                                             ("needs much more memory", more_memory)) if bad)
        text = lambda c: f"{c['fastest']:.2f} s, {c['bytes'] / 1e6:.1f} MB read" + (
            f", {c['peak_memory'] / 1e6:.0f} MB memory" if c["peak_memory"] else "")
        rows.append(row(f"cost {step}", reader, text(mine), text(theirs), COSTLY if note else OK, note))
    return rows


def compare_dataset(entry: Dict[str, Any], results: Dict[str, List[Dict[str, Any]]],
                    samples: Dict[str, Dict[str, np.ndarray]]) -> List[Dict[str, Any]]:
    """Every row of one dataset. ``results``: the repeats of every reader."""
    rows: List[Dict[str, Any]] = []
    good = {r: [x for x in runs if "error" not in x] for r, runs in results.items()}
    for reader, runs in results.items():
        failed = [x for x in runs if "error" in x]
        if failed:
            rows.append(row("open", reader, None, None, FAILED, failed[0]["error"]))
        if good[reader] and entry.get("expected"):
            rows += check_expected(reader, good[reader][0]["metadata"], entry["expected"])
    if not good.get(REFERENCE):
        return rows
    reference = good[REFERENCE][0]["metadata"]
    for reader in (r for r in results if r != REFERENCE and good[r]):
        metadata = good[reader][0]["metadata"]
        tiles = entry["kind"] == "tiles"
        for field in TILE_FIELDS if tiles else IMAGE_FIELDS:
            if field == "time_increment" and reference["shape"][0] == 1 and metadata["shape"][0] == 1:
                continue  # one timepoint: no interval
            if field == "scenes" and reference[field] is None:
                continue  # the dedicated reader reads files of one image
            rows.append(compare_field(field, reader, metadata[field], reference[field],
                                      reference.get(f"pixel_size_{field[-1]}")))
        rows += (compare_tile_positions(reader, metadata, reference) if tiles else
                 compare_pixels(reader, samples[reader], samples[REFERENCE]))
        rows += compare_cost(reader, summarise_cost(good[reader]), summarise_cost(good[REFERENCE]))
    return rows
