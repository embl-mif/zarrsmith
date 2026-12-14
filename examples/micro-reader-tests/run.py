"""Compare the dedicated zarrsmith readers with micro-reader on the datasets of ``datasets.yaml``.

    python run.py                          # every dataset
    python run.py --only opera             # datasets whose name contains "opera"
    python run.py --out results/mr-0.7.1   # keep the results of one micro-reader version

Writes ``report.md`` (read this), ``results.csv`` (every comparison, one per line) and ``raw/``
(what every reader found) in the output folder. See README.md.
"""
from __future__ import annotations

import argparse
import csv
import json
import platform
import subprocess
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import yaml

from compare import (ABSENT, EXTRA, IMAGE_FIELDS, OK, PROBLEMS, REFERENCE, TILE_FIELDS, compare_dataset,
                     summarise_cost)
from read_one import READERS

HERE = Path(__file__).parent
PLAIN, SHIPPED = "micro-reader", "micro-reader+zarrsmith"


def load_datasets(config: Path) -> List[Dict[str, Any]]:
    """The entries of ``datasets.yaml``, checked, with their defaults."""
    content = yaml.safe_load(config.read_text(encoding="utf-8")) or {}
    root = Path(content.get("root") or config.parent)
    entries, names = [], set()
    for n, given in enumerate(content.get("datasets") or []):
        entry = {"kind": "image", "scene": 0, "expected": {}, **given}
        where = f"{config.name}, dataset {entry.get('name', n + 1)}"
        unknown = set(entry) - {"name", "path", "kind", "scene", "microscope", "expected"}
        if unknown or not {"name", "path"} <= set(entry):
            raise SystemExit(f"{where}: needs 'name' and 'path'; unknown keys: {sorted(unknown) or 'none'}.")
        if entry["kind"] not in ("image", "tiles"):
            raise SystemExit(f"{where}: kind is 'image' or 'tiles', not {entry['kind']!r}.")
        entry["expected"] = entry["expected"] or {}
        fields = IMAGE_FIELDS if entry["kind"] == "image" else TILE_FIELDS
        if set(entry["expected"]) - set(fields):
            raise SystemExit(f"{where}: unknown expected fields {sorted(set(entry['expected']) - set(fields))}; "
                             f"known: {', '.join(fields)}.")
        if entry["name"] in names or any(c in entry["name"] for c in '/\\:*?"<>| '):
            raise SystemExit(f"{where}: names must be unique, without spaces or slashes.")
        names.add(entry["name"])
        entry["path"] = root / entry["path"]  # an absolute path stays as it is
        entries.append(entry)
    return entries


def detect(entry: Dict[str, Any]) -> str:
    """The dedicated reader of the dataset."""
    if entry["kind"] == "image":
        from zarrsmith.microscope_manager.readers import detect_reader
        found = detect_reader(entry["path"])
        found = found and found[1]
    else:
        from zarrsmith.mosaic_manager import detect_microscope
        found = detect_microscope(entry["path"])
    if found in (None, "micro-reader", "zarr", "zarrv04"):
        raise ValueError(f"no dedicated reader recognises it (found: {found}); set 'microscope:' if there is one")
    return found


def read(entry: Dict[str, Any], reader: str, out: Path, timeout: float) -> Dict[str, Any]:
    """The result of ``read_one.py`` for one reader, in a new process."""
    out.parent.mkdir(parents=True, exist_ok=True)
    for old in (Path(f"{out}.json"), Path(f"{out}.npz")):
        old.unlink(missing_ok=True)
    command = [sys.executable, str(HERE / "read_one.py"), str(entry["path"]), "--reader", reader, "--microscope",
               entry["microscope"], "--kind", entry["kind"], "--scene", str(entry["scene"]), "--out", str(out)]
    with open(f"{out}.log", "w", encoding="utf-8") as log:
        try:
            code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            return {"reader": reader, "error": f"not finished after {timeout:g} s"}
    if not Path(f"{out}.json").exists():
        return {"reader": reader, "error": f"the process ended with code {code}, see {out.name}.log"}
    return json.loads(Path(f"{out}.json").read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------

def text(value: Any) -> str:
    """A value for a cell of the report."""
    if value is None:
        return "–"
    if isinstance(value, float):
        return f"{value:.6g}"
    if isinstance(value, list):
        shown = ", ".join(text(v) for v in value[:8]) + (", ..." if len(value) > 8 else "")
        return f"({shown})" if value and not isinstance(value[0], (str, type(None))) else shown
    return str(value).replace("|", "\\|").replace("\n", " ")


def table(header: List[str], lines: List[List[str]]) -> List[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header),
            *("| " + " | ".join(line) + " |" for line in lines), ""]


def problems(rows, reader: str) -> List[str]:
    return [r["field"] for r in rows if r["reader"] == reader and r["verdict"] in PROBLEMS]


def outcome(rows, reader: str) -> str:
    """Summary cell of one reader."""
    mine = [r for r in rows if r["reader"] == reader]
    found = problems(rows, reader)
    if not mine:
        return "not compared"
    if not found:
        return "ok"
    return f"**{len(found)} to check**: " + ", ".join(found[:6]) + (", ..." if len(found) > 6 else "")


def versions() -> str:
    found = []
    for name in ("zarrsmith", "micro-reader", "micro-reader-core", "micro-reader-codecs", "tifffile", "h5py",
                 "bioio-czi", "slideio"):
        try:
            found.append(f"{name} {version(name)}")
        except PackageNotFoundError:
            pass
    return ", ".join(found)


def write_report(path: Path, done: List[Dict[str, Any]]) -> None:
    out = ["# zarrsmith readers and micro-reader", "", f"{versions()}; Python {platform.python_version()}, "
           f"{platform.system()}.", ""]
    for name, description in READERS.items():
        out.append(f"- **{name}**: {description}")
    out += ["", "Two readers that agree can both be wrong. Only the *expected* rows, from values checked by hand, "
            "say that the metadata is correct.", "", "## Summary", ""]
    lines = []
    for d in done:
        checked = "yes" if d["entry"]["expected"] else "**no**"
        reference = ("**not read**" if not d["reference_read"] else
                     outcome(d["rows"], REFERENCE) if d["entry"]["expected"] else "not checked")
        lines.append([d["entry"]["name"], d["entry"].get("microscope", "?"), checked, reference,
                      outcome(d["rows"], PLAIN), outcome(d["rows"], SHIPPED)])
    out += table(["dataset", "reader", "expected values", "zarrsmith", "micro-reader alone", "with zarrsmith's additions"],
                 lines)

    gaps: Dict[str, Dict[str, set]] = {}
    extras: Dict[str, set] = {}
    for d in done:
        if not d["reference_read"]:  # nothing to compare with
            continue
        microscope = d["entry"]["microscope"]
        alone, shipped = ({f.removeprefix("expected ") for f in problems(d["rows"], r)} for r in (PLAIN, SHIPPED))
        g = gaps.setdefault(microscope, {"added": set(), "open": set()})
        g["added"] |= alone - shipped
        g["open"] |= shipped
        extras.setdefault(microscope, set()).update(d["extra"])
    out += ["## What is left, by microscope", "", "*Added by zarrsmith*: micro-reader alone has a problem, zarrsmith's "
            "additions solve it. They can go once micro-reader does it. *Still open*: a problem even with them.", ""]
    names = lambda s: ", ".join(sorted(s)) or "–"
    out += table(["reader", "added by zarrsmith", "still open", "only micro-reader finds"],
                 [[m, names(g["added"]), names(g["open"]), names(extras[m])] for m, g in sorted(gaps.items())])

    out += ["## Cost", "", "Seconds are the fastest - slowest of the repeats. Bytes are what the reader asked for, "
            "from the disk or from the cache: compare those first.", ""]
    lines = []
    for d in done:
        for reader, cost in d["cost"].items():
            cells = [f"{c['fastest']:.2f} - {c['slowest']:.2f} s, {c['bytes'] / 1e6:.0f} MB, {c['reads']} reads"
                     if (c := cost.get(step)) else "–" for step in ("open", "plane", "block", "tiles")]
            lines.append([d["entry"]["name"], reader, *cells, f"{cost['open']['peak_memory'] / 1e6:.0f} / {cost['peak_memory'] / 1e6:.0f} MB"])
    out += table(["dataset", "reader", "open", "one plane", "block of planes", "one crop per tile", "peak memory (open / all)"], lines)

    out += ["## Datasets", ""]
    for d in done:
        out += [f"### {d['entry']['name']}", "", f"`{d['entry']['path']}`, {d['entry']['kind']}, "
                f"scene {d['entry']['scene']}", ""]
        shown = [r for r in d["rows"] if r["verdict"] not in (OK, ABSENT)]
        agreed = sorted({r["field"] for r in d["rows"] if r["verdict"] == OK} - {r["field"] for r in shown})
        absent = sorted({r["field"] for r in d["rows"] if r["verdict"] == ABSENT})
        if shown:
            out += table(["field", "reader", "verdict", "found", "zarrsmith or expected", "note"],
                         [[r["field"], r["reader"], f"**{r['verdict']}**" if r["verdict"] in PROBLEMS else r["verdict"],
                           text(r["value"]), text(r["reference"]), text(r["note"]) if r["note"] else ""]
                          for r in shown])
        out += [f"Agreed: {', '.join(agreed) or 'nothing'}.", ""]
        if absent:
            out += [f"Found by no reader: {', '.join(absent)}.", ""]
        for reader, messages in d["warnings"].items():
            out += [f"- {reader}: {text(m)[:400]}" for m in messages[:5]]
        out.append("")
    path.write_text("\n".join(out), encoding="utf-8")


def run_dataset(entry: Dict[str, Any], raw: Path, repeats: int, timeout: float) -> Dict[str, Any]:
    results: Dict[str, List[Dict[str, Any]]] = {r: [] for r in READERS}
    done = {"entry": entry, "cost": {}, "warnings": {}, "extra": set(), "reference_read": False}
    try:
        if not entry["path"].exists():
            raise FileNotFoundError(f"{entry['path']} does not exist")
        entry["microscope"] = entry.get("microscope") or detect(entry)
    except Exception as e:
        done["rows"] = [{"field": "open", "reader": r, "value": None, "reference": None, "verdict": "FAILED",
                         "note": str(e)} for r in READERS]
        return done
    order = list(READERS)
    for k in range(repeats):  # each reader goes first in turn: the first may pay for an empty cache
        for reader in order[k % len(order):] + order[:k % len(order)]:
            print(f"  {reader}, {k + 1}/{repeats}", flush=True)
            results[reader].append(read(entry, reader, raw / entry["name"] / f"{reader}_{k}", timeout))
    samples = {}
    for reader, runs in results.items():
        good = [k for k, x in enumerate(runs) if "error" not in x]
        if not good:
            continue
        with np.load(raw / entry["name"] / f"{reader}_{good[0]}.npz") as stored:
            samples[reader] = dict(stored)
        done["cost"][reader] = summarise_cost([runs[k] for k in good])
        done["warnings"][reader] = runs[good[0]]["warnings"]
        native = runs[good[0]]["metadata"].get("native", {})
        done["extra"] |= {f for ch in native.get("channels", []) for f in ch if f.endswith("wavelength")}
    done["reference_read"] = REFERENCE in samples
    done["rows"] = compare_dataset(entry, results, samples)
    done["extra"] |= {r["field"] for r in done["rows"] if r["verdict"] == EXTRA and r["reader"] == PLAIN}
    return done


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=HERE / "datasets.yaml")
    parser.add_argument("--out", type=Path, default=HERE / "results" / "latest")
    parser.add_argument("--only", default="", help="only the datasets whose name contains this text")
    parser.add_argument("--repeats", type=int, default=3, help="how often every reader reads a dataset (default 3)")
    parser.add_argument("--timeout", type=float, default=1800, help="seconds for one reading (default 1800)")
    args = parser.parse_args()
    if not args.config.is_file():
        raise SystemExit(f"{args.config} not found: copy datasets.example.yaml and list your data (see README.md).")
    entries = [e for e in load_datasets(args.config) if args.only in e["name"]]
    if not entries:
        raise SystemExit("No dataset to read.")
    done = []
    for n, entry in enumerate(entries, 1):
        print(f"[{n}/{len(entries)}] {entry['name']}", flush=True)
        done.append(run_dataset(entry, args.out / "raw", max(1, args.repeats), args.timeout))
        write_report(args.out / "report.md", done)  # after every dataset: an interrupted run keeps its results
        with open(args.out / "results.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, ["dataset", "field", "reader", "verdict", "value", "reference", "note"])
            writer.writeheader()
            for d in done:
                writer.writerows({"dataset": d["entry"]["name"], **r} for r in d["rows"])
        for reader in (PLAIN, SHIPPED):
            print(f"  -> {reader}: {outcome(done[-1]['rows'], reader).replace('**', '')}", flush=True)
    print(f"Report: {args.out / 'report.md'}")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
