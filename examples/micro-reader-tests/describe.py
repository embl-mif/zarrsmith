"""Print a draft entry of ``datasets.yaml`` for one dataset, with what the dedicated reader finds.

    python describe.py /data/scan.czi
    python describe.py "/data/plate__2025-Measurement 1" --kind tiles

The expected values are commented out: check each one in the microscope software (ZEN, Harmony,
cellSens, LuxControl, ...) or the acquisition notes, correct it, then uncomment it. Copied
unchecked, the test would only compare zarrsmith with itself.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from pathlib import Path

from compare import IMAGE_FIELDS, REFERENCE, TILE_FIELDS
from run import detect, read


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", type=Path)
    parser.add_argument("--kind", choices=["image", "tiles"], default="image")
    parser.add_argument("--scene", type=int, default=0)
    parser.add_argument("--microscope", help="the dedicated reader (default: detected)")
    args = parser.parse_args()
    entry = {"path": args.path.absolute(), "kind": args.kind, "scene": args.scene}
    entry["microscope"] = args.microscope or detect(entry)
    with tempfile.TemporaryDirectory() as folder:
        result = read(entry, REFERENCE, Path(folder) / "read", timeout=3600)
    if "error" in result:
        raise SystemExit(f"The {entry['microscope']} reader failed: {result['error']}")
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", f"{entry['microscope']}_{args.path.name}" +
                  (f"_s{args.scene}" if args.scene else "") + ("_tiles" if args.kind == "tiles" else ""))
    print(f"  - name: {name}\n    path: {json.dumps(str(entry['path']), ensure_ascii=False)}\n"
          f"    microscope: {entry['microscope']}\n    kind: {args.kind}\n    scene: {args.scene}\n"
          "    expected:  # check each value, then uncomment it; null: the file does not record it")
    for field in IMAGE_FIELDS if args.kind == "image" else TILE_FIELDS:
        print(f"      # {field}: {json.dumps(result['metadata'][field], ensure_ascii=False)}")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
