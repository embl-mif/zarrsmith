"""zarrsmith fuse-labels on a time-lapse segmented tile by tile, in batches of timepoints."""
from __future__ import annotations

import json
import sys

import numpy as np
import pytest

import zarrsmith.microscope_manager as mm
from zarrsmith.cli import zarrsmith as cli
from zarrsmith.mosaic_manager import fusion

SHAPE = (4, 16, 24)  # z, y, x of each tile; tile 2 starts at x 16 (overlap x 16..24)
STEP = 1000


def _frame(tile: int, t: int) -> np.ndarray:
    """One timepoint of a tile, numbered from 1 as Cellpose does. The object crossing the seam
    is id 2 of tile 1 and id 1 of tile 2 at even timepoints, id 1 and id 2 at odd ones."""
    a = np.zeros(SHAPE, np.uint16)
    cross, other = (2, 1) if t % 2 == 0 else (1, 2)
    if tile == 1:
        a[..., 0:10], a[..., 12:24] = other, cross
    else:
        cross, other = (1, 2) if t % 2 == 0 else (2, 1)
        a[..., 0:8], a[..., 10:20] = cross, other
    return a


def _mapping(t: int) -> dict:
    """The solver's mapping at timepoint t: tile 2's part of the crossing object -> tile 1's."""
    return {"2001": 1002} if t % 2 == 0 else {"2002": 1001}


def _expected(t: int) -> np.ndarray:
    out = np.zeros(SHAPE[:2] + (40,), np.uint32)
    if t % 2 == 0:
        out[..., 0:10], out[..., 12:24], out[..., 26:36] = 1001, 1002, 2002
    else:
        out[..., 0:10], out[..., 12:24], out[..., 26:36] = 1002, 1001, 2001
    return out


def _batch(tmp_path, first: int, stop: int):
    """The stores of one batch of timepoints [first, stop): one per tile, with a t axis, at the
    tile's translation; its tiles CSV (t_min = first) and its mappings (T=JSON)."""
    folder = tmp_path / f"batch_t{first}"
    folder.mkdir()
    rows = ["tile_index,segmented_tile_path,t_min"]
    for tile, x0 in ((1, 0), (2, 16)):
        data = np.stack([_frame(tile, t) for t in range(first, stop)])
        md = {"axes": "tzyx", "scales": [(1.0, 1.0, 1.0)], "data_type": "label",
              "translations": {"z": 0.0, "y": 0.0, "x": float(x0)}}
        name = f"tile{tile}_t{first}_labels.ome.zarr"
        mm.ArrayManager(data, md).to_zarr(str(folder / name), drop_singleton=False, progress=False)
        rows.append(f"{tile},/somewhere/{name},{first}")
    csv = tmp_path / f"batch_t{first}.csv"
    csv.write_text("\n".join(rows) + "\n")
    mappings = []
    for t in range(first, stop):
        path = tmp_path / f"img_t{t}_global_label_mapping.json"
        path.write_text(json.dumps(_mapping(t)))
        mappings.append(f"{t}={path}")
    return folder, csv, mappings


def _run(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["zarrsmith", *map(str, argv)])
    cli.main()


def _time_lapse(tmp_path):
    """Every store of the time-lapse in one folder (segmented in two batches: timepoints 0-1 and 2),
    its tiles CSV and the mappings (T=JSON)."""
    folder = tmp_path / "all"
    folder.mkdir()
    rows, mappings = ["tile_index,segmented_tile_path,t_min"], []
    for first, stop in ((0, 2), (2, 3)):
        batch, csv, maps = _batch(tmp_path, first, stop)
        for store in batch.iterdir():
            store.rename(folder / store.name)
        rows += csv.read_text().splitlines()[1:]
        mappings += maps
    csv = tmp_path / "all.csv"
    csv.write_text("\n".join(rows) + "\n")
    return folder, csv, mappings


def test_stores_of_one_tile_over_time_are_one_tile(tmp_path, monkeypatch):
    folder, csv, mappings = _time_lapse(tmp_path)
    out = tmp_path / "fused.ome.zarr"
    _run(monkeypatch, "fuse-labels", "-i", folder, "-z", out, "--tiles_csv", csv,
         "--label_offset_step", STEP, "-lm", *mappings, "-nl", "1")

    zm = mm.ZarrManager(str(out))
    level0 = zm.data[0].compute()
    assert "".join(zm.metadata["axes"]) == "tzyx" and level0.shape[0] == 3
    for t in range(3):
        np.testing.assert_array_equal(level0[t], _expected(t))


def test_timepoints_and_regions_are_fused_by_separate_jobs(tmp_path, monkeypatch):
    monkeypatch.setattr(fusion, "_REGION_3D", (8, 8))  # several regions per timepoint
    folder, csv, mappings = _time_lapse(tmp_path)
    by_t = dict(m.split("=", 1) for m in mappings)
    base = ["fuse-labels", "-i", folder, "--tiles_csv", csv, "--label_offset_step", STEP, "-nl", "2",
            "-sh", "none", "-cs", 1, 1, 4, 8, 8]
    out = tmp_path / "merged.ome.zarr"
    _run(monkeypatch, *base, "-lm", *mappings, "-z", out, "--allocate_only")
    # any order; each job needs only the mappings of its timepoints. Timepoint 2: one job, every region
    # (--write_regions without K/N); timepoints 0 and 1: two jobs, half of the regions each
    _run(monkeypatch, *base, "-lm", f"2={by_t['2']}", "-z", out, "--write_regions", "-tp", 2)
    for k in (2, 1):
        _run(monkeypatch, *base, "-lm", *(f"{t}={by_t[str(t)]}" for t in (0, 1)), "-z", out,
             "-tp", 0, 1, "--write_regions", f"{k}/2")
    assert (tmp_path / "merged.label_offsets.csv").exists()  # one offsets file, the same for every job
    _run(monkeypatch, "pyramid", "-z", out)

    zm = mm.ZarrManager(str(out))
    level0 = zm.data[0].compute()
    assert "".join(zm.metadata["axes"]) == "tzyx" and level0.shape == (3,) + SHAPE[:2] + (40,)
    assert level0.dtype == np.uint32
    for t in range(3):
        np.testing.assert_array_equal(level0[t], _expected(t))
    np.testing.assert_array_equal(zm.data[1].compute(), level0[:, ::2, ::2, ::2])  # labels: nearest


def test_fusing_into_an_output_not_allocated_for_the_job_is_refused(tmp_path, monkeypatch):
    folder, csv, mappings = _time_lapse(tmp_path)
    base = ["fuse-labels", "-i", folder, "--tiles_csv", csv, "--label_offset_step", STEP, "-lm", *mappings]
    with pytest.raises(FileNotFoundError, match="make it first with --allocate_only"):
        _run(monkeypatch, *base, "-z", tmp_path / "missing.ome.zarr", "--write_regions")
    plain = tmp_path / "plain.ome.zarr"
    _run(monkeypatch, *base, "-z", plain, "-nl", "1")
    with pytest.raises(ValueError, match="was not made by allocate_only"):
        _run(monkeypatch, *base, "-z", plain, "--write_regions")

    out = tmp_path / "two.ome.zarr"
    _run(monkeypatch, *base, "-z", out, "--allocate_only", "-tp", 0, 1)
    with pytest.raises(ValueError, match=r"Timepoint\(s\) \[2\] are not in"):
        _run(monkeypatch, *base, "-z", out, "--write_regions", "-tp", 2)
    with pytest.raises(ValueError, match=r"allocated for other tiles or options \(dtype uint32, now uint16\)"):
        _run(monkeypatch, *base, "-z", out, "--write_regions", "-dt", "uint16")
    assert not mm.ZarrManager(str(out)).data[0].compute().any()  # nothing written


def test_every_timepoint_needs_a_mapping(tmp_path, monkeypatch):
    folder, csv, mappings = _batch(tmp_path, 0, 2)
    with pytest.raises(ValueError, match=r"No --label_mapping for timepoint\(s\) \[1\]"):
        _run(monkeypatch, "fuse-labels", "-i", folder, "-z", tmp_path / "o.ome.zarr", "--tiles_csv", csv,
             "--label_offset_step", STEP, "-lm", mappings[0])
    with pytest.raises(ValueError, match="Several --label_mapping files for timepoint 0"):
        _run(monkeypatch, "fuse-labels", "-i", folder, "-z", tmp_path / "o.ome.zarr", "--tiles_csv", csv,
             "--label_offset_step", STEP, "-lm", mappings[0], mappings[0])
