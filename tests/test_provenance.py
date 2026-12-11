"""Provenance (Zarr provenance convention v0.1.0) of the images ZarrSmith writes: one step per command,
the history of the one input copied into a derived image, the working state never copied and removed by
the pyramid once parallel jobs are done. ``data/provenance_schema_v0.1.0.json`` is the convention's
schema (https://github.com/BioImageTools/zarr-convention-provenance, Apache-2.0), unchanged. Small
images only."""
from __future__ import annotations

import json
from pathlib import Path

import dask.array as da
import numpy as np
import pytest
import zarr

from zarrsmith.cli.zarrsmith import main
from zarrsmith.microscope_manager import ArrayManager, ZarrManager
from zarrsmith.utils.allocate import allocate_zarr
from zarrsmith.utils.provenance import CONVENTION, STATE_KEYS, STEPS_KEY, append_step, records, steps_of
from zarrsmith.utils.write_records import record_region, records_folder, tracking

SCHEMA = Path(__file__).parent / "data" / "provenance_schema_v0.1.0.json"
FORMATS = [2, 3]


def _image(path: Path, zarr_format: int) -> Path:
    """A czyx uint16 image (2, 4, 32, 32) with a bright square, one level."""
    data = np.zeros((2, 4, 32, 32), np.uint16)
    data[:, :, 8:24, 8:24] = 1000
    md = {"axes": "czyx", "size": [data.shape], "chunksize": [(1, 4, 16, 16)], "dtype": "uint16",
          "scales": [(1.0, 0.5, 0.5)], "units": ("micrometer",) * 3, "channel_names": ["DAPI", "GFP"]}
    ArrayManager([da.from_array(data, chunks=(1, 4, 16, 16))], md).to_zarr(
        str(path), ngff_version="0.4" if zarr_format == 2 else "0.5", zarr_format=zarr_format,
        drop_singleton=False, overwrite=True, progress=False)
    return path


def _attrs(path: Path) -> dict:
    return zarr.open_group(str(path), mode="r").attrs.asdict()


def _check(path: Path) -> list:
    """The steps of ``path``, after checking its attributes against the convention's schema."""
    attrs = _attrs(path)
    jsonschema = pytest.importorskip("jsonschema")
    jsonschema.validate(attrs, json.loads(SCHEMA.read_text()))
    assert [c for c in attrs["zarr_conventions"] if c.get("uuid") == CONVENTION["uuid"]] == [CONVENTION]
    return attrs[STEPS_KEY]


@pytest.mark.parametrize("zarr_format", FORMATS)
def test_each_command_appends_a_step_and_derived_images_carry_the_history(tmp_path, zarr_format):
    raw = _image(tmp_path / "raw.ome.zarr", zarr_format)
    conv = tmp_path / "conv.ome.zarr"
    main(["convert", "-i", str(raw), "-z", str(conv), "-m", "zarr", "-zf", str(zarr_format)])
    (step,) = _check(conv)
    assert step["name"] == "Convert to OME-Zarr" and step["category"] == "Conversion"
    assert step["software"]["name"] == "zarrsmith" and step["software"]["entry_point"] == "zarrsmith convert"
    assert step["software"]["version"]
    assert step["inputs"] == [{"uri": raw.resolve().as_uri(), "name": "image"}]
    assert step["parameters"]["zarr_format"] == zarr_format and "num_levels" in step["parameters"]  # defaults too
    assert "started" not in step and step["ended"] and step["zarrsmith:step_id"]  # when it was done

    res = tmp_path / "res.ome.zarr"
    main(["resample", "-i", str(conv), "-z", str(res), "-ps", "1"])
    names = [s["name"] for s in _check(res)]
    assert names == ["Convert to OME-Zarr", "Resample"]  # the input's history, then this step

    lab = tmp_path / "nuclei.ome.zarr"
    main(["threshold", "-i", str(res), "-z", str(lab), "-c", "DAPI"])
    steps = _check(lab)
    assert [s["name"] for s in steps] == ["Convert to OME-Zarr", "Resample", "Threshold"]
    assert steps[-1]["parameters"]["result"]["objects"] == 1  # the record, as history
    assert "zarrsmith_threshold" not in _attrs(lab)
    assert len({s["zarrsmith:step_id"] for s in steps}) == 3


def test_project_mask_and_filter_record_their_inputs_and_outputs(tmp_path):
    raw = _image(tmp_path / "raw.ome.zarr", 3)
    lab = tmp_path / "lab.ome.zarr"
    main(["threshold", "-i", str(raw), "-z", str(lab), "-c", "DAPI"])
    masked = tmp_path / "masked.ome.zarr"
    main(["mask", "-i", str(raw), "-l", str(lab), "-c", "DAPI", "-z", str(masked)])
    step = _check(masked)[-1]
    assert step["name"] == "Mask a channel"
    assert [i["name"] for i in step["inputs"]] == ["image", "labels"]

    table = tmp_path / "features.csv"
    main(["measure", "-i", str(raw), "-l", str(lab), "-oc", str(table)])
    kept = tmp_path / "kept.ome.zarr"
    main(["filter-labels", "-l", str(lab), "-tb", str(table), "-z", str(kept), "-oc", str(tmp_path / "kept.csv"),
          "--min_area", "1"])
    steps = _check(kept)
    assert [s["name"] for s in steps] == ["Threshold", "Filter labels"]  # the labels' history
    assert steps[-1]["outputs"] == [{"uri": (tmp_path / "kept.csv").resolve().as_uri(), "name": "kept rows"}]


def test_a_failed_command_records_nothing(tmp_path):
    raw = _image(tmp_path / "raw.ome.zarr", 3)
    with pytest.raises((SystemExit, ValueError)):
        main(["resample", "-i", str(raw), "-z", str(tmp_path / "out.ome.zarr"), "-ps", "1", "2"])  # 2 values
    assert not (tmp_path / "out.ome.zarr").exists() or STEPS_KEY not in _attrs(tmp_path / "out.ome.zarr")


def test_steps_are_appended_and_the_convention_registered_once(tmp_path):
    img = _image(tmp_path / "img.ome.zarr", 3)
    for i in range(2):
        append_step(img, {"name": f"step {i}", "software": {"name": "x", "version": "1"}})
    steps = _check(img)
    assert [s["name"] for s in steps] == ["step 0", "step 1"]


@pytest.mark.parametrize("zarr_format", FORMATS)
def test_working_state_is_never_copied_to_derived_images(tmp_path, zarr_format):
    img = _image(tmp_path / "img.ome.zarr", zarr_format)
    zarr.open_group(str(img), mode="r+").attrs.update(
        {"zarrsmith_fusion": {"allocation": {"shape": [1]}}, "zarrsmith_sources": ["a"], "custom": 1})
    out = tmp_path / "proj.ome.zarr"
    main(["project", "-i", str(img), "-z", str(out)])
    attrs = _attrs(out)
    assert not STATE_KEYS & set(attrs)
    assert attrs["custom"] == 1  # other attributes still travel


def _write_all_blocks(path: Path, t_values=(0, 1)):
    z = ZarrManager(str(path), mode="r+")
    for t in t_values:
        for y0 in (0, 16):
            for x0 in (0, 16):
                z.write_image_region(np.full((1, 4, 16, 16), 5, np.uint16), t=slice(t, t + 1),
                                     y=slice(y0, y0 + 16), x=slice(x0, x0 + 16))


def test_pyramid_sums_up_and_removes_parallel_writing_state(tmp_path):
    template = tmp_path / "raw.ome.zarr"
    _image(template, 3)
    out = tmp_path / "prob.ome.zarr"
    allocate_zarr(out, template=None, size=(2, 4, 32, 32), axes="tzyx", dtype="uint16", num_levels=2,
                  chunk_size=(1, 4, 16, 16), shards=(1, 4, 16, 16), track_writes=True)
    assert _check(out)[-1]["name"] == "Allocate empty image"
    _write_all_blocks(out, t_values=(0,))

    with pytest.warns(UserWarning, match="timepoint 1: nothing written"):  # built anyway, with a warning
        main(["pyramid", "-z", str(out)])
    assert tracking(out) and records_folder(out).is_dir()  # the state stays: the missing jobs can still run
    assert _check(out)[-1]["parameters"]["incomplete_level0"] == ["timepoint 1: nothing written"]

    _write_all_blocks(out, t_values=(1,))
    main(["pyramid", "-z", str(out)])
    step = _check(out)[-1]
    assert step["name"] == "Build pyramid"
    assert step["parameters"]["parallel_writes"] == {"timepoints": [0, 1], "write_block": [1, 4, 16, 16],
                                                     "regions_recorded": 8}
    assert tracking(out) is None and not records_folder(out).exists()
    assert [s["name"] for s in _check(out)] == ["Allocate empty image", "Build pyramid", "Build pyramid"]


def test_a_direct_writer_and_the_decorator(tmp_path):
    """record_region from a writer of its own; @records on a function of one's own."""
    img = _image(tmp_path / "img.ome.zarr", 3)

    @records("Invert", "Filtering", "my_tool.invert", output="out", inputs=(("src", "image"),), inherit="src")
    def invert(src, out, *, factor=1):
        z = ZarrManager(str(src))
        z.to_zarr(str(out), zarr_format=3, ngff_version="0.5", drop_singleton=False, overwrite=True, progress=False)

    out = tmp_path / "inv.ome.zarr"
    invert(img, out)
    step = _check(out)[-1]
    assert step["software"]["entry_point"] == "my_tool.invert" and step["parameters"] == {"src": str(img), "out": str(out), "factor": 1}
    assert steps_of(out)[-1]["zarrsmith:step_id"] == step["zarrsmith:step_id"]


def test_fusion_pyramid_sums_up_and_removes_the_allocation(tmp_path):
    """fuse-labels --allocate_only, two write jobs, pyramid: the allocation and the job records become
    history in the pyramid step, and leave the image."""
    from zarrsmith.mosaic_manager.fusion import PROVENANCE_KEY, default_jobs_path

    tiles = tmp_path / "tiles"
    tiles.mkdir()
    rows = ["tile_index,segmented_tile_path"]
    for tile, x0 in ((1, 0), (2, 30)):
        lab = np.zeros((4, 32, 40), np.uint32)
        lab[:, 4:20, 2:38] = 1
        md = {"axes": "zyx", "size": [lab.shape], "chunksize": [lab.shape], "dtype": "uint32", "data_type": "label",
              "scales": [(1.0, 0.5, 0.5)], "units": ("micrometer",) * 3,
              "translations": [{"z": 0.0, "y": 0.0, "x": x0 * 0.5}]}
        ArrayManager([da.from_array(lab)], md).to_zarr(str(tiles / f"t{tile}.ome.zarr"), ngff_version="0.5",
                                                       zarr_format=3, drop_singleton=False, overwrite=True,
                                                       progress=False)
        rows.append(f"{tile},tiles/t{tile}.ome.zarr")
    csv = tmp_path / "tiles.csv"
    csv.write_text("\n".join(rows) + "\n")
    out = tmp_path / "merged.ome.zarr"
    common = ["fuse-labels", "-i", str(tiles), "-z", str(out), "--tiles_csv", str(csv), "--label_offset_step",
              "1000", "-nl", "2"]
    main(common + ["--allocate_only"])
    main(common + ["--write_regions", "1/2"])
    main(common + ["--write_regions", "2/2"])
    assert (_attrs(out)[PROVENANCE_KEY]).get("allocation")

    main(["pyramid", "-z", str(out)])
    steps = _check(out)
    assert [s["name"] for s in steps] == ["Allocate for parallel fusion", "Build pyramid"]
    assert steps[0]["software"]["entry_point"] == "zarrsmith fuse-labels"
    assert steps[0]["parameters"]["label_offset_step"] == 1000 and steps[0]["parameters"]["tiles"] == 2
    assert {i["uri"] for i in steps[0]["inputs"]} == {(tiles / f"t{k}.ome.zarr").resolve().as_uri() for k in (1, 2)}
    step = steps[-1]
    assert step["software"]["entry_point"] == "zarrsmith pyramid"
    fusion = step["parameters"]["parallel_fusion"]
    assert fusion["allocation"]["dtype"] == "uint32"
    assert sorted(job["write_regions"] for job in fusion["jobs"]) == [[1, 2], [2, 2]]
    assert "allocation" not in (_attrs(out).get(PROVENANCE_KEY) or {})
    assert not default_jobs_path(out).exists()


def test_one_fusion_records_a_step_and_no_state(tmp_path):
    """fuse_tiles in one go: a "Fuse tiles" step with the timepoints, named after the function when called
    from Python; no working state on the image."""
    from zarrsmith.mosaic_manager import Tile, fuse_tiles

    tiles = [Tile(np.full((4, 16, 16), v, np.uint16), (0, 0, x), (1.0, 0.5, 0.5), "c0", None, 0, {"stack": "s"})
             for v, x in ((5, 0), (6, 6.0))]
    out = tmp_path / "fused.ome.zarr"
    fuse_tiles(tiles, out, blend="max", progress=False)
    (step,) = _check(out)
    assert step["name"] == "Fuse tiles" and step["category"] == "Fusion"
    assert step["software"]["entry_point"] == "zarrsmith.mosaic_manager.fuse_tiles"
    assert step["parameters"]["timepoints"] == [0] and step["parameters"]["blend"] == "max"
    assert "zarrsmith_fusion" not in _attrs(out)


def test_napari_writers_name_their_widget(tmp_path):
    """Images written from the napari widgets record the widget as what ran."""
    pytest.importorskip("napari")  # not installed by the dev extra (CI)
    from zarrsmith.napari._explorer_analysis import write_filtered_labels
    from zarrsmith.utils.provenance import run_as
    from zarrsmith.utils.labels import threshold_to_zarr

    raw = _image(tmp_path / "raw.ome.zarr", 3)
    lab = tmp_path / "lab.ome.zarr"
    run_as("napari: Threshold Preview", threshold_to_zarr, ZarrManager(str(raw)), 0, lab)
    assert _check(lab)[-1]["software"]["entry_point"] == "napari: Threshold Preview"

    table = tmp_path / "features.csv"
    main(["measure", "-i", str(raw), "-l", str(lab), "-oc", str(table)])
    import pandas as pd

    kept = tmp_path / "kept.ome.zarr"
    write_filtered_labels(ZarrManager(str(lab)), pd.read_csv(table), {"area": (1, None)}, kept)
    steps = _check(kept)
    assert [s["name"] for s in steps] == ["Threshold", "Filter labels"]
    assert steps[-1]["software"]["entry_point"] == "napari: Objects Explorer"
    assert steps[-1]["parameters"]["result"][0] == 1  # objects kept


def test_a_workflow_manager_adds_its_keys_to_every_step(tmp_path, monkeypatch):
    """ZARRSMITH_PROVENANCE_EXTRA: prefixed keys added to the step written (how nf-modules records the
    container and the repository commit), never replacing the step's own; unprefixed keys refused."""
    img = _image(tmp_path / "img.ome.zarr", 3)
    extra = {"nextflow:process": "ZARRSMITH_PYRAMID", "nextflow:workflow": {"repository": "nf-modules", "commit": "abc"}}
    monkeypatch.setenv("ZARRSMITH_PROVENANCE_EXTRA", json.dumps(extra))
    main(["pyramid", "-z", str(img), "-nl", "2"])
    step = _check(img)[-1]
    assert step["nextflow:process"] == "ZARRSMITH_PYRAMID" and step["nextflow:workflow"]["commit"] == "abc"
    assert step["name"] == "Build pyramid"

    monkeypatch.setenv("ZARRSMITH_PROVENANCE_EXTRA", json.dumps({"name": "not mine"}))
    with pytest.raises(ValueError, match="prefixed"):
        append_step(img, {"name": "x", "software": {"name": "x", "version": "1"}})
