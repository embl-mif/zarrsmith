"""project, threshold, mask, measure, filter-labels (library and command line), and
fuse-labels --tiles_csv."""
from __future__ import annotations

import json
from types import SimpleNamespace

import dask.array as da
import numpy as np
import pandas as pd
import pytest

import zarrsmith.microscope_manager as mm
from zarrsmith.cli import zarrsmith as cli
from zarrsmith.utils.labels import (filter_labels, fit_shape, format_limits, grid_mismatch, limits_mask, mask_channel,
                                    otsu_thresholds, parse_limits, project, resolve_channel, threshold_labels)
from zarrsmith.utils.measure import measure_labels


def _threshold_record(path):
    """What threshold did: the result of the image's last provenance step."""
    from zarrsmith.utils.provenance import steps_of

    step = steps_of(path)[-1]
    assert step["name"] == "Threshold"
    return step["parameters"]["result"]


def _image(path, axes="czyx", shape=(2, 8, 64, 96), levels=3, translated=True):
    data = np.full(shape, 100, np.uint16)
    index = {a: i for i, a in enumerate(axes)}
    for k, (y, x) in enumerate(((10, 10), (30, 60), (50, 20), (40, 80))):  # four bright cubes in channel 0
        sl = [slice(None)] * len(axes)
        sl[index["c"]] = 0
        sl[index["y"]], sl[index["x"]] = slice(y, y + 8), slice(x, x + 8 + 4 * k)  # different sizes
        sl[index["z"]] = slice(2, 6)
        data[tuple(sl)] = 1000
    spatial = [a for a in axes if a in "zyx"]
    md = {"axes": axes, "size": [shape], "chunksize": [tuple(1 if a in "tc" else min(n, 16) for a, n in zip(axes, shape))],
          "dtype": "uint16", "data_type": "intensity", "scales": [tuple({"z": 2.0, "y": 0.5, "x": 0.5}[a] for a in spatial)],
          "units": ("micrometer",) * len(spatial), "channel_names": ["DAPI", "GFP"], "channel_colors": ["0000FF", "00FF00"]}
    if translated:
        md["translations"] = [{a: {"z": 10.0, "y": 5.0, "x": 3.0}[a] for a in spatial}]
    m = mm.ArrayManager([da.from_array(data)], md)
    m.build_pyramid(num_levels=levels, downscale_factor=(1, 2, 2))
    m.to_zarr(str(path), drop_singleton=False, progress=False)
    return mm.ZarrManager(str(path), mode="r")


def test_fit_shape_and_resolve_channel():
    a = np.ones((4, 5))
    assert fit_shape(a, (3, 7)).shape == (3, 7) and fit_shape(a, (3, 7))[:, 5:].sum() == 0
    assert fit_shape(da.ones((4, 5)), (6, 3)).shape == (6, 3)
    assert resolve_channel("GFP", ["DAPI", "GFP"], 2) == 1 and resolve_channel("0", ["DAPI", "GFP"], 2) == 0
    with pytest.raises(ValueError, match="Unknown channel"):
        resolve_channel("RFP", ["DAPI", "GFP"], 2)
    assert parse_limits("solidity:0.8:;area::100") == {"solidity": (0.8, None), "area": (None, 100.0)}


def test_project_drops_the_axis_everywhere(tmp_path):
    image = _image(tmp_path / "img.ome.zarr")
    out = project(image)
    assert out.metadata["axes"] == "cyx"
    for src, got in zip(image.data, out.data):
        assert np.array_equal(np.asarray(src).max(axis=1), np.asarray(got))
    assert [tuple(s) for s in out.metadata["scales"]] == [tuple(s)[1:] for s in image.metadata["scales"]]
    assert all("z" not in t for t in out.metadata["translations"])
    assert project(image, method="mean").data[0].dtype == np.float32


def test_threshold_labels_every_level_with_the_same_ids(tmp_path):
    image = _image(tmp_path / "img.ome.zarr")
    labels = threshold_labels(image, "DAPI", level=0)
    assert labels.metadata["axes"] == "zyx" and labels.metadata["data_type"] == "label"
    ids0 = set(np.unique(np.asarray(labels.data[0]))) - {0}
    assert len(ids0) == 4 and len(labels.data) == 3
    assert set(np.unique(np.asarray(labels.data[2]))) - {0} <= ids0
    from_level = threshold_labels(image, 0, level=1, levels="from_level")
    assert len(from_level.data) == 2
    assert [tuple(s) for s in from_level.metadata["scales"]] == [tuple(s) for s in image.metadata["scales"][1:]]


def test_measure_filter_and_mask(tmp_path):
    image = _image(tmp_path / "img.ome.zarr")
    labels_am = threshold_labels(image, "DAPI")
    labels_am.to_zarr(str(tmp_path / "labels.ome.zarr"), drop_singleton=False, progress=False)
    labels = mm.ZarrManager(str(tmp_path / "labels.ome.zarr"), mode="r")

    table = measure_labels(image, labels, channels=["DAPI"], dataset_id="img")
    assert list(table.columns[:2]) == ["dataset_id", "label"] and len(table) == 4
    assert "mean_intensity_ch0_DAPI" in table.columns and (table["mean_intensity_ch0_DAPI"] == 1000).all()

    smallest = table["area"].min()
    filtered, kept = filter_labels(labels, table, {"area": (smallest + 1, None)})
    assert len(kept) == 3 and sorted(kept["label"]) == [1, 2, 3]
    assert set(kept["original_label"]) == set(table["label"][table["area"] > smallest])
    for level in filtered.data:
        assert set(np.unique(np.asarray(level))) <= {0, 1, 2, 3}

    masked = mask_channel(image, labels, "DAPI")
    assert masked.metadata["channel_names"] == ["DAPI", "GFP", "DAPI_clean"]
    level0 = np.asarray(masked.data[0])
    lab0 = np.asarray(labels.data[0])
    assert np.array_equal(level0[2], np.where(lab0 != 0, level0[0], 0))
    only = mask_channel(image, labels, 0, append=False)
    assert only.metadata["channel_names"] == ["DAPI_clean"] and only.data[0].shape[0] == 1


def test_labels_of_another_resolution_are_refused(tmp_path):
    image = _image(tmp_path / "img.ome.zarr")  # z, y, x levels: 8 x 64 x 96, 8 x 32 x 48, 8 x 16 x 24
    labels_am = threshold_labels(image, "DAPI")
    labels_am.to_zarr(str(tmp_path / "labels.ome.zarr"), drop_singleton=False, progress=False)
    labels = mm.ZarrManager(str(tmp_path / "labels.ome.zarr"), mode="r")

    # a pixel or two of rounding is fitted; another level is refused, naming the level that matches
    assert grid_mismatch((8, 63, 95), (8, 64, 96), "zyx") is None
    assert "8 x 32 x 48" in grid_mismatch((8, 32, 48), (8, 64, 96), "zyx")
    with pytest.raises(ValueError, match=r"not the same grid.*Labels level 1 matches image level 1"):
        measure_labels(image, labels, level=1, labels_level=0)
    with pytest.raises(ValueError, match="No labels level matches"):
        measure_labels(image, SimpleNamespace(data=labels.data[1:], metadata=labels.metadata), level=0,
                       labels_level=0)
    assert len(measure_labels(image, labels, level=1, labels_level=1)) == 4

    # a labels pyramid with as many levels as the image's, each a level coarser (as in some public stores)
    shifted = SimpleNamespace(data=[*labels.data[1:], labels.data[2][:, ::2, ::2]], metadata=labels.metadata)
    with pytest.raises(ValueError, match="At pyramid level 0, the labels are 8 x 32 x 48"):
        mask_channel(image, shifted, "DAPI")


@pytest.mark.slow
def test_command_line_chain(tmp_path):
    img = tmp_path / "img.ome.zarr"
    _image(img, axes="tczyx", shape=(2, 2, 8, 64, 96))
    cli.main(["project", "-i", str(img), "-z", str(tmp_path / "mip.ome.zarr")])
    cli.main(["threshold", "-i", str(tmp_path / "mip.ome.zarr"), "-z", str(tmp_path / "lab.ome.zarr"), "-c", "DAPI"])
    cli.main(["measure", "-i", str(tmp_path / "mip.ome.zarr"), "-l", str(tmp_path / "lab.ome.zarr"),
              "-oc", str(tmp_path / "f.csv")])
    table = pd.read_csv(tmp_path / "f.csv")
    assert set(table["timepoint"]) == {0, 1} and (table.groupby("timepoint").size() == 4).all()
    cli.main(["filter-labels", "-l", str(tmp_path / "lab.ome.zarr"), "-tb", str(tmp_path / "f.csv"),
              "-z", str(tmp_path / "kept.ome.zarr"), "-oc", str(tmp_path / "kept.csv"), "--min_area", "1"])
    cli.main(["mask", "-i", str(tmp_path / "mip.ome.zarr"), "-l", str(tmp_path / "kept.ome.zarr"), "-c", "0",
              "-z", str(tmp_path / "clean.ome.zarr")])
    clean = mm.ZarrManager(str(tmp_path / "clean.ome.zarr"), mode="r")
    assert clean.metadata["axes"] == "tcyx" and clean.metadata["channel_names"][-1] == "DAPI_clean"
    with pytest.raises(FileExistsError):  # outputs are not replaced without --overwrite
        cli.main(["project", "-i", str(img), "-z", str(tmp_path / "mip.ome.zarr")])


def test_fuse_labels_offsets_from_the_tiles_csv(tmp_path):
    folder = tmp_path / "tiles"
    folder.mkdir()
    shape = (4, 16, 24)
    a, b = np.zeros(shape, np.uint16), np.zeros(shape, np.uint16)
    a[..., 0:10], a[..., 12:24] = 1, 2
    b[..., 0:8], b[..., 10:20] = 1, 2
    for name, data, x0 in (("img__tile_000001_labels.ome.zarr", a, 0.0), ("img__tile_000002_labels.ome.zarr", b, 16.0)):
        md = {"axes": "zyx", "scales": [(1.0, 1.0, 1.0)], "data_type": "label", "translations": {"z": 0.0, "y": 0.0, "x": x0}}
        mm.ArrayManager(data, md).to_zarr(str(folder / name), progress=False)
    pd.DataFrame({"dataset_id": ["img__tile_000001", "img__tile_000002"], "tile_index": [1, 2],
                  "segmented_tile_path": [f"/work/x/{p.name}" for p in sorted(folder.iterdir())]}
                 ).to_csv(tmp_path / "tiles.csv", index=False)
    (tmp_path / "mapping.json").write_text(json.dumps({"2001": 1002}))
    out = tmp_path / "merged.ome.zarr"
    cli.main(["fuse-labels", "-i", str(folder), "-z", str(out), "--tiles_csv", str(tmp_path / "tiles.csv"),
              "--label_offset_step", "1000", "-lm", str(tmp_path / "mapping.json"), "-nl", "1"])
    merged = np.asarray(mm.ZarrManager(str(out), mode="r").data[0])
    assert set(np.unique(merged)) == {0, 1001, 1002, 2002}
    assert (tmp_path / "merged.label_offsets.csv").exists()
    with pytest.raises(SystemExit):  # the step goes with the tiles CSV
        cli.main(["fuse-labels", "-i", str(folder), "-z", str(out), "--tiles_csv", str(tmp_path / "tiles.csv")])


def test_limits_text_round_trip_and_mask():
    limits = {"solidity": (0.8, None), "area": (None, 100.0), "ignored": (None, None)}
    text = format_limits(limits)
    assert text == "solidity:0.8:;area::100"
    assert parse_limits(text) == {"solidity": (0.8, None), "area": (None, 100.0)}
    table = pd.DataFrame({"area": [50, 150, 80], "solidity": [0.9, 0.95, np.nan]})
    assert limits_mask(table, parse_limits(text)).tolist() == [True, False, False]  # a missing value is out
    assert limits_mask(table, {}).all()


def test_otsu_thresholds_are_what_threshold_labels_uses(tmp_path):
    image = _image(tmp_path / "img.ome.zarr", axes="tczyx", shape=(2, 2, 8, 64, 96))
    values = otsu_thresholds(image, "DAPI", level=1)
    assert len(values) == 2 and all(100 <= v < 1000 for v in values)  # background 100, cubes 1000
    high = threshold_labels(image, "DAPI", level=1, factor=1001 / values[0], levels="from_level")
    assert not np.asarray(high.data[0]).any()  # above the brightest voxel: nothing left


def test_a_single_timepoint_on_the_labels_alone_counts_as_none(tmp_path):
    image = _image(tmp_path / "img.ome.zarr")  # czyx
    labels_am = threshold_labels(image, "DAPI")
    lab = labels_am.data[0][None]  # tzyx with t = 1, as labels written from tczyx metadata
    src = labels_am.metadata
    md = {"axes": "tzyx", "data_type": "label", "scales": [src["scales"][0]], "units": src["units"],
          "translations": [src["translations"][0]]}
    mm.ArrayManager([lab], md).to_zarr(str(tmp_path / "lab_t.ome.zarr"), drop_singleton=False, progress=False)
    labels = mm.ZarrManager(str(tmp_path / "lab_t.ome.zarr"), mode="r")
    table = measure_labels(image, labels)
    assert len(table) == 4 and "timepoint" not in table.columns
    filtered, kept = filter_labels(labels, table, {"area": (table["area"].min() + 1, None)})
    assert len(kept) == 3 and "timepoint" not in kept.columns
    assert set(np.unique(np.asarray(filtered.data[0]))) == {0, 1, 2, 3}


# ---- Otsu chunk by chunk, the threshold of the whole image on a region, the command line --------

@pytest.mark.parametrize("dtype", ["uint8", "uint16", "int16", "uint32", "float32", "float64"])
def test_otsu_value_is_scikit_image_s_chunk_by_chunk(dtype):
    from skimage.filters import threshold_otsu
    from zarrsmith.utils.labels import otsu_value

    rng = np.random.default_rng(0)
    values = np.concatenate([rng.normal(60, 10, 3000), rng.normal(180, 30, 1800)])
    if np.dtype(dtype).kind == "f":
        values = values / 255
    array = values.clip(0, 255 if dtype == "uint8" else None).astype(dtype).reshape(40, 120)
    assert otsu_value(da.from_array(array, chunks=(7, 33))) == float(threshold_otsu(array))
    assert otsu_value(np.full((3, 3), 5, dtype)) == 5.0  # a single value: itself


def test_cutoffs_and_a_region_thresholded_as_the_whole_image(tmp_path):
    from zarrsmith.utils.labels import threshold_cutoffs, threshold_region

    image = _image(tmp_path / "img.ome.zarr", axes="tczyx", shape=(2, 2, 8, 64, 96))
    otsu = otsu_thresholds(image, "DAPI", level=0)
    assert threshold_cutoffs(image, "DAPI", factor=2.0) == [2 * v for v in otsu]
    assert threshold_cutoffs(image, "DAPI", threshold=500) == [500.0, 500.0]  # one value for every timepoint
    assert threshold_cutoffs(image, "DAPI", threshold=[400, 600]) == [400.0, 600.0]
    with pytest.raises(ValueError, match="3 threshold values for 2"):
        threshold_cutoffs(image, "DAPI", threshold=[1, 2, 3])
    assert threshold_cutoffs(image, "DAPI", otsu_level=2) == otsu_thresholds(image, "DAPI", level=2)

    # a region holding the first cube (y 10:18, x 10:18) and part of none else
    labels, region, cutoffs = threshold_region(image, "DAPI", roi={"y": (5, 25), "x": (5, 25)})
    assert cutoffs == otsu and labels.shape == (2, 8, 20, 20) and labels.max() == 1
    assert region.bounds["y"] == (5, 25) and region.core_translation()["y"] == pytest.approx(5.0 + 5 * 0.5)
    # the same region in µm (from the image's translation y 5, x 3, 0.5 µm voxels)
    labels_um, region_um, _ = threshold_region(image, "DAPI", roi={"y": (7.5, 17.25), "x": (5.5, 15.25)},
                                               physical=True, cutoffs=cutoffs)
    assert region_um.bounds["y"] == (5, 25) and np.array_equal(labels_um, labels)
    # fractional voxel bounds are widened to whole voxels; Otsu values already computed are not computed again
    labels_frac, region_frac, _ = threshold_region(image, "DAPI", roi={"y": (5.4, 24.6), "x": (5, 25)},
                                                   cutoffs=threshold_cutoffs(None, None, otsu=otsu))
    assert region_frac.bounds["y"] == (5, 25) and np.array_equal(labels_frac, labels)


def test_roi_text_and_whole_voxels():
    from zarrsmith.cli.__arguments import parse_roi_spec
    from zarrsmith.utils.labels import format_roi
    from zarrsmith.utils.region import widen_to_voxels

    roi = {"z": (None, 40), "y": (0.5, 900.0), "x": (3, None)}
    assert format_roi(roi) == "z=:40;y=0.5:900;x=3:"
    assert parse_roi_spec(format_roi(roi)) == roi
    assert format_roi(None) == ""
    assert widen_to_voxels((0.5, 9.2)) == (0, 10) and widen_to_voxels((2.0, None)) == (2, None)


def test_threshold_command_line_otsu_level_region_dry_run_and_record(tmp_path, capsys):
    import zarr

    img = tmp_path / "img.ome.zarr"
    _image(img)
    cli.main(["threshold", "-i", str(img), "-z", str(tmp_path / "dry.ome.zarr"), "-c", "DAPI", "-lv", "1", "-dr"])
    assert "threshold (Otsu at level 1 x 1)" in capsys.readouterr().out
    assert not (tmp_path / "dry.ome.zarr").exists()

    cli.main(["threshold", "-i", str(img), "-z", str(tmp_path / "all.ome.zarr"), "-c", "DAPI", "--otsu_level", "2",
              "-fa", "1.1"])
    record = _threshold_record(str(tmp_path / "all.ome.zarr"))
    assert record["otsu_level"] == 2 and record["factor"] == 1.1 and record["objects"] == 4
    assert record["cutoffs"] == [1.1 * v for v in otsu_thresholds(mm.ZarrManager(str(img), mode="r"), "DAPI", level=2)]

    cli.main(["threshold", "-i", str(img), "-z", str(tmp_path / "roi.ome.zarr"), "-c", "DAPI",
              "-roi", "y=5:25.5;x=5:25", "--threshold", "500"])
    roi = mm.ZarrManager(str(tmp_path / "roi.ome.zarr"), mode="r")
    record = _threshold_record(str(tmp_path / "roi.ome.zarr"))
    assert record["method"] == "given" and record["roi"]["y"] == [5, 26] and record["objects"] == 1
    assert roi.data[0].shape == (8, 21, 20) and roi.metadata["translations"][0]["y"] == pytest.approx(7.5)
    assert len(roi.data) == 3  # the pyramid of the image from the level on

    with pytest.raises(SystemExit):  # the threshold itself takes no factor
        cli.main(["threshold", "-i", str(img), "-z", str(tmp_path / "x.ome.zarr"), "-c", "0", "--threshold", "5",
                  "-fa", "2"])


def _one_channel(path, tmp_path):
    """The DAPI channel of :func:`_image` alone, written as `zarrsmith convert` does by default: the channel
    axis of size 1 is dropped, so the image is ``zyx``."""
    two = _image(tmp_path / "two.ome.zarr")
    md = {k: v for k, v in two.metadata.items() if k not in ("channel_names", "channel_colors", "display_windows")}
    md.update(axes="zyx", size=[two.data[0].shape[1:]], chunksize=[(8, 16, 16)],
              scales=[two.metadata["scales"][0]], translations=[two.metadata["translations"][0]])
    m = mm.ArrayManager([da.asarray(two.data[0])[0]], md)
    m.build_pyramid(num_levels=3, downscale_factor=(1, 2, 2))
    m.to_zarr(str(path), progress=False)
    return mm.ZarrManager(str(path), mode="r")


def test_an_image_without_a_channel_axis_is_one_channel(tmp_path, capsys):
    import zarr

    from zarrsmith.utils.labels import threshold_region, threshold_to_zarr

    one = _one_channel(tmp_path / "one.ome.zarr", tmp_path)
    assert one.metadata["axes"] == "zyx"
    reference = threshold_labels(mm.ZarrManager(str(tmp_path / "two.ome.zarr"), mode="r"), "DAPI")
    for channel in (None, 0, "0"):  # nothing to choose: no channel, or its only index
        labels = threshold_labels(one, channel)
        assert labels.metadata["axes"] == "zyx" and len(labels.data) == 3
        assert np.array_equal(np.asarray(labels.data[0]), np.asarray(reference.data[0]))
    with pytest.raises(ValueError, match="out of range"):
        threshold_labels(one, 1)
    region_labels, region, _ = threshold_region(one, None, roi={"y": (5, 25), "x": (5, 25)})
    assert region_labels.shape == (8, 20, 20) and region_labels.max() == 1
    assert threshold_to_zarr(one, None, tmp_path / "rec.ome.zarr")["channel"] == "0"

    # the command line: no -c needed; a several-channel image asks for one, in one line
    cli.main(["threshold", "-i", str(tmp_path / "one.ome.zarr"), "-z", str(tmp_path / "cli.ome.zarr")])
    assert _threshold_record(str(tmp_path / "cli.ome.zarr"))["objects"] == 4
    with pytest.raises(SystemExit, match="has 2 channels: choose one"):
        cli.main(["threshold", "-i", str(tmp_path / "two.ome.zarr"), "-z", str(tmp_path / "x.ome.zarr"), "-dr"])

    # measure: the image is one channel; mask: the masked channel is added next to it, on a new channel axis
    nuclei = mm.ZarrManager(str(tmp_path / "cli.ome.zarr"), mode="r")
    table = measure_labels(one, nuclei)
    assert len(table) == 4 and "mean_intensity_ch0" in "".join(table.columns)
    masked = mask_channel(one, nuclei, None)
    assert masked.metadata["axes"] == "czyx" and masked.data[0].shape == (2, 8, 64, 96)
    assert np.array_equal(np.asarray(masked.data[0][0]), np.asarray(one.data[0]))
    assert int(np.asarray(masked.data[0][1]).max()) == 1000 and int(np.asarray(masked.data[0][1]).min()) == 0
