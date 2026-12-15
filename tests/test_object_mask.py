"""Object masks (``zarrsmith object-mask``) and tiling only where the objects are (``plan-tiles --objects``)."""
from __future__ import annotations

import dask.array as da
import numpy as np
import pandas as pd
import pytest

import zarrsmith.microscope_manager as mm
from zarrsmith.cli import zarrsmith as cli
from zarrsmith.utils.masks import ObjectMask, frame_mask, mask_level, object_mask, read_object_mask
from zarrsmith.utils.tiling import plan_tiles

RNG = np.random.default_rng(0)
CELLS = ((60, 60), (90, 140), (150, 80), (170, 170))  # level-0 centres, all in the top-left quarter


def _noise(shape, mean=100.0, sd=10.0):
    return RNG.normal(mean, sd, shape)


def _disc(frame, y, x, radius, value):
    yy, xx = np.ogrid[:frame.shape[0], :frame.shape[1]]
    frame[(yy - y) ** 2 + (xx - x) ** 2 < radius ** 2] += value


def _field(path, *, timepoints=3, cells_at=(0, 1), size=512, levels=3, dim_channel_only=False):
    """A tcyx field: noise everywhere, cells in the top-left quarter at ``cells_at`` (the other timepoints are
    empty), in channel 0 (bright) and 1 (dim), or only in a dim channel 1 next to a bright flat channel 0."""
    data = np.stack([np.stack([_noise((size, size), 2000 if c == 0 else 100) for c in range(2)])
                     for _ in range(timepoints)])
    for t in cells_at:
        for y, x in CELLS:
            if not dim_channel_only:
                _disc(data[t, 0], y, x, 10, 600)
            _disc(data[t, 1], y, x, 10, 60)
    data = np.clip(data, 0, 65535).astype(np.uint16)
    md = {"axes": "tcyx", "size": [data.shape], "chunksize": [(1, 1, 128, 128)], "dtype": "uint16",
          "data_type": "intensity", "scales": [(0.5, 0.5)], "units": ("micrometer",) * 2,
          "channel_names": ["BF", "GFP"]}
    m = mm.ArrayManager([da.from_array(data)], md)
    m.build_pyramid(num_levels=levels, downscale_factor=(2, 2))
    m.to_zarr(str(path), drop_singleton=False, progress=False)
    return mm.ZarrManager(str(path), mode="r")


def test_noise_alone_has_no_objects_and_a_few_cells_are_found():
    assert frame_mask([_noise((160, 160))])[3] == "empty"
    sparse = _noise((160, 160))
    _disc(sparse, 40, 40, 3, 40)  # one small cell: too few voxels for Otsu
    mask, _, _, how = frame_mask([sparse])
    assert how == "outliers" and mask[40, 40] and not mask[120, 120]
    crowded = _noise((160, 160))
    for y, x in ((30, 30), (30, 120), (120, 40), (100, 100)):
        _disc(crowded, y, x, 10, 40)
    mask, _, contrast, how = frame_mask([crowded])
    assert how == "otsu" and contrast > 4 and mask[30, 30] and not mask[80, 5]


def test_object_mask_per_timepoint_on_a_coarse_level(tmp_path):
    image = _field(tmp_path / "field.ome.zarr")
    assert mask_level(image) == 2  # 128 x 128, the coarsest with at least 128 voxels along y and x
    mask = object_mask(image)
    assert mask.level == 2 and mask.axes == "tyx" and mask.mask.shape == (3, 128, 128)
    assert mask.method[:2] == ["otsu", "otsu"] and mask.method[2] == "empty"
    for y, x in CELLS:
        assert mask.mask[0, y // 4, x // 4] and mask.mask[1, y // 4, x // 4]
    assert not mask.mask[2].any() and not mask.mask[:, 64:, :].any() and not mask.mask[:, :, 64:].any()
    box = mask.box({"t": 3, "y": 512, "x": 512})
    assert box["y"][0] <= 50 and box["y"][1] >= 180 and box["y"][1] <= 256 and box["x"][1] <= 256
    assert mask.timepoints_in({"y": (0, 128), "x": (0, 128)}, {"t": 3, "y": 512, "x": 512}) == [0, 1]
    assert mask.timepoints_in({"y": (300, 512)}, {"t": 3, "y": 512, "x": 512}) == []


def test_channels_count_alike_whatever_their_brightness(tmp_path):
    image = _field(tmp_path / "dim.ome.zarr", timepoints=1, cells_at=(0,), dim_channel_only=True)
    mask = object_mask(image)
    assert mask.method == ["otsu"]
    assert all(mask.mask[0, y // 4, x // 4] for y, x in CELLS)


def test_plan_tiles_keeps_only_the_tiles_with_objects(tmp_path):
    image = _field(tmp_path / "field.ome.zarr")
    mask = object_mask(image)
    full = image.plan_tiles(0, tile_size=64, overlap=8)
    plan = image.plan_tiles(0, tile_size=64, overlap=8, objects=mask)
    box = mask.box(plan.shape)
    assert plan.roi == {"y": box["y"], "x": box["x"]}
    assert 0 < len(plan.tiles) < len(full.tiles)
    assert len(plan.tiles) + plan.empty_tiles == plan.counts["y"] * plan.counts["x"]
    for tile in plan.tiles:  # every tile kept has objects, at the timepoints listed
        assert plan.object_timepoints[tile.index] and set(plan.object_timepoints[tile.index]) <= {0, 1}
        assert mask.timepoints_in(plan.core(tile), plan.shape)
    assert image.plan_tiles(0, tile_size=64, overlap=8, objects="auto").tiles == plan.tiles


def test_tiles_csv_without_the_empty_tiles(tmp_path):
    image = _field(tmp_path / "field.ome.zarr")
    path = tmp_path / "objects.ome.zarr"
    assert cli.main(["object-mask", "-i", str(image.path), "-z", str(path)]) in (None, 0)
    from zarrsmith.utils.provenance import steps_of

    step = steps_of(path)[-1]
    assert step["name"] == "Object mask" and step["parameters"]["result"]["method"] == ["otsu", "otsu", "empty"]
    written = read_object_mask(path)
    assert np.array_equal(written.mask, object_mask(image).mask)

    for objects, name in ((str(path), "from_mask.csv"), ("auto", "auto.csv")):
        assert cli.main(["plan-tiles", "-i", str(image.path), "-oc", str(tmp_path / name), "-ts", "64", "-ov", "8",
                         "--objects", objects]) in (None, 0)
    table = pd.read_csv(tmp_path / "from_mask.csv", dtype=str, keep_default_na=False)
    assert table.equals(pd.read_csv(tmp_path / "auto.csv", dtype=str, keep_default_na=False))
    listed = set(table["dataset_id"])
    for column in ("right_dataset_id", "bottom_dataset_id"):  # a neighbour left out is blank
        assert set(table[column]) - {""} <= listed
    assert set(table["object_timepoints"]) <= {"0", "1", "0 1"} and "" not in set(table["object_timepoints"])


def test_an_image_without_objects_gives_no_tiles(tmp_path):
    image = _field(tmp_path / "empty.ome.zarr", timepoints=2, cells_at=())
    csv = tmp_path / "tiles.csv"
    assert cli.main(["plan-tiles", "-i", str(image.path), "-oc", str(csv), "-ts", "64", "--objects", "auto"]) in (
        None, 0)
    table = pd.read_csv(csv)
    assert len(table) == 0 and "object_timepoints" in table.columns


def test_a_mask_of_another_image_is_refused():
    mask = ObjectMask(np.ones((4, 4), bool), "yx")
    with pytest.raises(ValueError, match="spatial axes"):
        plan_tiles({"z": 8, "y": 16, "x": 16}, tile_size=8, objects=mask)
    with pytest.raises(ValueError, match="timepoint"):
        plan_tiles({"t": 3, "y": 16, "x": 16}, tile_size=8, objects=mask)
    plan = plan_tiles({"y": 16, "x": 16}, tile_size=8, objects=mask)
    assert len(plan.tiles) == 4 and plan.object_timepoints == {1: [0], 2: [0], 3: [0], 4: [0]}


# ---------------------------------------------------------------------------
# masks made with other tools, and tiles per object
# ---------------------------------------------------------------------------

OBJECTS = {5: (20, 30, 70, 80), 9: (300, 300, 380, 360), 12: (390, 370, 460, 470)}  # id: y0, x0, y1, x1


def _object_labels(path, *, timepoints=3, scale=0.5, levels=3):
    """A label OME-Zarr of the field (tyx, level 0 at the image's voxel size): three objects, 9 and 12 close."""
    ids = np.zeros((timepoints, 512, 512), np.uint16)
    for k, (y0, x0, y1, x1) in OBJECTS.items():
        ids[:, y0:y1, x0:x1] = k
    md = {"axes": "tyx", "size": [ids.shape], "chunksize": [(1, 128, 128)], "dtype": "uint16",
          "data_type": "label", "scales": [(scale, scale)], "units": ("micrometer",) * 2}
    m = mm.ArrayManager([da.from_array(ids)], md)
    m.build_pyramid(num_levels=levels, downscale_factor=(2, 2))
    m.to_zarr(str(path), drop_singleton=False, progress=False)
    return ids


def test_a_label_image_from_another_tool_is_read_at_a_coarse_level(tmp_path):
    image = _field(tmp_path / "field.ome.zarr")
    _object_labels(tmp_path / "objects.ome.zarr")
    mask = read_object_mask(tmp_path / "objects.ome.zarr", image=image, margin=0)
    assert mask.level == 2 and mask.mask.shape == (3, 128, 128)  # the coarsest with 128 voxels along y and x
    assert set(np.unique(mask.labels)) == {0, 5, 9, 12} and np.array_equal(mask.mask, mask.labels > 0)
    widened = read_object_mask(tmp_path / "objects.ome.zarr", image=image, margin=2)
    assert widened.mask.sum() > mask.mask.sum() and np.array_equal(widened.labels, mask.labels)
    assert np.array_equal(widened.mask[0], widened.mask[2])  # each timepoint widened on its own, alike

    # the mask of a tile at level 0: the object 5, at the voxels of level 0
    region = mask.region({"y": (0, 100), "x": (0, 100)}, {"t": 3, "y": 512, "x": 512})
    assert region.shape == (3, 100, 100) and region[0, 40, 50] and not region[0, 90, 90]


def test_a_mask_that_does_not_cover_the_image_is_refused(tmp_path):
    image = _field(tmp_path / "field.ome.zarr")
    _object_labels(tmp_path / "other.ome.zarr", scale=1.0)  # twice as large in physical units
    with pytest.raises(ValueError, match="spans"):
        read_object_mask(tmp_path / "other.ome.zarr", image=image)


def test_a_tiff_mask(tmp_path):
    import tifffile

    image = _field(tmp_path / "field.ome.zarr")
    ids = _object_labels(tmp_path / "objects.ome.zarr")
    tifffile.imwrite(tmp_path / "objects.tif", ids)
    mask = read_object_mask(tmp_path / "objects.tif", image=image, margin=0)
    assert mask.axes == "tyx" and mask.mask.shape == (3, 512, 512) and np.array_equal(mask.labels, ids)
    tifffile.imwrite(tmp_path / "flat.tif", ids[0])
    with pytest.raises(ValueError, match="dimension"):
        read_object_mask(tmp_path / "flat.tif", image=image)


def test_tiles_per_object(tmp_path):
    image = _field(tmp_path / "field.ome.zarr")
    _object_labels(tmp_path / "objects.ome.zarr")
    mask = read_object_mask(tmp_path / "objects.ome.zarr", image=image)
    boxes = mask.object_boxes({"t": 3, "y": 512, "x": 512}, gap=16)
    assert [ids for ids, _ in boxes] == [[5], [9, 12]]  # 9 and 12 are closer than the gap
    plans = image.plan_tiles(0, tile_size=64, overlap=16, objects=mask, per_object=True)
    assert [p.object_ids for p in plans] == [[5], [9, 12]]
    indices = [t.index for p in plans for t in p.tiles]
    assert indices == sorted(set(indices)) and indices[0] == 1
    whole = image.plan_tiles(0, tile_size=64, overlap=16, objects=mask)
    assert sum(len(p.tiles) for p in plans) < len(whole.tiles)  # the background between them is not tiled

    csv = tmp_path / "tiles.csv"
    assert cli.main(["plan-tiles", "-i", str(image.path), "-oc", str(csv), "-ts", "64", "-ov", "16",
                     "--objects", str(tmp_path / "objects.ome.zarr"), "--per_object"]) in (None, 0)
    table = pd.read_csv(csv, dtype=str, keep_default_na=False)
    assert set(table["object_ids"]) == {"5", "9 12"} and table["tile_index"].is_unique
    for column in ("right_dataset_id", "bottom_dataset_id"):  # neighbours only within a box
        for row in table.itertuples():
            other = table[table["dataset_id"] == getattr(row, column)]
            assert getattr(row, column) == "" or other["object_ids"].iloc[0] == row.object_ids
    with pytest.raises(SystemExit):
        cli.main(["plan-tiles", "-i", str(image.path), "-oc", str(csv), "-ts", "64", "--per_object"])
