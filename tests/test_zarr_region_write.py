# tests/test_zarr_region_write.py
from __future__ import annotations

import numpy as np
import pytest
import zarr

import zarrsmith.microscope_manager as mm


def test_write_image_region_and_reopen(tmp_path, image_pyramid, metadata):
    path = tmp_path / "image_region.zarr"

    writer = mm.ArrayManager(image_pyramid, metadata)
    writer.to_zarr(
        str(path),
        ngff_version="0.5",
        zarr_format=3,
        overwrite=True,
    )

    d = mm.ZarrManager(str(path), mode="a")

    patch = np.full((1, 1, 2, 4, 4), 999, dtype=np.uint16)
    d.write_image_region(
        patch,
        t=slice(0, 1),
        c=slice(0, 1),
        z=slice(1, 3),
        y=slice(4, 8),
        x=slice(5, 9),
        level=0,
    )

    reread = mm.ZarrManager(str(path), mode="r")
    block = reread.data[0][0:1, 0:1, 1:3, 4:8, 5:9].compute()
    assert np.all(block == 999)


def test_write_label_region_and_reopen(tmp_path, image_pyramid, label_pyramid, metadata):
    path = tmp_path / "label_region.zarr"

    writer = mm.ArrayManager(image_pyramid, metadata)
    
    writer.to_zarr(
        str(path),
        ngff_version="0.5",
        zarr_format=3,
        overwrite=True,
    )

    d = mm.ZarrManager(str(path), mode="a")
    d.create_empty_group("nuclei", metadata, is_label=True)

    patch = np.full((1, 2, 4, 4), 5, dtype=np.uint16)
    d.write_label_region(
        patch,
        t=slice(0, 1),
        z=slice(1, 3),
        y=slice(4, 8),
        x=slice(4, 8),
        level=0,
        group="labels/nuclei",
    )

    root = zarr.open_group(str(path), mode="r")
    arr = root["labels"]["nuclei"]["0"][0:1, 1:3, 4:8, 4:8]
    assert np.all(arr == 5)


@pytest.mark.parametrize("index", [
    (0, slice(None), slice(2, 5), slice(4, 100), slice(None)),
    (slice(0, 1), slice(1, 2), slice(None, 3), slice(-4, None), slice(0, 8, 2)),
    (slice(0, 1),),
])
def test_selection_shape_matches_reading(index):
    from zarrsmith.utils.write_image_region import _selection_shape

    arr = np.zeros((2, 3, 8, 16, 16))
    assert _selection_shape(index, arr.shape) == arr[index].shape


def test_selection_shape_of_a_list():
    from zarrsmith.utils.write_image_region import _selection_shape

    assert _selection_shape((slice(None), [1, 3]), (4, 8)) == (4, 2)


def test_region_write_does_not_read_the_region(tmp_path, image_pyramid, metadata, monkeypatch):
    path = tmp_path / "no_read.zarr"
    mm.ArrayManager(image_pyramid, metadata).to_zarr(str(path), ngff_version="0.5", zarr_format=3, overwrite=True)
    d = mm.ZarrManager(str(path), mode="a")

    def no_read(self, selection):
        raise AssertionError("the region was read before being written")

    monkeypatch.setattr(zarr.Array, "__getitem__", no_read)
    d.write_image_region(np.full((1, 1, 2, 4, 4), 7, dtype=np.uint16), t=slice(0, 1), c=slice(0, 1),
                         z=slice(0, 2), y=slice(0, 4), x=slice(0, 4), update_pyramid=False)
    monkeypatch.undo()
    assert np.all(mm.ZarrManager(str(path), mode="r").data[0][0, 0, 0:2, 0:4, 0:4].compute() == 7)


def test_region_write_refuses_data_that_does_not_fit(tmp_path, image_pyramid, metadata):
    path = tmp_path / "mismatch.zarr"
    mm.ArrayManager(image_pyramid, metadata).to_zarr(str(path), ngff_version="0.5", zarr_format=3, overwrite=True)
    d = mm.ZarrManager(str(path), mode="a")
    with pytest.raises(ValueError, match="Shape mismatch for level 0"):
        # 4 rows from row 14 of a 16-row image: only 2 fit
        d.write_image_region(np.ones((1, 1, 2, 4, 4), dtype=np.uint16), t=slice(0, 1), c=slice(0, 1),
                             z=slice(0, 2), y=slice(14, 18), x=slice(0, 4))
    with pytest.raises(ValueError, match="expects 5D data"):
        d.write_image_region(np.ones((2, 4, 4), dtype=np.uint16), z=slice(0, 2), y=slice(0, 4), x=slice(0, 4),
                             update_pyramid=False)
