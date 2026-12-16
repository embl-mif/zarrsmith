"""Helpers that ZarrSmith offers to scripts built on it (e.g. the nf-modules scripts): resizing
between pyramid levels, a max-projected plane, spatial units, list and boolean options."""
import numpy as np
import pytest

import zarrsmith.microscope_manager as mm
from zarrsmith.utils.axes import max_plane, spatial_units
from zarrsmith.utils.labels import label_plane
from zarrsmith.utils.options import parse_bool, parse_list
from zarrsmith.utils.resize import resize_linear, resize_nearest


def test_resize_nearest_samples_voxel_centres_and_keeps_t():
    labels = np.arange(2 * 4 * 6).reshape(2, 4, 6)
    small = resize_nearest(labels, (2, 2, 3), "tyx")
    assert (small == labels[:, 1::2, 1::2]).all()
    assert resize_nearest(labels, labels.shape, "tyx") is labels
    assert (resize_nearest(small, (2, 4, 6), "tyx")[:, ::2, ::2] == small).all()
    with pytest.raises(ValueError, match="timepoints"):
        resize_nearest(labels, (3, 2, 3), "tyx")


def test_resize_linear_is_float32_per_timepoint():
    image = np.stack([np.zeros((4, 4)), np.full((4, 4), 10.0)])
    out = resize_linear(image, (2, 8, 8), "tyx")
    assert out.dtype == np.float32 and out.shape == (2, 8, 8)
    assert np.allclose(out[0], 0) and np.allclose(out[1], 10)
    assert resize_linear(image, image.shape, "tyx").dtype == np.float32


def test_max_plane_reads_one_timepoint_and_keeps_the_input():
    data = np.arange(2 * 3 * 4 * 5 * 6).reshape(2, 3, 4, 5, 6)
    before = data.copy()
    plane = max_plane(data, "tczyx", 1)
    assert plane.shape == (3, 5, 6) and (plane == data[1].max(axis=1)).all()
    assert (data == before).all()  # the maximum is not taken in place in the caller's array
    labels = data[0, 0]  # zyx, no channel
    assert max_plane(labels, "zyx").shape == (1, 5, 6)
    assert (max_plane(data, "tczyx", 0, step=2) == data[0].max(axis=1)[:, ::2, ::2]).all()


def test_spatial_units():
    assert spatial_units({"axes": "tczyx", "units": ["micrometer"] * 3}) == {
        "z": "micrometer", "y": "micrometer", "x": "micrometer"}
    assert spatial_units({"axes": "cyx"}) == {}
    assert spatial_units({"axes": "tczyx", "units": ["nm", "um"]}, "cyx") == {"y": "nm", "x": "um"}


def test_parse_list_and_bool():
    assert parse_list("a; b,c  d") == ["a", "b", "c", "d"]
    assert parse_list(None) == [] and parse_list("  ") == []
    assert parse_bool("Yes") is True and parse_bool(False) is False



def test_label_plane_refuses_intensity_and_multichannel_images():
    labels = np.zeros((2, 3, 8, 8), np.uint32)
    labels[1, 1, 2:4, 2:4] = 5
    lab = mm.ArrayManager(labels, {"axes": "tzyx", "scales": [(1.0, 1.0, 1.0)], "data_type": "label"})
    plane = label_plane(lab, 0, 1)
    assert plane.shape == (8, 8) and plane[2, 2] == 5 and plane.max() == 5
    img = mm.ArrayManager(labels.astype(np.uint16), {"axes": "tzyx", "scales": [(1.0, 1.0, 1.0)]})
    with pytest.raises(ValueError, match="not a label image"):
        label_plane(img, name="--labels")
    two = mm.ArrayManager(np.zeros((2, 8, 8), np.uint32), {"axes": "cyx", "scales": [(1.0, 1.0)], "data_type": "label"})
    with pytest.raises(ValueError, match="2 channels"):
        label_plane(two)
