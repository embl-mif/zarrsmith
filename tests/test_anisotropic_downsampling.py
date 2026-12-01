import dask.array as da
import numpy as np
import pytest

from zarrsmith.utils.pyramid import build_pyramid
from zarrsmith.utils.write_image_region import (
    _scale_index as _scale_image_index,
)


def test_anisotropic_build_pyramid_shapes_and_scales():
    data = da.ones((1, 1, 3, 8, 8), chunks=(1, 1, 3, 8, 8))
    metadata = {"scales": [(1.0, 1.0, 1.0)]}

    pyramid, metadata = build_pyramid(
        [data],
        metadata,
        num_levels=3,
        downscale_factor=(1, 2, 2),
    )

    assert [p.shape for p in pyramid] == [
        (1, 1, 3, 8, 8),
        (1, 1, 3, 4, 4),
        (1, 1, 3, 2, 2),
    ]

    assert metadata["scales"] == [
        (1.0, 1.0, 1.0),
        (1.0, 2.0, 2.0),
        (1.0, 4.0, 4.0),
    ]


def test_build_pyramid_keeps_chunk_size_level_independent():
    data = da.ones((1, 1, 3, 32, 32), chunks=(1, 1, 3, 8, 8))
    metadata = {"scales": [(1.0, 1.0, 1.0)]}

    pyramid, metadata = build_pyramid(
        [data],
        metadata,
        num_levels=3,
        downscale_factor=(1, 2, 2),
    )

    assert [p.shape for p in pyramid] == [
        (1, 1, 3, 32, 32),
        (1, 1, 3, 16, 16),
        (1, 1, 3, 8, 8),
    ]
    assert [p.chunksize for p in pyramid] == [
        (1, 1, 3, 8, 8),
        (1, 1, 3, 8, 8),
        (1, 1, 3, 8, 8),
    ]
    assert metadata["chunksize"] == [
        (1, 1, 3, 8, 8),
        (1, 1, 3, 8, 8),
        (1, 1, 3, 8, 8),
    ]


def test_scale_image_index_anisotropic():
    index = (
        0,
        0,
        slice(3, 4),
        slice(20, 40),
        slice(30, 50),
    )
    shape = (1, 1, 1, 10, 10)

    scaled = _scale_image_index(index, shape, (1, 2, 2))

    assert scaled == (
        0,
        0,
        slice(3, 4),
        slice(10, 20),
        slice(15, 25),
    )


def test_scale_label_index_anisotropic():
    index = (
        0,
        slice(3, 4),
        slice(20, 40),
        slice(30, 50),
    )
    shape = (1, 1, 10, 10)

    scaled = _scale_image_index(index, shape, (1, 2, 2), axes="tzyx")  # a label image: no c axis

    assert scaled == (
        0,
        slice(3, 4),
        slice(10, 20),
        slice(15, 25),
    )


def test_unmarked_labels_warn_but_are_not_changed(tmp_path):
    """An integer image of 32 bits or more that is not marked as labels warns when it is averaged
    or interpolated (it may be a segmentation from another tool), and is still processed as asked."""
    import warnings

    import zarrsmith.microscope_manager as mm
    from zarrsmith.utils.downsampling import UnmarkedLabelsWarning

    labels = np.zeros((4, 32, 32), np.uint32)
    labels[:, :16] = 7
    md = {"axes": "zyx", "scales": [(1.0, 1.0, 1.0)], "units": ("micrometer",) * 3}

    def pyramid(dtype, data_type, method=None):
        manager = mm.ArrayManager(labels.astype(dtype), {**md, "data_type": data_type})
        manager.build_pyramid(num_levels=2, downscale_factor=(1, 2, 2), method=method)
        return manager

    with pytest.warns(UnmarkedLabelsWarning, match="not marked as labels"):
        image = pyramid(np.uint32, "intensity")
    assert image.metadata["downsampling_method"] == "mean"  # warned, not switched
    with pytest.warns(UnmarkedLabelsWarning, match="interpolated"):
        image.resample_dataset(2.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UnmarkedLabelsWarning)
        pyramid(np.uint32, "label")                 # marked as labels
        pyramid(np.uint32, "intensity", "nearest")  # nothing averaged
        pyramid(np.uint16, "intensity")             # the usual camera images
        pyramid(np.float32, "intensity")
