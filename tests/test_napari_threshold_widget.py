from __future__ import annotations

import os
import time

import dask.array as da
import numpy as np
import pytest
import zarr

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("qtpy")
pytest.importorskip("napari")

from qtpy.QtWidgets import QApplication

import zarrsmith.microscope_manager as mm
from zarrsmith.napari import _threshold_widget as tw
from zarrsmith.utils.labels import otsu_thresholds

#: Bright cubes in channel DAPI: (y, x) of the corner, width (y and x), at level 0.
CUBES = ((10, 10, 8), (30, 60, 12), (50, 20, 8), (40, 80, 16))


def _threshold_record(path):
    """What threshold did: the result of the image's last provenance step."""
    from zarrsmith.utils.provenance import steps_of

    step = steps_of(path)[-1]
    assert step["name"] == "Threshold"
    return step["parameters"]["result"]


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def image_path(tmp_path):
    """Two channels, three levels, four bright cubes in channel DAPI, placed at a translation."""
    data = np.full((2, 8, 64, 96), 100, np.uint16)
    for y, x, w in CUBES:
        data[0, 2:6, y:y + w, x:x + w] = 1000
    md = {"axes": "czyx", "scales": [(2.0, 0.5, 0.5)], "units": ("micrometer",) * 3,
          "translations": [{"z": 10.0, "y": 5.0, "x": 3.0}], "channel_names": ["DAPI", "GFP"],
          "channel_colors": ["0000FF", "00FF00"], "data_type": "intensity"}
    m = mm.ArrayManager([da.from_array(data, chunks=(1, 8, 32, 32))], md)
    m.build_pyramid(num_levels=3, downscale_factor=(1, 2, 2))
    path = tmp_path / "img.ome.zarr"
    m.to_zarr(str(path), progress=False)
    return path


def _wait(app, done, seconds=20):
    for _ in range(int(seconds / 0.01)):
        if done():
            return
        app.processEvents()
        time.sleep(0.01)
    raise AssertionError("timed out")


def test_helpers(image_path):
    image, limits = tw.open_image(image_path)
    assert len(limits) == 2
    assert tw.coarse_level(image) == 0 and tw.coarse_level(image, max_voxels=8 * 32 * 48) == 1
    assert tw.coarse_level(image, max_voxels=1) == 2  # never fits: the coarsest

    # the mask: lazy, on every level, from the threshold of the whole image
    cutoffs = otsu_thresholds(image, "DAPI", level=0)
    masks = tw.mask_levels(image, "DAPI", cutoffs)
    assert [m.shape for m in masks] == [(8, 64, 96), (8, 32, 48), (8, 16, 24)]
    assert isinstance(masks[0], da.Array) and int(masks[0].sum().compute()) == 4 * sum(w * w for *_, w in CUBES)

    # the region of a view: centred on cube 2 (level 0 voxels y 30:42, x 60:72), 6 x 8 µm wide
    center = ((30 + 6) * 0.5, (60 + 6) * 0.5)  # world = voxel x scale (the image layers show level 0 at 0)
    roi = tw.view_roi(image, 0, center, (6.0, 8.0))
    assert roi == {"y": (30, 43), "x": (58, 75)}
    assert tw.roi_voxels(image, 0, roi) == 8 * 13 * 17
    level1 = tw.view_roi(image, 1, center, (6.0, 8.0))
    assert level1 == {"y": (15, 22), "x": (29, 38)}  # the same place at level 1 (its voxels start 0.25 µm on)
    assert tw.view_roi(image, 0, (-100, -100), (6.0, 8.0)) is None  # off the image

    labels, start, n = tw.label_view(image, "DAPI", 0, roi, cutoffs)
    assert n == 1 and start == {"z": 0, "y": 30, "x": 58} and labels.shape == (8, 13, 17)

    command = tw.threshold_command(image_path, "/out dir/lab.ome.zarr", "DAPI", 0, 1.25, otsu_level=2, roi=roi)
    assert command.endswith("-z '/out dir/lab.ome.zarr' -c DAPI -lv 0 --otsu_level 2 -fa 1.25 -roi 'y=30:43;x=58:75'")
    assert "--otsu_level" not in tw.threshold_command(image_path, "", "DAPI", 1, 1.0, otsu_level=1)


@pytest.mark.slow
def test_widget_mask_view_labels_and_writing(app, image_path, tmp_path):
    from napari.components import ViewerModel

    viewer = ViewerModel()
    panel = tw.ThresholdPreview(viewer)
    panel.image_field.value = image_path  # opens it, computes the Otsu value, shows the mask, labels the view
    _wait(app, lambda: panel.mask_layer is not None and panel.view_layer is not None and panel._labeller is None)
    names = [layer.name for layer in viewer.layers]
    assert names == ["img: DAPI", "img: GFP", tw.MASK_LAYER, tw.VIEW_LAYER]
    assert panel.mask_layer.multiscale and len(panel.mask_layer.data) == 3
    assert "Otsu at level 0" in panel.threshold_info.text()
    assert "4 objects in the view" in panel.view_info.text()  # the default view holds the whole image

    # the factor changes the mask at once (no new Otsu value) and the view again
    panel.factor.setValue(20.0)
    assert not np.asarray(panel.mask_layer.data[2]).any()  # 20 x Otsu: above every voxel
    _wait(app, lambda: "0 objects in the view" in panel.view_info.text() and panel._labeller is None)
    panel.factor.setValue(1.0)

    # zoom in on cube 2: only it is labelled, placed where it is
    viewer.camera.center = (0.0, 18.0, 33.0)
    viewer.camera.zoom = 120.0
    _wait(app, lambda: "1 objects in the view" in panel.view_info.text() and panel._labeller is None)
    assert panel.view_layer.data.max() == 1
    assert list(panel.view_layer.translate)[-2:] == pytest.approx([panel._view_roi["y"][0] * 0.5,
                                                                    panel._view_roi["x"][0] * 0.5])

    # the command for the view, then the view and the whole image written as zarrsmith threshold does
    panel.for_view.setChecked(True)
    assert "-roi 'y=" in panel.command.text()
    out_view, out_all = tmp_path / "view.ome.zarr", tmp_path / "all.ome.zarr"
    panel.output.value = out_view
    panel.write(view=True)
    _wait(app, lambda: panel._writer is None)
    record = _threshold_record(str(out_view))
    assert record["objects"] == 1 and record["roi"]["y"] == list(panel._view_roi["y"])
    panel.output.value = out_all
    panel.write(view=False)
    _wait(app, lambda: panel._writer is None)
    labels = mm.ZarrManager(str(out_all), mode="r")
    assert len(labels.data) == 3 and set(np.unique(np.asarray(labels.data[0]))) == {0, 1, 2, 3, 4}
    assert _threshold_record(str(out_all))["otsu_level"] == 0


def test_an_image_without_a_channel_axis(tmp_path):
    """One channel and no channel axis (as `zarrsmith convert` writes by default): the mask, the labels of
    the view and the command work, and the command has no -c."""
    data = np.full((8, 64, 96), 100, np.uint16)
    for y, x, w in CUBES:
        data[2:6, y:y + w, x:x + w] = 1000
    md = {"axes": "zyx", "scales": [(2.0, 0.5, 0.5)], "units": ("micrometer",) * 3, "data_type": "intensity"}
    m = mm.ArrayManager([da.from_array(data, chunks=(8, 32, 32))], md)
    m.build_pyramid(num_levels=2, downscale_factor=(1, 2, 2))
    path = tmp_path / "one.ome.zarr"
    m.to_zarr(str(path), progress=False)

    image, _ = tw.open_image(path)
    cutoffs = otsu_thresholds(image, None, level=0)
    masks = tw.mask_levels(image, 0, cutoffs)
    assert [mk.shape for mk in masks] == [(8, 64, 96), (8, 32, 48)]
    labels, _, n = tw.label_view(image, 0, 0, {"y": (0, 64), "x": (0, 96)}, cutoffs)
    assert n == 4 and labels.shape == (8, 64, 96)
    command = tw.threshold_command(path, "out.ome.zarr", None, 0, 1.0)
    assert " -c " not in command and command.endswith("-lv 0 -fa 1")
