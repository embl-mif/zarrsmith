"""The Object Mask widget: the mask found automatically, the tiles it keeps, the mask written and the commands."""
from __future__ import annotations

import os
import time

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("qtpy")
pytest.importorskip("napari")

from qtpy.QtCore import Qt
from qtpy.QtWidgets import QApplication

from tests.test_object_mask import _field, _object_labels
from zarrsmith.napari import _object_mask_widget as ow
from zarrsmith.utils.masks import object_mask


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def _wait(app, done, seconds=20):
    for _ in range(int(seconds / 0.01)):
        if done():
            return
        app.processEvents()
        time.sleep(0.01)
    raise AssertionError("timed out")


def test_helpers(tmp_path):
    image = _field(tmp_path / "field.ome.zarr")
    mask = object_mask(image)
    plans, total = ow.plan_with_objects(image, mask, 0, 128, 16)
    assert total == 25 and len(plans) == 1 and len(plans[0].tiles) == 3
    rectangles = ow.tile_rectangles(image, plans)
    first = plans[0].tiles[0].bounds
    assert np.allclose(rectangles[0], [[(first["y"][0] - 0.5) * 0.5, (first["x"][0] - 0.5) * 0.5],
                                       [(first["y"][1] - 0.5) * 0.5, (first["x"][1] - 0.5) * 0.5]])
    mask_cmd, tiles_cmd = ow.mask_commands("in.ome.zarr", "/out dir/m.ome.zarr", channels=["GFP"], min_contrast=3)
    assert mask_cmd == "zarrsmith object-mask -i in.ome.zarr -z '/out dir/m.ome.zarr' -ch GFP --min_contrast 3"
    assert tiles_cmd.endswith("-ts 'y=1024;x=1024' -ov 0 --objects '/out dir/m.ome.zarr'")
    mask_cmd, tiles_cmd = ow.mask_commands("in.ome.zarr", "", given_mask="mask.ome.zarr", per_object=True)
    assert mask_cmd == "" and tiles_cmd.endswith("--objects mask.ome.zarr --per_object")


@pytest.mark.slow
def test_widget_finds_the_objects_shows_the_tiles_and_writes_the_mask(app, tmp_path):
    from napari.components import ViewerModel

    from zarrsmith.utils.provenance import steps_of

    image = _field(tmp_path / "field.ome.zarr")
    viewer = ViewerModel()
    panel = ow.ObjectMaskPanel(viewer)
    panel.tile_size.setValue(128)
    panel.overlap.setValue(16)
    panel.image_field.value = image.path  # opens it, finds the objects, shows the mask and the tiles
    _wait(app, lambda: panel.mask is not None and panel._finder is None and panel.tiles_layer is not None)
    assert [layer.name for layer in viewer.layers] == ["field: BF", "field: GFP", ow.MASK_LAYER, ow.TILES_LAYER]
    assert panel.level.value() == 2 and panel.mask_layer.data.shape == (3, 128, 128)
    assert "t=2: empty" in panel.mask_info.text()
    assert panel.tiles_info.text().startswith("3 of 25 tiles would run")
    assert len(panel.tiles_layer.data) == 3

    # a channel left out finds the objects again, from the other one
    panel.channels.item(0).setCheckState(Qt.CheckState.Unchecked)
    _wait(app, lambda: panel._finder is None and "-ch GFP" in panel.mask_command.text()
          and panel.mask is not None and panel.mask.method[0] == "otsu")
    panel.tile_size.setValue(1024)  # one tile: the box around the objects
    assert panel.tiles_info.text().startswith("1 of 1 tiles would run")

    out = tmp_path / "objects.ome.zarr"
    panel.output.value = out
    panel.write()
    _wait(app, lambda: panel._writer is None and "Wrote" in panel.mask_info.text())
    step = steps_of(str(out))[-1]
    assert step["name"] == "Object mask" and step["software"]["entry_point"] == "napari: Object Mask"
    assert step["parameters"]["channels"] == [1]


@pytest.mark.slow
def test_widget_with_a_mask_made_elsewhere_and_tiles_per_object(app, tmp_path):
    from napari.components import ViewerModel

    image = _field(tmp_path / "field.ome.zarr")
    _object_labels(tmp_path / "objects.ome.zarr")
    panel = ow.ObjectMaskPanel(ViewerModel())
    panel.tile_size.setValue(64)
    panel.overlap.setValue(16)
    panel.image_field.value = image.path
    _wait(app, lambda: panel.mask is not None and panel._finder is None)
    panel.given_field.value = tmp_path / "objects.ome.zarr"
    _wait(app, lambda: panel._finder is None and panel.mask is not None and panel.mask.labels is not None)
    assert "3 object id(s)" in panel.mask_info.text()
    panel.per_object.setChecked(True)
    assert "in 2 box(es)" in panel.tiles_info.text()
    assert panel.mask_command.text() == "" and panel.tiles_command.text().endswith("--per_object")
