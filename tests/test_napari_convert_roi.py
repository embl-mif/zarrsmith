"""The converter's ROI can be drawn, then dragged at its size, also on a resliced view; the batch CSV
field starts empty."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("qtpy")
pytest.importorskip("napari")

from napari.components import ViewerModel
from napari.layers.base._base_constants import ActionType
from qtpy.QtWidgets import QApplication

import zarrsmith.microscope_manager as mm
import zarrsmith.napari._convert_widget as convert_module
from zarrsmith.napari import _output_check
from zarrsmith.napari._convert_widget import _fit_span


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def loaded(app, monkeypatch, tmp_path):
    """The converter with a 64 x 80 (y, x) dataset loaded and shown."""
    monkeypatch.setattr(sys, "stdout", sys.stdout)
    monkeypatch.setattr(sys, "stderr", sys.stderr)
    viewer = ViewerModel()
    monkeypatch.setattr(convert_module, "current_viewer", lambda: viewer)
    dataset = mm.ArrayManager(np.zeros((2, 6, 64, 80), np.uint16), {"axes": "czyx", "scales": [(1.0, 1.0, 1.0)]})
    dataset.scenes = ["Position 1"]  # read as micro-reader reads a Viventis position: one scene of the file
    monkeypatch.setitem(convert_module.READERS, "micro-reader", lambda path, scene_index=0: dataset)
    dock = convert_module.convert_widget()
    dock.visualize_widget.file_format.value = "micro-reader"
    dock.visualize_widget.input_path.value = tmp_path
    dock.visualize_widget()  # "Visualize in napari"
    viewer.dims.set_current_step(viewer.dims.ndim - 3, Z)  # the ROI follows the plane shown
    yield viewer, dock, app
    dock.close()


Z = 3  # the plane shown


def _rect(y0, x0, y1, x1, z=Z):
    """A ROI on plane ``z`` (the ROI layer holds z, y, x)."""
    return np.array([[z, y0, x0], [z, y0, x1], [z, y1, x1], [z, y1, x0]], dtype=float)


def _draw(roi, rect):
    """What napari does when a rectangle is drawn: ``adding`` on press, ``added`` on release."""
    roi.add(rect, shape_type="rectangle", gui=True)
    roi.events.data(value=roi.data, action=ActionType.ADDED, data_indices=(-1,), vertex_indices=((),))


def _ranges(dock):
    return dock.convert_widget.y_range.value, dock.convert_widget.x_range.value


def test_fit_span_clips_a_drawn_roi_and_shifts_a_moved_one():
    assert _fit_span(-5.2, 20.4, 63) == (0, 20)
    assert _fit_span(50, 70, 63) == (50, 63)
    assert _fit_span(50, 70, 63, size=20) == (43, 63)  # moved past the edge: shifted back
    assert _fit_span(-4, 16, 63, size=20) == (0, 20)
    assert _fit_span(-4, 100, 63, size=104) == (0, 63)  # larger than the image: clipped


def test_a_drawn_roi_replaces_the_old_one_and_can_then_be_dragged(loaded):
    viewer, dock, app = loaded
    roi = viewer.layers["XY-ROI"]
    assert roi.mode == "add_rectangle"

    _draw(roi, _rect(10, 20, 30.4, 50.2))
    assert len(roi.data) == 1
    assert _ranges(dock) == ((10, 30), (20, 50))
    app.processEvents()
    assert roi.mode == "select" and roi.selected_data == {0}

    # Dragging moves the rectangle; it keeps its size, also when pushed past the edge.
    roi.data = [_rect(25.3, 40.3, 45.3, 70.3)]
    assert _ranges(dock) == ((25, 45), (40, 70))
    roi.data = [_rect(50, 70, 70, 100)]
    assert _ranges(dock) == ((43, 63), (49, 79))
    np.testing.assert_array_equal(roi.data[0], _rect(43, 49, 63, 79))


def test_a_drag_in_progress_is_left_alone(loaded):
    viewer, dock, _ = loaded
    roi = viewer.layers["XY-ROI"]
    before = _ranges(dock)
    roi.add(_rect(1, 2, 3, 4), shape_type="rectangle", gui=True)  # press of a new drawing
    roi.events.data(value=roi.data, action=ActionType.CHANGING, data_indices=(0,), vertex_indices=((),))
    assert len(roi.data) == 2 and _ranges(dock) == before


def _box_ranges(viewer):
    """The (lo, hi) of each z, y, x column of the crop box."""
    vertices = np.concatenate([np.asarray(face) for face in viewer.layers["Crop volume"].data])
    return [(vertices[:, i].min(), vertices[:, i].max()) for i in range(3)]


def test_a_resliced_view_moves_the_roi_range_points_and_box(loaded):
    viewer, dock, _ = loaded
    w = dock.convert_widget
    roi = viewer.layers["XY-ROI"]
    w.z_range.value = (1, 4)
    _draw(roi, _rect(10, 20, 30, 50))

    # Z x X on screen (napari's roll / transpose buttons), the slider moving through Y
    viewer.dims.order = (1, 0, 2)
    viewer.dims.set_current_step(1, 12)
    np.testing.assert_array_equal(roi.data[0], [[1, 12, 20], [1, 12, 50], [4, 12, 50], [4, 12, 20]])
    points = next(layer for layer in viewer.layers if layer.name.endswith("range"))
    assert points.name == "Yrange" and roi.name == "XZ-ROI"
    np.testing.assert_array_equal(points.data, [[2, 10, 35], [2, 30, 35]])

    # A ROI drawn on this plane crops Z and X; Y keeps its range
    _draw(roi, np.array([[0, 12, 5], [0, 12, 60], [5, 12, 60], [5, 12, 5]], dtype=float))
    assert (w.z_range.value, w.y_range.value, w.x_range.value) == ((0, 5), (10, 30), (5, 60))

    viewer.dims.set_current_step(1, 20)  # the ROI follows the slider
    assert set(roi.data[0][:, 1]) == {20}

    points.data = np.array([[2, 15, 35], [2, 40, 35]], dtype=float)  # the range points crop Y
    assert w.y_range.value == (15, 40)
    assert _box_ranges(viewer) == [(0, 5), (15, 40), (5, 60)]

    viewer.dims.order = (0, 1, 2)  # back to Y x X
    assert points.name == "Zrange" and roi.name == "XY-ROI"
    np.testing.assert_array_equal(points.data[:, 0], [0, 5])
    np.testing.assert_array_equal(roi.data[0][:, 1:], [[15, 5], [15, 60], [40, 60], [40, 5]])


def test_a_transposed_view_keeps_the_roi_on_y_and_x(loaded):
    viewer, dock, _ = loaded
    roi = viewer.layers["XY-ROI"]
    viewer.dims.order = (0, 2, 1)  # X down, Y across
    assert roi.name == "XY-ROI" and roi.visible
    _draw(roi, _rect(10, 20, 30, 50))
    assert _ranges(dock) == ((10, 30), (20, 50))
    np.testing.assert_array_equal(roi.data[0], _rect(10, 20, 30, 50))


def test_the_range_points_are_hidden_and_a_yz_view_names_the_roi(loaded):
    viewer, _, _ = loaded
    assert not viewer.layers["Zrange"].visible  # the range slider crops the sliced axis
    viewer.dims.order = (2, 0, 1)  # Z x Y on screen, the slider moving through X
    assert viewer.layers["Xrange"].name == "Xrange" and not viewer.layers["Xrange"].visible
    assert viewer.layers["YZ-ROI"].visible


def test_all_three_axes_crop_in_3d(loaded):
    viewer, dock, _ = loaded
    w = dock.convert_widget
    roi = viewer.layers["XY-ROI"]
    viewer.dims.ndisplay = 3
    assert not roi.editable  # napari draws shapes on a plane only
    assert w.z_range.enabled and w.y_range.enabled and w.x_range.enabled
    w.z_range.value, w.y_range.value, w.x_range.value = (1, 4), (10, 30), (20, 50)
    assert _box_ranges(viewer) == [(1, 4), (10, 30), (20, 50)]
    viewer.dims.ndisplay = 2
    assert roi.editable and w.y_range.enabled and w.x_range.enabled
    assert _ranges(dock) == ((10, 30), (20, 50))
    np.testing.assert_array_equal(roi.data[0], _rect(10, 20, 30, 50))


def test_the_crop_volume_cannot_be_edited(loaded):
    """Only the ROI and the range sliders change the crop volume: napari's layer controls make a
    Shapes layer editable again on going back to 2D, and the widget locks it again."""
    viewer, dock, _ = loaded
    box = viewer.layers["Crop volume"]
    for ndisplay in (3, 2):
        viewer.dims.ndisplay = ndisplay
        box.editable = True  # what napari's layer controls do on a 2D view
        box.mode = "add_rectangle"
        assert not box.editable and box.mode == "pan_zoom"
    dock.convert_widget.x_range.value = (20, 50)
    assert _box_ranges(viewer)[2] == (20, 50)


def test_output_is_empty_until_a_dataset_is_loaded(app, monkeypatch):
    monkeypatch.setattr(sys, "stdout", sys.stdout)
    monkeypatch.setattr(sys, "stderr", sys.stderr)
    viewer = ViewerModel()
    monkeypatch.setattr(convert_module, "current_viewer", lambda: viewer)
    dock = convert_module.convert_widget()
    try:
        assert dock.convert_widget.output_path.value is None
    finally:
        dock.close()


def test_output_is_named_after_the_dataset_then_the_roi(loaded, tmp_path):
    viewer, dock, _ = loaded
    w = dock.convert_widget
    assert w.output_path.value == tmp_path.parent / f"{tmp_path.name}.zarr"  # full dataset: no region

    _draw(viewer.layers["XY-ROI"], _rect(10, 20, 30, 50))
    assert w.output_path.value.name == f"{tmp_path.name}_y10-30_x20-50.zarr"
    w.z_range.value = (1, 3)
    w.channels.value = (w.channels.choices[1],)
    assert w.output_path.value.name == f"{tmp_path.name}_c1_z1-3_y10-30_x20-50.zarr"

    # A path typed by the user is kept when the ROI moves.
    w.output_path.value = tmp_path / "mine.zarr"
    viewer.layers["XY-ROI"].data = [_rect(12, 22, 32, 52)]
    assert w.output_path.value == tmp_path / "mine.zarr"


def test_append_asks_before_reusing_an_output(loaded, tmp_path, monkeypatch):
    import pandas as pd

    viewer, dock, _ = loaded
    questions = []
    answer = {"value": True}

    def ask(title, text):
        questions.append(text)
        return answer["value"]

    monkeypatch.setattr(_output_check, "ask_yes_no", ask)
    csv = tmp_path / "batch.csv"
    dock.batch_csv_widget.batch_csv_path.value = csv
    _draw(viewer.layers["XY-ROI"], _rect(10, 20, 30, 50))
    name = dock.convert_widget.output_path.value

    dock.batch_csv_widget()
    assert questions == []  # a new output: no question

    dock.convert_widget.n_levels.value = 3
    answer["value"] = False
    dock.batch_csv_widget()
    assert "row 1" in questions[-1] and "num_levels" in questions[-1] and "_1.zarr" in questions[-1]
    assert len(pd.read_csv(csv)) == 1  # declined

    answer["value"] = True
    dock.batch_csv_widget()
    dock.batch_csv_widget()
    outputs = pd.read_csv(csv, dtype=str)["output"].map(lambda p: Path(p).name).tolist()
    assert outputs == [name.name, name.name.replace(".zarr", "_1.zarr"), name.name.replace(".zarr", "_2.zarr")]

    # Dragging the ROI elsewhere gives a new output: added without a question.
    asked = len(questions)
    viewer.layers["XY-ROI"].data = [_rect(30, 20, 50, 50)]
    dock.batch_csv_widget()
    assert len(questions) == asked and len(pd.read_csv(csv)) == 4


def test_batch_csv_field_starts_empty_and_is_not_filled_on_load(loaded, tmp_path, capsys):
    viewer, dock, _ = loaded
    field = dock.batch_csv_widget.batch_csv_path
    assert field.value is None
    dock.visualize_widget.input_path.value = tmp_path / "other"  # loading another dataset
    assert field.value is None

    dock.convert_widget.output_path.value = tmp_path / "out.zarr"
    dock.batch_csv_widget()
    assert "choose a batch CSV file first" in capsys.readouterr().out
    assert not list(tmp_path.glob("*.csv"))

    field.value = tmp_path / "runs" / "my_batch"  # typed in the save dialog without a suffix
    dock.batch_csv_widget()
    assert (tmp_path / "runs" / "my_batch.csv").exists()
