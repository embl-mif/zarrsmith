from __future__ import annotations

import json
import os
import time

import dask.array as da
import numpy as np
import pandas as pd
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("qtpy")
pytest.importorskip("napari")

from qtpy.QtCore import Qt
from qtpy.QtWidgets import QApplication

import zarrsmith.microscope_manager as mm
from zarrsmith.microscope_manager.zarr_manager import ZarrDataset
from zarrsmith.napari import _explorer_widget as ew

#: Two cubes in a 1 x 8 x 32 x 32 label image: label -> (z, y, x) slices.
OBJECTS = {3: (slice(2, 6), slice(4, 12), slice(4, 12)), 5: (slice(1, 3), slice(20, 28), slice(16, 30))}
#: The objects of a second image (label 3 again, elsewhere).
OTHER_OBJECTS = {3: (slice(4, 8), slice(20, 30), slice(2, 10)), 8: (slice(0, 2), slice(2, 6), slice(24, 30))}
SCALES = ((2.0, 0.5, 0.5), (4.0, 1.0, 1.0))


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def _metadata(channels=("A", "B")):
    n = len(channels)
    return {
        "size": [(1, n, 8, 32, 32), (1, n, 4, 16, 16)],
        "chunksize": [(1, 1, 4, 16, 16), (1, 1, 4, 8, 8)],
        "scales": list(SCALES),
        "units": ("micrometer",) * 3,
        "time_increment": 1.0,
        "time_increment_unit": "second",
        "channel_names": list(channels),
        "channel_colors": ["FF0000", "00FF00"][:n] if n > 1 else ["FFFFFF"],
        "dtype": "uint16",
        "plane_files": None,
        "axes": "tczyx",
        "name": "cells",
    }


def _labels(objects=OBJECTS):
    labels = np.zeros((1, 8, 32, 32), np.uint16)
    for label, box in objects.items():
        labels[(0, *box)] = label
    return labels


def _write(path, array, channels=("A", "B")):
    """An OME-Zarr of two levels from a (t, c, z, y, x) array."""
    pyramid = [da.from_array(array), da.from_array(array[:, :, ::2, ::2, ::2])]
    mm.ArrayManager(pyramid, _metadata(channels)).to_zarr(str(path), progress=False)


def _image(seed=0):
    return np.random.default_rng(seed).integers(0, 1000, (1, 2, 8, 32, 32), dtype=np.uint16)


def _image_with_labels(path, objects=OBJECTS, seed=0):
    """An OME-Zarr with two channels and its labels inside, in labels/cells."""
    _write(path, _image(seed))
    zarr = mm.ZarrManager(str(path), mode="a")
    zarr.create_empty_group("cells", _metadata(), is_label=True)
    zarr.write_label_region(_labels(objects), level=0, group="labels/cells")
    return path


@pytest.fixture
def dataset(tmp_path):
    """An OME-Zarr with two channels and the labels in labels/cells, and a table without centroids."""
    path = _image_with_labels(tmp_path / "cells.ome.zarr")
    table = tmp_path / "features.csv"
    pd.DataFrame({"label": [5, 3, 0], "area": [224, 256, 1], "solidity": [np.inf, 0.9, 1.0],
                  "kind": ["b", "a", "a"]}).to_csv(table, index=False)
    return path, table


@pytest.fixture
def multi_dataset(tmp_path):
    """Two images with their labels as separate files, and a table of both (plus a missing image),
    with paths relative to the table (one written with Windows separators)."""
    for name, objects, seed in (("a", OBJECTS, 0), ("b", OTHER_OBJECTS, 1)):
        _write(tmp_path / "images" / f"{name}.ome.zarr", _image(seed))
        _write(tmp_path / "labels" / f"{name}_labels.ome.zarr", _labels(objects)[:, None], channels=("labels",))
    table = tmp_path / "features.csv"
    pd.DataFrame({
        "label": [5, 3, 3, 8, 1],
        "image_path": ["images/a.ome.zarr", "images/a.ome.zarr", "images\\b.ome.zarr", "images\\b.ome.zarr",
                       "images/missing.ome.zarr"],
        "labels_path": ["labels/a_labels.ome.zarr", "labels/a_labels.ome.zarr", "labels\\b_labels.ome.zarr",
                        "labels\\b_labels.ome.zarr", "labels/missing_labels.ome.zarr"],
        "area": [224, 256, 320, 48, 10], "solidity": [0.8, 0.9, 0.7, 0.6, 0.5],
    }).to_csv(table, index=False)
    return table


@pytest.fixture
def two_tables(tmp_path):
    """Two images with their labels inside, each with its features table (no path columns) beside it."""
    _image_with_labels(tmp_path / "a.ome.zarr", OBJECTS, 0)
    _image_with_labels(tmp_path / "b.ome.zarr", OTHER_OBJECTS, 1)
    pd.DataFrame({"label": [5, 3, 0], "area": [224, 256, 1], "solidity": [0.8, 0.9, 1.0]}).to_csv(
        tmp_path / "a_features.csv", index=False)
    pd.DataFrame({"label": [3, 8], "area": [320, 148], "solidity": [0.7, 0.6]}).to_csv(
        tmp_path / "b_features.csv", index=False)
    return tmp_path / "a_features.csv", tmp_path / "b_features.csv"


def _read(*args, **kwargs):
    """Run ``read_dataset`` to the end: (messages, returned dict)."""
    steps = ew.read_dataset(*args, **kwargs)
    messages = []
    while True:
        try:
            messages.append(next(steps))
        except StopIteration as stop:
            return messages, stop.value


def _wait(app, done, seconds=5):
    """Process Qt events until ``done()`` (background workers report through them)."""
    for _ in range(int(seconds / 0.01)):
        if done():
            return
        app.processEvents()
        time.sleep(0.01)
    raise AssertionError("timed out")


def _explorer(monkeypatch):
    pytest.importorskip("napari_clusters_plotter")
    from napari.components import ViewerModel

    viewer = ViewerModel()
    monkeypatch.setattr(ew, "current_viewer", lambda: viewer)
    dock = ew.explorer_widget()
    monkeypatch.setattr(ew, "_test_dock", dock, raising=False)  # kept alive: Qt deletes the panel with it
    return viewer, dock.explorer, dock.plotter


def _click(plotter, point):
    highlighted = np.zeros(len(plotter.plotting_widget.active_artist.data), bool)
    highlighted[point] = True
    plotter.plotting_widget.active_artist.highlighted = highlighted


def test_clean_table_sorts_labels_and_fixes_values():
    notes = []
    table = pd.DataFrame({"id": [7, "x", 2, 0], "solidity": [0.5, 1.0, np.inf, 1.0],
                          "kind": ["b", "a", "a", "a"]})
    out = ew.clean_table(table, "id", notes)
    assert out["id"].tolist() == [2, 7]  # no text or 0 labels
    assert np.isnan(out["solidity"][0]) and out["solidity"][1] == 0.5
    assert out["kind"].tolist() == [1, 2]
    assert notes[0] == "inf -> NaN: solidity (1 rows)"
    with pytest.raises(ValueError, match="no column"):
        ew.clean_table(table, "label")


def test_repeated_labels_are_an_error():
    table = pd.DataFrame({"label": [7, 2, 7, 9, 2, 7], "area": range(6)})
    with pytest.raises(ew.RepeatedLabelsError) as error:
        ew.clean_table(table, "label")
    message = str(error.value)
    assert message.startswith("Label 7 appears 3 times in the table (1 other label is repeated too).")
    assert "image_path and labels_path" in message

    table["image_path"] = ["b", "a", "c", "c", "b", "a"]
    out = ew.clean_table(table, "label", image_column="image_path")  # a label once per image: fine
    assert out[["image_path", "label"]].values.tolist() == [["a", 2], ["a", 7], ["b", 2], ["b", 7],
                                                             ["c", 7], ["c", 9]]
    table.loc[2, "image_path"] = "a"
    with pytest.raises(ew.RepeatedLabelsError, match="Label 7 of a appears 2 times"):
        ew.clean_table(table, "label", image_column="image_path")


def test_paths_of_the_table(tmp_path):
    assert ew.resolve_path(" images\\a.ome.zarr ", tmp_path) == tmp_path / "images" / "a.ome.zarr"
    assert ew.resolve_path(tmp_path / "x.zarr", "/elsewhere") == tmp_path / "x.zarr"  # absolute: as is
    assert ew.resolve_path(np.nan, tmp_path) is None and ew.resolve_path("", tmp_path) is None
    assert ew.has_path_columns(["label", "image_path", "labels_path"])
    assert not ew.has_path_columns(["label", "image_path"])


def test_image_sources_report_problems(tmp_path):
    (tmp_path / "a.zarr").mkdir()
    (tmp_path / "a_labels.zarr").mkdir()
    (tmp_path / "c.zarr").mkdir()
    table = pd.DataFrame({"label": [1, 2, 1, 1, 2, 1],
                          "image_path": ["a.zarr", "a.zarr", "b.zarr", "c.zarr", "c.zarr", "d.zarr"],
                          "labels_path": ["a_labels.zarr", "a_labels.zarr", "b_labels.zarr", "c1.zarr", "c2.zarr", ""]})
    sources = ew.image_sources(table, tmp_path / "features.csv")
    assert [s.key for s in sources] == ["a.zarr", "b.zarr", "c.zarr", "d.zarr"]
    assert sources[0].problem is None and sources[0].rows.tolist() == [0, 1]
    assert sources[0].labels_path == tmp_path / "a_labels.zarr"
    assert sources[1].problem == f"not found: {tmp_path / 'b.zarr'}"
    assert sources[2].problem == "its rows have 2 different labels_path"
    assert sources[3].problem == "no labels_path, and no labels inside the image"


def test_columns_found_by_name():
    table = pd.DataFrame({"Label": [1], "Centroid_Z": [1.0], "centroid_y": [2.0], "centroid_x": [3.0],
                          "bbox-0": [0], "bbox-1": [0], "bbox-2": [0], "bbox-3": [4], "bbox-4": [2], "bbox-5": [2]})
    assert ew.guess_label_column(list(table.columns)) == "Label"
    assert ew.centroid_columns(table, "zyx") == ["Centroid_Z", "centroid_y", "centroid_x"]
    assert ew.object_radius_um(table, 3, np.array([1.0, 0.5, 0.5])) == pytest.approx([2.0])
    assert np.isnan(ew.object_radius_um(table[["Label"]], 3, np.ones(3))).all()


def test_sort_dropped_and_zarr_path(tmp_path):
    assert ew.sort_dropped(["/d/img.ome.zarr", "/d/seg_labels.zarr", "/d/feat.CSV"]) == {
        "image": "/d/img.ome.zarr", "labels": "/d/seg_labels.zarr", "table": ["/d/feat.CSV"]}
    assert ew.sort_dropped(["/d/a.csv", "/d/b.tsv"]) == {"table": ["/d/a.csv", "/d/b.tsv"]}
    (tmp_path / "img.zarr" / "labels" / "nuclei").mkdir(parents=True)
    (tmp_path / "img.zarr" / "zarr.json").write_text("{}")
    assert ew.zarr_path(tmp_path / "img.zarr" / "zarr.json") == tmp_path / "img.zarr"
    assert ew.zarr_path(f'"{tmp_path / "img.zarr" / "labels"}"') == tmp_path / "img.zarr" / "labels" / "nuclei"


def _dataset(array, axes, scales=SCALES[:1]):
    return ZarrDataset(data=[da.from_array(array)], zarr_data=None, metadata={"axes": axes, "scales": list(scales)})


def test_as_labels_drops_the_channel_and_fixes_the_voxel_size():
    image = _dataset(_image(), "tczyx")
    labels = ew.as_labels(_dataset(_labels()[:, None], "tczyx", [(1, 1, 1)]), image)
    assert ew.dataset_axes(labels) == "tzyx" and labels.data[0].shape == (1, 8, 32, 32)
    assert ew.layer_geometry(labels.metadata, "tzyx", drop_channel=False)["scale"] == (1.0, *SCALES[0])
    same = _dataset(_labels(), "tzyx")
    assert ew.as_labels(same, image) is same  # nothing to change


def test_centroids_from_labels_with_a_single_time_point():
    labels = _dataset(_labels(), "tzyx")
    centre, radius = ew.centroids_from_labels(labels, np.array([5, 3, 9]))
    assert centre[1] == pytest.approx([3.5 * 2, 7.5 * 0.5, 7.5 * 0.5])
    assert centre[0] == pytest.approx([1.5 * 2, 23.5 * 0.5, 22.5 * 0.5])
    assert np.isnan(centre[2]).all() and np.isnan(radius[2])

    two_times = _dataset(np.concatenate([_labels()] * 2), "tzyx")
    with pytest.raises(ValueError, match="time-lapse"):
        ew.centroids_from_labels(two_times, np.array([3]))


def test_thumbnail_outlines_the_object():
    labels = _dataset(_labels()[0], "zyx")
    box, start, size, offset = ew.box(labels, {"z": 7.0, "y": 3.75, "x": 3.75}, 4.0)
    assert box.shape == (5, 17, 17) and (box == 3).any()
    views = ew.thumbnail_views(box.astype(np.float32), box, 3)
    assert len(views) == 2 and views[0].dtype == np.uint8
    assert (views[0] == ew.OBJECT_RGB).all(axis=-1).any()


def test_read_dataset(dataset):
    image_path, table = dataset
    messages, data = _read(str(image_path), "", str(table), "label")
    assert messages == ["Reading features.csv ...", "Reading cells ..."]
    assert not data["multi"] and data["table"]["label"].tolist() == [3, 5]
    assert np.isnan(data["table"]["solidity"][1])
    image = data["sources"][0].read(data["table"], "label")  # read already: the same data
    assert image["labels_name"] == "cells" and len(image["limits"]) == 2
    assert image["centroid_um"][0] == pytest.approx([3.5 * 2, 7.5 * 0.5, 7.5 * 0.5])
    assert "labels: 'cells' of the intensity OME-Zarr" in image["notes"]


def test_read_dataset_of_several_images(multi_dataset):
    messages, data = _read("", "", str(multi_dataset), "label")  # the intensity and labels fields: not used
    assert data["multi"] and [s.name for s in data["sources"]] == ["a", "b", "missing"]
    assert data["sources"][2].problem.startswith("not found")
    assert data["sources"][0].is_read and not data["sources"][1].is_read  # the others: when needed
    assert data["table"]["image_path"].tolist()[2:4] == ["images/b.ome.zarr"] * 2


def test_read_dataset_of_several_tables(two_tables):
    messages, data = _read("", "", [str(p) for p in two_tables], "label")
    assert messages[0] == "Reading a_features.csv and 1 more tables ..."
    assert data["multi"] and [s.name for s in data["sources"]] == ["a", "b"]
    assert all(s.problem is None and s.labels_path is None for s in data["sources"])  # the labels inside
    assert data["table"]["label"].tolist() == [3, 5, 3, 8]  # the row of label 0 left out
    assert data["sources"][0].read(data["table"], "label")["labels_name"] == "cells"
    assert "a_features.csv: a.ome.zarr, the labels inside it" in data["notes"]
    assert data["table_path"] == [str(p) for p in two_tables]


def test_a_table_finds_its_image_beside_it(app, dataset, monkeypatch):
    _, explorer, _ = _explorer(monkeypatch)
    image_path, table = dataset
    explorer.table_field.value = table  # the only image beside the only table: its image
    assert ew.field_path(explorer.image_field) == str(image_path) and not ew.field_path(explorer.labels_field)
    assert explorer.info.text() == "Found beside the table: cells.ome.zarr."
    explorer.table_field.value = [table, table.with_name("other.csv")]  # several: not used
    assert not explorer.image_field.enabled and explorer.info.text().startswith("2 tables: put together")


@pytest.mark.slow
def test_widget_loads_and_goes_to_an_object(app, dataset, monkeypatch):
    viewer, explorer, plotter = _explorer(monkeypatch)
    image_path, table = dataset
    explorer.table_field.value = table
    assert explorer.label_column.currentText() == "label"

    explorer.image_field.value = image_path
    explorer.load()  # in a background thread, the Load button locked meanwhile
    assert not explorer.load_holder.isEnabled()
    _wait(app, lambda: explorer._loader is None)
    assert explorer.load_holder.isEnabled()
    assert explorer.info.text() == "2 objects, centroids computed from the labels"
    assert [layer.name for layer in viewer.layers] == ["cells: A", "cells: B", "cells"]
    assert explorer.session.layer.metadata[ew.LABEL_IDS_KEY].tolist() == [0, 3, 5]
    assert not explorer.images_section.isVisibleTo(explorer)
    assert (plotter.x_axis, plotter.y_axis) == ("area", "solidity")
    assert [explorer.channel.itemText(i) for i in range(explorer.channel.count())] == ["A", "B"]

    # a click on the point of label 5 (row 1) moves the viewer to it
    _click(plotter, 1)
    assert explorer.session.layer.selected_label == 5
    assert viewer.dims.point[-3:] == pytest.approx(explorer.session.position(1)[0], abs=2)

    views = explorer.session.thumbnail(0, channel=1)
    assert len(views) == 2

    # loading again replaces the layers
    explorer._show(_read(str(image_path), "", str(table), "label")[1])
    assert len(viewer.layers) == 3


def test_drops_on_a_field_and_on_the_panel(app, monkeypatch, tmp_path):
    from qtpy.QtCore import QMimeData, QPoint, QPointF, QUrl
    from qtpy.QtGui import QDragEnterEvent, QDropEvent
    from qtpy.QtWidgets import QLineEdit

    _, explorer, _ = _explorer(monkeypatch)
    image, labels, table = tmp_path / "a.ome.zarr", tmp_path / "a_labels.ome.zarr", tmp_path / "f.csv"

    def mime(*paths):
        data = QMimeData()
        data.setUrls([QUrl.fromLocalFile(str(p)) for p in paths])
        return data

    def drag_enter(widget, data):
        event = QDragEnterEvent(QPoint(1, 1), Qt.DropAction.CopyAction, data, Qt.MouseButton.NoButton,
                                Qt.KeyboardModifier.NoModifier)
        event.accept()
        widget.dragEnterEvent(event)
        return event.isAccepted()

    line = explorer.labels_field.native.findChild(QLineEdit)
    assert drag_enter(line, mime(labels))  # one file: the field takes it
    assert not drag_enter(line, mime(image, labels, table))  # several: left to the panel
    several = mime(image, labels, table)
    explorer.dropEvent(QDropEvent(QPointF(1, 1), Qt.DropAction.CopyAction, several, Qt.MouseButton.NoButton,
                                  Qt.KeyboardModifier.NoModifier))
    assert (explorer.image_field.value, explorer.labels_field.value, explorer.table_field.value) == (
        image, labels, (table,))
    assert ew.field_path(ew.path_field("d", "empty")) == ""


def test_repeated_labels_prompt_the_user(app, dataset, monkeypatch):
    viewer, explorer, _ = _explorer(monkeypatch)
    image_path, table = dataset
    pd.DataFrame({"label": [5, 3, 5], "area": [1, 2, 3]}).to_csv(table, index=False)
    prompts = []
    monkeypatch.setattr(ew.QMessageBox, "warning", lambda parent, title, text: prompts.append((title, text)))
    explorer.image_field.value = image_path
    explorer.table_field.value = table
    explorer.load()
    _wait(app, lambda: explorer._loader is None)
    assert prompts and prompts[0][0] == "Repeated labels"
    assert prompts[0][1].startswith("Label 5 appears 2 times in the table.")
    assert explorer.session is None and len(viewer.layers) == 0


@pytest.mark.slow
def test_widget_with_several_images(app, multi_dataset, monkeypatch):
    viewer, explorer, plotter = _explorer(monkeypatch)
    explorer.table_field.value = multi_dataset
    assert not explorer.image_field.enabled and not explorer.labels_field.enabled
    explorer.load()
    _wait(app, lambda: explorer._loader is None)
    s = explorer.session
    assert explorer.images_section.isVisibleTo(explorer)
    assert [explorer.images.item(i).text() for i in range(3)][:2] == ["1. a (2 objects)", "2. b (2 objects)"]
    assert not explorer.images.item(2).flags() & Qt.ItemFlag.ItemIsEnabled  # missing: greyed out
    assert explorer.info.text().startswith("4 objects in 2 images (1 can't be read). Shown: a")
    assert [layer.name for layer in viewer.layers] == ["a: A", "a: B", "labels"]

    assert not explorer.filter.write_holder.isEnabled()  # filtered labels: one image at a time

    # all the objects of the two images are plotted; only those of the shown image keep their label id
    assert s.feature_rows.tolist() == [0, 1, 2, 3]
    assert s.layer.features[ew.IMAGE_INDEX].tolist() == [1, 1, 2, 2]
    assert s.layer.metadata[ew.LABEL_IDS_KEY].tolist() == [0, 3, 5, -3, -4]
    assert len(plotter.plotting_widget.active_artist.data) == 4
    x_axis = plotter.x_axis
    colours = s.layer.colormap.color_dict
    colour_of_row_2 = np.asarray(colours[-3])  # label 3 of image b, not shown
    assert not np.allclose(np.asarray(colours[3]), colour_of_row_2)  # label 3 of image a: its own colour

    # a click on label 3 of image b (row 2): its image is read and shown, then the viewer goes to it
    _click(plotter, 2)
    _wait(app, lambda: s.active == 1 and explorer._opening is None)
    assert [layer.name for layer in viewer.layers] == ["b: A", "b: B", "labels"]  # the labels on top
    assert s.layer.selected_label == 3
    assert viewer.dims.point[-3:] == pytest.approx(s.position(2)[0], abs=2)
    assert s.layer.metadata[ew.LABEL_IDS_KEY].tolist() == [0, -1, -2, 3, 8]
    assert np.allclose(np.asarray(s.layer.colormap.color_dict[3]), colour_of_row_2)  # label 3: now the one of b
    assert plotter.x_axis == x_axis  # the plot keeps its features
    assert explorer.images.item(1).font().bold() and not explorer.images.item(0).font().bold()

    # picking label 8 in napari highlights its point (of image b, not a label of image a)
    s.layer.selected_label = 8
    explorer._on_label_selected()
    assert np.flatnonzero(plotter.plotting_widget.active_artist.highlighted).tolist() == [3]

    # thumbnails of any image, the clusters drawn in the plot kept when images are unticked
    assert len(s.thumbnail(1, 0)) == 2
    features = s.layer.features.copy()
    features["MANUAL_CLUSTER_ID"] = pd.Categorical([0, 1, 2, 2])
    s.layer.features = features
    explorer.images.item(0).setCheckState(Qt.CheckState.Unchecked)
    assert s.feature_rows.tolist() == [2, 3]
    assert len(plotter.plotting_widget.active_artist.data) == 2
    unplotted = dict(s.feature_values(0))  # label 3 of image a, for the feature window
    assert s.plotted_values("area").tolist() == [320, 48]  # histograms: the objects of image b only
    assert s.histogram("area")[0].sum() == 2 and "area" in s._histograms  # computed when the images changed
    histogram = s.histogram("solidity")
    assert s.histogram("solidity") is histogram  # then reused
    _settle(app)
    top, right = explorer._margins
    assert [h.get_data().values.sum() for h in explorer._histograms] == [2, 2]
    assert explorer._histograms[0].axes is top and explorer._histograms[1].axes is right
    assert unplotted["area"] == 256 and unplotted[ew.IMAGE_INDEX] == 1 and unplotted["MANUAL_CLUSTER_ID"] == 0
    explorer.images.item(0).setCheckState(Qt.CheckState.Checked)
    assert s.layer.features["MANUAL_CLUSTER_ID"].tolist() == [0, 1, 2, 2]

    # the last ticked image can't be unticked
    explorer._tick(lambda i: i == 1)
    explorer.images.item(1).setCheckState(Qt.CheckState.Unchecked)
    assert explorer._ticked == {1}

    # double-click on an image: shown, and it stays shown when the plot redraws (the plot sends the
    # highlight of the point clicked before, of image b, again: not a click)
    _click(plotter, 1)  # label 8 of image b (only image b is ticked)
    explorer.show_image(0)
    _wait(app, lambda: s.active == 0 and explorer._opening is None)
    for _ in range(3):
        plotter.plot_needs_update.emit()
        for _ in range(20):
            app.processEvents()
            time.sleep(0.01)
    assert s.active == 0 and explorer._pending is None and explorer._opening is None
    assert [layer.name for layer in viewer.layers] == ["a: A", "a: B", "labels"]
    assert not plotter.plotting_widget.active_artist.highlighted.any()  # the old point: no longer marked


def test_redrawing_the_plot_is_not_a_click(app, dataset, monkeypatch):
    viewer, explorer, plotter = _explorer(monkeypatch)
    image_path, table = dataset
    explorer._show(_read(str(image_path), "", str(table), "label")[1])
    jumps = []
    monkeypatch.setattr(explorer, "go_to", jumps.append)
    _click(plotter, 1)
    plotter.control_widget.hue_box.setCurrentText("area")  # redraws the plot with the highlight
    plotter.plot_needs_update.emit()
    app.processEvents()
    assert jumps == [1]


def test_plot_features_kept_when_another_layer_is_selected(app, dataset, monkeypatch):
    viewer, explorer, plotter = _explorer(monkeypatch)
    image_path, table = dataset
    explorer._show(_read(str(image_path), "", str(table), "label")[1])
    s = explorer.session
    explorer._set_plot_features("solidity", "area", "area")
    viewer.layers.selection.select_only(s.image_layers[0])  # the plotter can't plot an image: its boxes are emptied
    assert plotter.x_axis == "" and explorer._plot_axes() == ("solidity", "area", "area")
    viewer.layers.selection.select_only(s.layer)
    assert (plotter.x_axis, plotter.y_axis, plotter.hue_axis) == ("solidity", "area", "area")
    # the labels have the colours of their points
    artist = plotter.plotting_widget.active_artist
    colours = artist.color_indices_to_rgba(artist.color_indices)
    for k, label in enumerate(s.layer.metadata[ew.LABEL_IDS_KEY][1:]):
        assert np.allclose(s.layer.colormap.color_dict[label], colours[k])


class _MouseEvent:
    """A napari mouse event, pressed at ``position`` (world) and ``pos`` (screen), in the 2D view."""

    def __init__(self, position, button=1, modifiers=()):
        self.type, self.position, self.pos = "mouse_press", position, (100, 100)
        self.button, self.modifiers = button, modifiers
        self.view_direction, self.dims_displayed = None, [len(position) - 2, len(position) - 1]


def _mouse(explorer, viewer, event, drag=(0, 0)):
    """Press, move by ``drag`` screen pixels and release, as napari runs a mouse callback."""
    steps = explorer._on_viewer_mouse(viewer, event)
    try:
        next(steps)
        event.type, event.pos = "mouse_move", tuple(np.add(event.pos, drag))
        next(steps)
        event.type = "mouse_release"
        next(steps)
    except StopIteration:
        pass


def _settle(app):
    for _ in range(20):
        app.processEvents()
        time.sleep(0.01)


def test_histogram_counts_and_strip():
    counts, edges = ew.histogram_counts([0, 1, 1, 2, 2, 2, np.nan], bins=3)
    assert counts.tolist() == [1, 2, 3] and edges[[0, -1]].tolist() == [0, 2]
    assert ew.histogram_counts([np.nan, np.inf]) is None
    assert ew.histogram_counts([3, 3])[1][[0, -1]].tolist() == [2.5, 3.5]  # a single value

    strip = ew.histogram_strip((counts, edges), 1.0, size=(30, 10))
    assert strip.shape == (10, 30, 4)
    bars = (strip[..., 3] > 0) & (strip[..., 1] > 0)  # grey, not magenta (no green)
    assert bars[:, 0].sum() < bars[:, 15].sum() < bars[:, 29].sum() == 10  # 1, 2 and 3 objects per bin

    def magenta_columns(image):
        return np.flatnonzero(((image[..., 1] == 0) & (image[..., 3] > 0)).any(axis=0)).tolist()

    assert magenta_columns(strip) == [14]  # 1.0: the middle of 0-2
    assert magenta_columns(ew.histogram_strip((counts, edges), 5.0)) == []  # out of range: no line
    assert magenta_columns(ew.histogram_strip((counts, edges), "a")) == []  # not a number: no line


def test_format_value():
    assert ew.format_value(0.123456789) == "0.123457"
    assert ew.format_value(np.float32(2.5)) == "2.5"
    assert ew.format_value(np.nan) == "nan"
    assert ew.format_value(7) == "7"
    assert ew.format_value("a") == "a"


@pytest.mark.slow
def test_click_in_the_viewer_marks_the_object_and_lists_its_features(app, dataset, monkeypatch):
    viewer, explorer, plotter = _explorer(monkeypatch)
    image_path, table = dataset
    explorer._show(_read(str(image_path), "", str(table), "label")[1])
    _settle(app)  # the histograms beside the plot are drawn once the plot is
    s, window = explorer.session, explorer.features_window
    artist = plotter.plotting_widget.active_artist
    lead = (0,) * (viewer.dims.ndim - 3)

    def click(zyx, **kwargs):
        drag = kwargs.pop("drag", (0, 0))
        _mouse(explorer, viewer, _MouseEvent(lead + zyx, **kwargs), drag)

    assert explorer._on_viewer_mouse in viewer.mouse_drag_callbacks

    # a drag pans, a modifier or another button is something else: nothing is selected
    click((8, 4, 4), drag=(30, 0))
    click((8, 4, 4), modifiers=("Shift",))
    click((8, 4, 4), button=2)
    assert explorer._selected_row is None and explorer._marker == [] and not window.isVisible()

    # a click on label 3 (table row 0, the first point): selected, marked above every point, its features listed
    click((8, 4, 4))
    assert s.layer.selected_label == 3
    assert np.flatnonzero(artist.highlighted).tolist() == [0]
    ring = explorer._marker[-1]
    assert tuple(ring.get_xydata()[0]) == pytest.approx((256, 0.9))  # (area, solidity)
    assert ring.get_zorder() > artist._mpl_artists["scatter"].get_zorder()
    assert window.isVisible() and window.title.text() == "label 3"
    values = {window.table.item(i, 0).text(): window.table.item(i, 1).text() for i in range(window.table.rowCount())}
    assert values["label"] == "3" and values["area"] == "256" and values["solidity"] == "0.9"
    assert "index" not in values  # napari's label of the row, not a feature
    strips = {window.table.item(i, 0).text(): window.table.cellWidget(i, 2).pixmap()
              for i in range(window.table.rowCount())}
    assert not strips["area"].isNull() and strips["label"].isNull() and strips["kind"].isNull()  # numbers only
    top, right = explorer._margins
    assert top.get_visible() and [h.get_data().values.sum() for h in explorer._histograms] == [2, 1]  # solidity: 1 finite
    plot = plotter.plotting_widget.axes
    assert [line.axes for line in explorer._marker] == [plot, plot, top, right, plot]
    assert explorer._marker[2].get_xdata()[0] == pytest.approx(256)  # on the area histogram
    assert explorer._marker[3].get_ydata()[0] == pytest.approx(0.9)  # on the solidity histogram

    # the histograms beside the plot can be hidden
    explorer.histograms.setChecked(False)
    assert not top.get_visible() and not right.get_visible() and explorer._histograms == []
    explorer.histograms.setChecked(True)
    assert top.get_visible() and len(explorer._histograms) == 2

    # the marker follows the point when the plot shows other features
    explorer._set_plot_features("solidity", "area", "area")
    _settle(app)
    assert tuple(explorer._marker[-1].get_xydata()[0]) == pytest.approx((0.9, 256))

    # a label picked in napari: the open window follows; label 5 has no solidity (inf): no point to mark
    s.layer.selected_label = 5
    explorer._on_label_selected()
    assert window.title.text() == "label 5" and explorer._marker == []

    # once closed, the window opens again on a click, not on a pick
    window.hide()
    s.layer.selected_label = 3
    explorer._on_label_selected()
    assert not window.isVisible() and len(explorer._marker) == 5
    click((8, 4, 4))
    assert window.isVisible()

    # the feature window can be turned off
    explorer.show_features.setChecked(False)
    assert not window.isVisible()
    click((8, 4, 4))
    assert not window.isVisible() and len(explorer._marker) == 5

    # a click on the background clears the selection
    explorer.show_features.setChecked(True)
    click((8, 4, 4))
    assert window.isVisible()
    click((8, 15, 15))
    assert explorer._selected_row is None and explorer._marker == [] and not window.isVisible()
    assert not artist.highlighted.any()

    # loading again: no selection left
    click((8, 4, 4))
    explorer._show(_read(str(image_path), "", str(table), "label")[1])
    assert explorer._selected_row is None and explorer._marker == []


def _plot_event(plotter, name, point=None, offset=(0, 0), button=None):
    """A matplotlib mouse event on the plot, at a point (data coordinates) plus an offset (screen pixels)."""
    from matplotlib.backend_bases import MouseEvent

    canvas = plotter.plotting_widget
    canvas.canvas.draw()  # the transforms of the axes are known once drawn
    x, y = canvas.axes.transData.transform(point) + np.asarray(offset)
    return MouseEvent(name, canvas.canvas, x, y, button=button)


@pytest.mark.slow
def test_hover_moves_the_marker_and_a_click_keeps_the_thumbnail(app, dataset, monkeypatch):
    viewer, explorer, plotter = _explorer(monkeypatch)
    image_path, table = dataset
    explorer._show(_read(str(image_path), "", str(table), "label")[1])
    explorer._set_plot_features("area", "label", "area")  # both points are finite: (256, 3) and (224, 5)
    _settle(app)
    callbacks = plotter.plotting_widget.canvas.callbacks

    def marked():
        return tuple(explorer._marker[-1].get_xydata()[0]) if explorer._marker else None

    _click(plotter, 1)  # label 5 selected
    assert marked() == pytest.approx((224, 5))

    # hovering label 3: the marker and the thumbnail are on it; a click selects it and keeps the thumbnail
    explorer._on_mouse_move(_plot_event(plotter, "motion_notify_event", (256, 3)))
    _settle(app)
    assert marked() == pytest.approx((256, 3)) and explorer.popup.isVisible()
    callbacks.process("button_press_event", _plot_event(plotter, "button_press_event", (256, 3), button=1))
    callbacks.process("button_release_event", _plot_event(plotter, "button_release_event", (256, 3), button=1))
    _settle(app)
    assert explorer._selected_row == 0 and explorer.popup.isVisible()

    # hovering redraws the marker alone (blitting), not every point of the plot
    canvas, drawn = plotter.plotting_widget.canvas, []
    events = [_plot_event(plotter, "motion_notify_event", point) for point in ((224, 5), (256, 3))]
    canvas.draw_idle = lambda: drawn.append(1)
    try:
        for event in events:
            explorer._on_mouse_move(event)
    finally:
        del canvas.draw_idle
    assert drawn == [] and all(artist.get_animated() for artist in explorer._marker)

    # nor does a click: on a point (the plot keeps which one is highlighted, without drawing it) or in the viewer
    canvas.draw_idle = lambda: drawn.append(1)
    try:
        _click(plotter, 1)
        assert explorer._selected_row == 1 and plotter.plotting_widget.active_artist.highlighted.tolist() == [False, True]
        explorer._select(0, open_window=True)
        assert plotter.plotting_widget.active_artist.highlighted.tolist() == [True, False]
    finally:
        del canvas.draw_idle
    assert drawn == []

    # hovering label 5, then away from the points: back on the selected object, the thumbnail gone
    explorer._on_mouse_move(_plot_event(plotter, "motion_notify_event", (224, 5)))
    assert marked() == pytest.approx((224, 5))
    explorer._on_mouse_move(_plot_event(plotter, "motion_notify_event", (240, 4)))
    assert marked() == pytest.approx((256, 3)) and not explorer.popup.isVisible()

    # a drag on an empty part of the plot keeps the selection, a click clears it
    for offset in ((30, 0), (0, 0)):
        callbacks.process("button_press_event", _plot_event(plotter, "button_press_event", (240, 4), button=1))
        callbacks.process("button_release_event",
                          _plot_event(plotter, "button_release_event", (240, 4), offset, button=1))
        assert (explorer._selected_row is None) == (offset == (0, 0))
    assert explorer._marker == [] and not explorer.features_window.isVisible()


# ---- measure and filter ---------------------------------------------------------------------

def _wait_loaded(app, explorer):
    _wait(app, lambda: explorer._loader is None and explorer.measure._worker is None
          and explorer.session is not None, seconds=30)


@pytest.mark.slow
def test_measure_makes_the_table_at_a_level_and_loads_it(app, dataset, monkeypatch):
    from zarrsmith.napari import _explorer_analysis as ea

    viewer, explorer, plotter = _explorer(monkeypatch)
    image_path, _ = dataset
    explorer.image_field.value = image_path
    explorer.measure.level.setValue(1)
    explorer.measure.measure()
    _wait_loaded(app, explorer)
    path = ea.default_table_path(image_path)
    assert field_text(explorer.table_field) == str(path) and path.exists()
    table = pd.read_csv(path)
    assert sorted(table["label"]) == [3, 5] and "mean_intensity_ch0_A" in table.columns
    s = explorer.session
    assert explorer.table_level.value() == 1 and s.table_level == 1
    # the centroids are in voxels of level 1: object 3 sits at about (7, 3.75, 3.75) µm
    centre, _ = s.position(int(np.flatnonzero(s.labels == 3)[0]))
    assert centre == pytest.approx((7.0, 3.75, 3.75), abs=2.0)


@pytest.mark.slow
def test_filter_counts_colours_copies_and_writes(app, dataset, monkeypatch, tmp_path):
    viewer, explorer, plotter = _explorer(monkeypatch)
    image_path, table = dataset
    explorer.table_field.value = table
    explorer.image_field.value = image_path
    explorer.load()
    _wait_loaded(app, explorer)
    f, s = explorer.filter, explorer.session
    assert "area" in f._columns and "label" not in f._columns and "kind" not in f._columns
    assert f.count.text().startswith("No limits")

    f.add_limit("area", 230)
    assert f.count.text() == "1 of 2 objects kept."
    assert f.text.text() == "area:230:"
    kept = dict(zip(s.layer.features["label"], s.layer.features[ea_kept()].astype(int)))
    assert kept == {3: 1, 5: 0}  # label 3 has area 256, label 5 224
    assert plotter.hue_axis == ea_kept()

    # typing another bound: counted at once, coloured (the plot and the labels) once it stops changing
    def colour_of(label):
        return tuple(np.asarray(s.layer.colormap.color_dict[label]))

    low = f.limits_table.cellWidget(0, 1)
    for bound, expected in (("200", {3: 1, 5: 1}), ("230", {3: 1, 5: 0})):
        low.setText(bound)
        assert f.count.text() == f"{sum(expected.values())} of 2 objects kept."
        _wait(app, lambda: not f._colour_timer.isActive())
        kept = dict(zip(s.layer.features["label"], s.layer.features[ea_kept()].astype(int)))
        assert kept == expected
        indices = np.asarray(plotter.plotting_widget.active_artist.color_indices).astype(int).tolist()
        assert indices == [expected[label] for label in s.layer.features["label"]]
        assert (colour_of(3) == colour_of(5)) == (expected[5] == 1)
    f.copy()
    assert QApplication.clipboard().text() == "area:230:"

    out = tmp_path / "filtered.ome.zarr"
    f.output.value = out
    f.write()
    _wait(app, lambda: f._worker is None, seconds=30)
    labels = mm.ZarrManager(str(out), mode="r")
    level0 = np.asarray(labels.data[0])
    assert set(np.unique(level0)) == {0, 1} and len(labels.data) == 2
    assert (level0.reshape(_labels().shape)[(0, *OBJECTS[3])] == 1).all()  # label 3 is now 1
    rows = pd.read_csv(tmp_path / "filtered.csv")
    assert rows[["label", "original_label"]].values.tolist() == [[1, 3]]

    f.limits_table.selectRow(0)
    f.remove_limit()
    assert f.count.text().startswith("No limits") and ea_kept() not in s.layer.features.columns


def ea_kept():
    from zarrsmith.napari._explorer_analysis import KEPT
    return KEPT


def field_text(field):
    return ew.field_path(field)


@pytest.mark.slow
def test_embed_the_ticked_images_plot_filter_and_save(app, two_tables, monkeypatch, tmp_path):
    from zarrsmith.napari import _explorer_analysis as ea
    from zarrsmith.utils import embed as em

    monkeypatch.setattr(em, "umap_coordinates", lambda array, settings: array[:, :settings.n_components] + 1)
    viewer, explorer, plotter = _explorer(monkeypatch)
    explorer.table_field.value = list(two_tables)
    explorer.load()
    _wait_loaded(app, explorer)
    e, s = explorer.embed, explorer.session
    assert e._candidates == ["area", "solidity"] and e.chosen() == (["area", "solidity"], ["area"])
    assert ew.field_path(e.output) == str(tmp_path / "combined_umap.csv")
    assert "--joint -oc" in e.command.text() and "--n_neighbors" not in e.command.text()
    e.search.setText("sol")
    e.tick("none")  # the features shown only
    assert e.chosen() == (["area"], ["area"])
    e.search.setText("")
    e.tick("default")
    for box, value in ((e.n_neighbors, 2), (e.min_area, 0), (e.max_area_quantile, 1), (e.min_z_slices, 0)):
        box.setValue(value)
    assert e.command.text().endswith("--min_area 0 --max_area_quantile 1 --min_z_slices 0 --n_neighbors 2")

    # the objects of the ticked images, kept by the filter
    explorer.images.item(1).setCheckState(Qt.CheckState.Unchecked)
    assert e.objects().tolist() == [True, True, False, False]
    explorer.images.item(1).setCheckState(Qt.CheckState.Checked)
    explorer.filter.add_limit("area", 200)
    assert e.objects().tolist() == [True, True, True, False]  # label 8 of b: area 148
    explorer.filter.limits_table.selectRow(0)
    explorer.filter.remove_limit()

    e.compute()
    _wait(app, lambda: e._worker is None, seconds=30)
    assert e.status.text().startswith("Embedded 4 of 4 objects")
    features = s.layer.features
    assert {"PC1", "PC2", "UMAP1", "UMAP2", em.INCLUDED} <= set(features.columns)
    assert features[em.INCLUDED].astype(int).tolist() == [1, 1, 1, 1]
    assert (plotter.x_axis, plotter.y_axis) == ("UMAP1", "UMAP2")
    assert "UMAP1" in explorer.filter._columns  # limits on the embedding
    explorer.filter.add_limit("UMAP1", float(np.median(features["UMAP1"])))
    assert explorer.filter.count.text() == "2 of 4 objects kept."
    assert e.objects().all()  # limits on the embedding itself: not used to choose what is embedded

    # again with one component: PC2 goes
    e.pca_mode.setCurrentIndex(1)
    e.pca_components.setValue(1)
    e.compute()
    _wait(app, lambda: e._worker is None, seconds=30)
    assert "PC2" not in s.layer.features.columns and "PC2" not in s.extra and "PC1" in s.layer.features.columns

    # saving onto a loaded table is asked first; else the tables with the embedding, every row of them
    asked = []
    monkeypatch.setattr(ea, "ask_yes_no", lambda title, text: asked.append(text) or False)
    e.output.value = two_tables[0]
    e.save()
    assert "is a table you loaded" in asked[0] and e._worker is None
    assert len(pd.read_csv(two_tables[0]).columns) == 3  # untouched
    e.output.value = tmp_path / "saved.csv"
    e.save()
    _wait(app, lambda: e._worker is None, seconds=30)
    saved = pd.read_csv(tmp_path / "saved.csv")
    assert saved["label"].tolist() == [5, 3, 0, 3, 8]  # the rows of the tables, in their order
    assert saved[em.INCLUDED].tolist() == [True, True, False, True, True]
    assert np.isnan(saved["UMAP1"][2]) and saved["UMAP1"].notna().sum() == 4
    row = s.table.index[(s.table["label"] == 5)][0]  # label 5 of a: the same coordinates as in the plot
    assert saved["UMAP1"][0] == pytest.approx(s.extra["UMAP1"][0][row])
    assert {"image_path", "labels_path", "source_table", "PC1"} <= set(saved.columns) and "PC2" not in saved.columns
    record = json.loads((tmp_path / "saved.json").read_text())
    assert record["features"] == ["area", "solidity"] and record["settings"]["pca_components"] == 1
    e.output.value = tmp_path / "saved.csv"
    e.save()  # it exists now: asked
    assert "exists" in asked[-1]
