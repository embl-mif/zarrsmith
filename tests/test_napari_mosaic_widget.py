from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("qtpy")
pytest.importorskip("napari")

from qtpy.QtWidgets import QApplication

from zarrsmith.mosaic_manager import MosaicManager, Tile
from zarrsmith.napari import _mosaic_widget as mw


class FakeMosaic(MosaicManager):
    def _scan(self):
        def t(v, x, ch, g):
            return Tile(np.full((8, 16, 16), v, np.uint16), (0, 0, x), (1.0, 1.0, 1.0), ch, g)

        return [t(1, 0, "A", "L"), t(2, 8, "A", "R"), t(3, 0, "B", "L"), t(4, 8, "B", "R")]


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def test_select_tiles_and_groups():
    m = FakeMosaic(".")
    assert mw.group_labels(m) == ["L", "R"]
    assert len(mw.select_tiles(m, ["A"], ["L", "R"])) == 2
    assert [t.channel for t in mw.select_tiles(m, ["A", "B"], ["R"])] == ["A", "B"]
    assert mw.select_tiles(m, [], ["L"]) == []


def test_default_output_names(tmp_path):
    assert mw.default_output(tmp_path, None, (4, 8, 8)).name == f"{tmp_path.name}_3D_ds4-8-8.ome.zarr"
    assert mw.default_output(tmp_path, "max", (4, 8, 8)).name == f"{tmp_path.name}_MIP_ds8-8.ome.zarr"


def test_fuse_kwargs():
    kw = mw.fuse_kwargs(channels=("A",), projection="none (3D)", blend="sum", ds_z=2, ds_y=4,
                        ds_x=4, levels=2, workers=3, overwrite=True)
    assert kw == {"channels": ["A"], "projection": None, "blend": "sum", "ds": (2, 4, 4),
                  "levels": 2, "workers": 3, "overwrite": True}


def test_crop_and_output_dtype_options():
    assert mw.crop_from_text("") is None
    assert mw.crop_from_text("z=0:10;y=5:") == {"z": slice(0, 10), "y": slice(5, None)}
    with pytest.raises(ValueError, match="axis=start:stop"):
        mw.crop_from_text("c=0:2")
    kw = mw.fuse_kwargs(channels=("A",), projection="none (3D)", blend="max", ds_z=1, ds_y=1, ds_x=1, levels=1,
                        workers=0, overwrite=False, crop={"y": slice(0, 4)}, out_dtype="uint16")
    assert kw["crop"] == {"y": slice(0, 4)} and kw["out_dtype"] == "uint16"
    assert "out_dtype" not in mw.fuse_kwargs(channels=("A",), projection="none (3D)", blend="max", ds_z=1, ds_y=1,
                                             ds_x=1, levels=1, workers=0, overwrite=False, out_dtype="auto")
    values = {"channels": ["A"], "groups": ["L"], "projection": "none (3D)", "blend": "max", "ds_z": 1, "ds_y": 1,
              "ds_x": 1, "levels": 1, "workers": 0, "overwrite": False, "crop": " y=0:4 ", "out_dtype": "uint16"}
    row = mw.batch_row(input_path="acq", microscope="micro-reader", output="out.zarr", values=values, all_groups=["L"],
                       skip_ids=[])
    assert row["subset"] == "y=0:4" and row["out_dtype"] == "uint16"
    values.update(crop="", out_dtype="auto")
    row = mw.batch_row(input_path="acq", microscope="micro-reader", output="out.zarr", values=values, all_groups=["L"],
                       skip_ids=[])
    assert row["subset"] == "" and row["out_dtype"] == ""


def test_widget_plan_follows_the_crop(app, tmp_path):
    dock = mw.mosaic_widget()
    dock.state["mosaic"] = FakeMosaic(".")
    dock.populate(dock.state["mosaic"], tmp_path)
    fw = dock.fuse_widget
    fw.ds_z.value, fw.ds_y.value, fw.ds_x.value = 1, 2, 2
    assert "2 ch x 8 x 8 x 12 px" in dock.plan_label.text()
    fw.crop.value = "y=0:4"
    assert "2 ch x 8 x 4 x 12 px" in dock.plan_label.text()
    fw.crop.value = "q=1:2"
    assert "axis=start:stop" in dock.plan_label.text()


def test_widget_populates_and_plans(app, tmp_path):
    dock = mw.mosaic_widget()
    assert not dock.fuse_widget.enabled  # nothing loaded yet

    dock.state["mosaic"] = FakeMosaic(".")
    dock.populate(dock.state["mosaic"], tmp_path)
    fw = dock.fuse_widget
    assert list(fw.channels.value) == ["A", "B"]
    assert fw.blend.value == "sigmoid"
    assert list(dock.show_widget.channels.value) == ["A"]

    fw.ds_z.value, fw.ds_y.value, fw.ds_x.value = 1, 2, 2
    assert "2 ch x 8 x 8 x 12 px" in dock.plan_label.text()
    assert Path(fw.output_path.value).name.endswith("_3D_ds1-2-2.ome.zarr")

    fw.projection.value = "max"
    assert "x 8 x 12 px (cyx)" in dock.plan_label.text()
    assert Path(fw.output_path.value).name.endswith("_MIP_ds2-2.ome.zarr")

    custom = tmp_path / "mine.ome.zarr"
    fw.output_path.value = custom
    fw.ds_y.value = 4  # a user-chosen path is not replaced
    assert Path(fw.output_path.value) == custom


def test_visualize_places_tiles_with_shared_contrast():
    from napari.components import ViewerModel

    m = FakeMosaic(".")
    v = ViewerModel()
    m.visualize(tiles=m.select(channel="A"), viewer=v)
    assert len(v.layers) == 2
    assert tuple(v.layers[1].translate) == (0, 0, 8)
    assert tuple(v.layers[1].scale) == (1, 1, 1)
    assert v.layers[1].data.shape == (8, 16, 16)
    # one contrast for the channel, linked across its tiles
    assert tuple(v.layers[0].contrast_limits) == tuple(v.layers[1].contrast_limits)
    assert tuple(v.layers[0].contrast_limits_range) == (0, 65535)
    v.layers[0].contrast_limits = (0, 500)
    assert tuple(v.layers[1].contrast_limits) == (0, 500)


def test_contrast_limits_sample_tile_centres():
    from zarrsmith.mosaic_manager.mosaic import _centre_block

    assert _centre_block((2079, 1024, 1024), 64) == (slice(1024, 1088), slice(512, 576), slice(512, 576))
    assert _centre_block((8, 16, 16), 64) == (slice(0, 8), slice(0, 16), slice(0, 16))

    rng = np.random.default_rng(0)

    class Noisy(MosaicManager):
        def _scan(self):
            return [Tile(rng.integers(100, 200, (8, 16, 16)).astype(np.uint16), (0, 0, 16 * i),
                         (1.0, 1.0, 1.0), "A") for i in range(10)]

    low, high = Noisy(".").contrast_limits()["A"]
    assert 100 <= low < 110 and 190 < high <= 199


def test_czi_acquisition_is_one_file(tmp_path):
    czi = tmp_path / "scan.czi"
    czi.write_bytes(b"")
    assert mw.folder_of(czi) == czi
    assert mw.default_output(czi, "max", (4, 8, 8)) == tmp_path / "scan_MIP_ds8-8.ome.zarr"
    assert mw.default_output(czi, None, (1, 2, 2), "scene0_TR1") == tmp_path / "scan_3D_ds1-2-2_scene0_TR1.ome.zarr"


def test_the_widget_starts_on_micro_reader():
    dock = mw.mosaic_widget()  # kept: Qt deletes the widgets of a dock nobody holds
    load = dock.load_widget
    assert load.microscope.value == "micro-reader"
    assert load.microscope.choices[0] == "micro-reader"
    assert set(load.microscope.choices) == set(mw.MOSAIC_READERS)


def test_the_readers_are_micro_reader_and_zarr():
    dock = mw.mosaic_widget()
    load = dock.load_widget
    assert list(load.microscope.choices) == ["micro-reader", "zarr"] and load.microscope.value == "micro-reader"
    assert load.input_path.mode.value == "d"


def test_drop_helpers(tmp_path):
    f = tmp_path / "a.json"
    f.write_text("{}")
    assert mw.folder_of(f) == tmp_path
    assert mw.folder_of(tmp_path) == tmp_path
    assert mw.output_for_drop(tmp_path, tmp_path / "x" / "acq_3D_ds4-8-8.ome.zarr") == tmp_path / "acq_3D_ds4-8-8.ome.zarr"
    assert mw.output_for_drop(tmp_path / "y.ome.zarr", Path()) == tmp_path / "y.ome.zarr"
    assert mw.output_for_drop(tmp_path, Path()) == tmp_path / "fused.ome.zarr"


def _drop(file_edit, path):
    from qtpy.QtCore import QMimeData, QPointF, Qt, QUrl
    from qtpy.QtGui import QDropEvent
    from qtpy.QtWidgets import QLineEdit

    data = QMimeData()
    data.setUrls([QUrl.fromLocalFile(str(path))])
    event = QDropEvent(QPointF(2, 2), Qt.DropAction.CopyAction, data,
                       Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier)
    file_edit.native.findChild(QLineEdit).dropEvent(event)
    assert event.isAccepted()


def test_drag_and_drop_on_folder_fields(app, tmp_path):
    dock = mw.mosaic_widget()
    tile_json = tmp_path / "raw" / "stack_1" / "Cam_bottom_00000.json"
    tile_json.parent.mkdir(parents=True)
    tile_json.write_text("{}")

    _drop(dock.load_widget.input_path, tmp_path)
    assert Path(dock.load_widget.input_path.value) == tmp_path
    _drop(dock.load_widget.input_path, tile_json)  # a file stands for its folder
    assert Path(dock.load_widget.input_path.value) == tile_json.parent

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    _drop(dock.fuse_widget.output_path, out_dir)
    assert Path(dock.fuse_widget.output_path.value) == out_dir / "fused.ome.zarr"


def test_contrast_uses_central_tiles_of_each_group():
    from zarrsmith.mosaic_manager.mosaic import _central_tiles

    tiles = [
        Tile(np.zeros((2, 4, 4), np.uint16), (0, 4 * iy, 4 * ix + (100 if g == "R" else 0)), (1.0, 1.0, 1.0), "A", g)
        for g in ("L", "R") for iy in range(3) for ix in range(3)
    ]
    picks = _central_tiles(tiles, 2)
    assert [(t.group, t.origin[1:]) for t in picks] == [("L", (4.0, 4.0)), ("R", (4.0, 104.0))]
    assert len(_central_tiles(tiles, 6)) == 6


def test_skipped_tile_ids_from_layers():
    from napari.components import ViewerModel

    m = FakeMosaic(".")
    for i, t in enumerate(m.tiles):
        t.attrs["stack"] = f"s{i % 2}"
    v = ViewerModel()
    m.visualize(viewer=v, contrast_limits={"A": (0, 10), "B": (0, 10)})
    layers = mw.tile_layers(v.layers, m.path)
    assert len(layers) == 4
    assert mw.skipped_tile_ids(v.layers, v.layers.selection, m.path, None) == []

    layers[1].visible = False                       # A/s1 hidden
    assert mw.skipped_tile_ids(v.layers, v.layers.selection, m.path, "visible") == ["A/s1"]
    assert mw.skipped_tile_ids(v.layers, v.layers.selection, m.path, "visible", all_channels=True) == ["s1"]
    assert m.tiles_by_ids(["s1"]) == [m.tiles[1], m.tiles[3]]

    v.layers.selection = {layers[0], layers[2]}     # only A/s0 and B/s0 selected
    assert mw.skipped_tile_ids(v.layers, v.layers.selection, m.path, "selected") == ["A/s1", "B/s1"]
    # layers of another mosaic are ignored
    assert mw.skipped_tile_ids(v.layers, v.layers.selection, "elsewhere", "visible") == []


def test_batch_csv_export_runs_with_the_cli(app, tmp_path, monkeypatch):
    import sys

    import pandas as pd

    import zarrsmith.microscope_manager as mm
    from zarrsmith.cli import zarrsmith as cli
    from zarrsmith.mosaic_manager import MicroReaderMosaicManager

    from .test_luxendo_mosaic import _write_tile

    acq = tmp_path / "acq"  # one dye, left and right side
    for stack, side, tx in (("1-x00-y00", "L", 0.0), ("2-x00-y00", "R", 20.0)):
        _write_tile(acq / "raw" / f"stack_{stack}_GFP-{side}", "Cam_bottom_00000", f"GFP-{side}", stack,
                    tx, 0.0, 30.0, shape=(8, 16, 16), value=5)

    dock = mw.mosaic_widget()
    dock.load_widget.microscope.value = "micro-reader"
    mosaic = MicroReaderMosaicManager(acq, layout="luxendo", progress=False)
    dock.state["mosaic"] = mosaic
    dock.populate(mosaic, acq)
    fw = dock.fuse_widget
    fw.projection.value = "max"
    fw.ds_z.value, fw.ds_y.value, fw.ds_x.value = 1, 2, 2
    out = tmp_path / "fused.ome.zarr"
    fw.output_path.value = out
    csv = tmp_path / "batch.csv"
    dock.batch_widget.batch_csv_path.value = csv
    dock.batch_widget()
    asked = []
    from zarrsmith.napari import _output_check
    monkeypatch.setattr(_output_check, "ask_yes_no", lambda title, text: asked.append(text) or True)
    dock.batch_widget()                              # same output: asked, appended as _1

    table = pd.read_csv(csv, dtype=str).fillna("")
    assert len(table) == 2 and len(asked) == 1 and "with the same settings" in asked[0]
    assert Path(table["output"][1]).name == "fused_1.ome.zarr"
    row = table.iloc[0]
    assert row["microscope"] == "micro-reader" and row["projection"] == "max"
    assert row["downsample"] == "1 2 2" and row["blend"] == "sigmoid" and row["groups"] == ""

    pd.read_csv(csv).iloc[:1].to_csv(csv, index=False)
    monkeypatch.setattr(sys, "argv", ["zarrsmith", "fuse", "--batch", str(csv)])
    cli.main()
    assert mm.ZarrManager(str(out)).metadata["axes"] == "yx"


def test_a_remote_input_keeps_its_address_and_gets_a_local_output():
    # Path("s3://b/tiles") would be s3:/b/tiles; outputs of a remote input go to the home folder
    assert mw.default_output("s3://b/run/tiles/", "max", (4, 8, 8)) == Path.home() / "tiles_MIP_ds8-8.ome.zarr"
    assert mw.default_output("https://h/b/tile.ome.zarr", None, (1, 2, 2)) == Path.home() / "tile_3D_ds1-2-2.ome.zarr"
    values = {"channels": ["A"], "groups": ["L"], "projection": "none (3D)", "blend": "max",
              "ds_z": 4, "ds_y": 8, "ds_x": 8, "levels": 3, "workers": 4, "overwrite": False}
    row = mw.batch_row(input_path="s3://b/run/tiles", microscope="zarr", output="out.zarr", values=values,
                       all_groups=["L"], skip_ids=[])
    assert row["input"] == "s3://b/run/tiles"


def test_batch_row_groups_and_skips():
    values = {"channels": ["A", "B"], "groups": ["L"], "projection": "none (3D)", "blend": "max",
              "ds_z": 4, "ds_y": 8, "ds_x": 8, "levels": 3, "workers": 4,
              "overwrite": True}
    row = mw.batch_row(input_path="acq", microscope="micro-reader", output="out.zarr", values=values,
                       all_groups=["L", "R"], skip_ids=["A/s1", "s2"])
    assert row["groups"] == "L" and row["skip_tiles"] == "A/s1 s2" and row["projection"] == "none"
    assert row["channels"] == "A B" and row["overwrite"] == "true" and row["downsample"] == "4 8 8"


def test_batch_row_channel_with_space_round_trips(tmp_path, monkeypatch):
    """A channel name with a space ('Alexa 488', Opera) is quoted in the CSV and read back whole."""
    import pandas as pd

    import zarrsmith.cli.zarrsmith as cli

    values ={"channels": ["Alexa 488", "Brightfield"], "groups": ["L"], "projection": "max", "blend": "max",
              "ds_z": 1, "ds_y": 1, "ds_x": 1, "levels": 1, "workers": 1, "overwrite": False}
    row = mw.batch_row(input_path="acq", microscope="micro-reader", output="o.zarr", values=values, all_groups=["L"],
                       skip_ids=[])
    assert row["channels"] == '"Alexa 488" Brightfield'  # double quotes: Excel drops a leading '
    csv = tmp_path / "batch.csv"
    pd.DataFrame([row]).to_csv(csv, index=False)
    seen = {}
    monkeypatch.setattr(cli, "mosaic_convert", lambda **kw: seen.update(kw) or True)
    cli.convert_mosaic_batch(str(csv))
    assert seen["channels"] == ["Alexa 488", "Brightfield"]

    # what Excel leaves of 'Alexa 488' Brightfield: a clear error naming the cell
    pd.DataFrame([dict(row, channels="Alexa 488' Brightfield")]).to_csv(csv, index=False)
    with pytest.raises(ValueError, match="Unbalanced quote in the 'channels' cell"):
        cli.convert_mosaic_batch(str(csv))


def test_widget_leaves_hidden_tiles_blank(app, monkeypatch):
    from napari.components import ViewerModel

    viewer = ViewerModel()  # same layer list and selection as a viewer, without OpenGL
    monkeypatch.setattr(mw, "current_viewer", lambda: viewer)
    dock = mw.mosaic_widget()
    m = FakeMosaic(".")
    for t in m.tiles:  # stack names, as real readers give, so positions match across channels
        t.attrs["stack"] = f"pos-{t.group}"
    dock.state["mosaic"] = m
    dock.populate(m, Path("."))
    m.visualize(viewer=viewer, contrast_limits={"A": (0, 10), "B": (0, 10)})
    fw = dock.fuse_widget
    fw.ds_z.value, fw.ds_y.value, fw.ds_x.value = 1, 1, 1
    assert "left blank" not in dock.plan_label.text()

    fw.tiles_to_fuse.value = "visible layers only"
    mw.tile_layers(viewer.layers, m.path)[0].visible = False
    fw.blend.value = "max"  # any change refreshes the estimate
    assert "1 tile(s) left blank" in dock.plan_label.text()
    fw.skip_all_channels.value = True               # same position in channel B too
    assert "2 tile(s) left blank" in dock.plan_label.text()
    assert "x 8 x 16 x 24 px" in dock.plan_label.text()  # output keeps its full size

    fw.skip_all_channels.value = False
    fw.tiles_to_fuse.value = "selected layers only"
    viewer.layers.selection = set(mw.tile_layers(viewer.layers, m.path)[:3])  # 3 of the 4 tiles
    assert "1 tile(s) left blank" in dock.plan_label.text()


def test_apply_display_windows():
    from napari.components import ViewerModel

    from zarrsmith.utils.display_window import apply_display_windows

    v = ViewerModel()
    v.add_image(np.zeros((4, 4), np.uint16))
    v.add_image(np.zeros((4, 4), np.uint16))
    apply_display_windows(v.layers, [(100.0, 1200.0), (5.0, 50.0)])
    assert tuple(v.layers[0].contrast_limits) == (100.0, 1200.0)
    assert tuple(v.layers[1].contrast_limits) == (5.0, 50.0)
    assert tuple(v.layers[0].contrast_limits_range) == (0, 65535)


def _stacked_mosaic():
    """FakeMosaic with stack names: s0 at x 0..16, s1 at x 8..24, in channels A and B."""
    m = FakeMosaic(".")
    for i, t in enumerate(m.tiles):
        t.attrs["stack"] = f"s{i % 2}"
    return m


def test_tile_map_picks_stack_positions():
    from napari.components import ViewerModel

    m = _stacked_mosaic()
    fp = mw.tile_footprints(m)
    assert list(fp) == ["s0", "s1"]  # one rectangle per position, shared by both channels
    assert fp["s1"].tolist() == [[0, 8], [16, 24]]

    v = ViewerModel()
    m.visualize(viewer=v, contrast_limits={"A": (0, 10), "B": (0, 10)})
    layer = mw.add_tile_map(v, m)
    assert v.layers.extent.units is not None  # same units as the tile layers (no napari warning)
    assert mw.find_tile_map(v.layers, m.path) is layer and mw.find_tile_map(v.layers, "elsewhere") is None
    assert mw.picked_stack_ids(layer) == ["s0", "s1"]
    assert mw.picked_stack_ids(None) is None

    assert mw.toggle_tile_at(layer, (0, 4, 20)) == "s1"      # 3D cursor position, 2D map
    assert mw.picked_stack_ids(layer) == ["s0"]
    assert mw.picked_tiles(m, m.tiles, ["s0"]) == [m.tiles[0], m.tiles[2]]
    assert mw.picked_tiles(m, m.tiles, None) == m.tiles
    assert not np.allclose(layer.face_color[0], layer.face_color[1])  # unpicked looks different
    assert mw.toggle_tile_at(layer, (0, 100, 100)) is None   # no tile there
    assert mw.toggle_tile_at(layer, (0, 4, 20)) == "s1"
    assert mw.picked_stack_ids(layer) == ["s0", "s1"]

    # the map cannot be edited, also after switching to 3D and back
    assert not layer.editable
    v.dims.ndisplay = 3
    v.dims.ndisplay = 2
    assert not layer.editable

    # loading again replaces the map
    assert mw.add_tile_map(v, m) is not layer and sum(lay.name.startswith(mw.TILE_MAP) for lay in v.layers) == 1


class _Click:
    """Minimal napari mouse event for the viewer drag callbacks."""

    def __init__(self, position, pos=(10, 10), modifiers=()):
        self.position, self.pos, self.button, self.type = position, np.array(pos), 1, "mouse_press"
        self.modifiers = list(modifiers)


def _press(viewer, event, moves=(), to=None, before_release=None):
    """Press, move through canvas positions ``moves`` (ending at world position ``to``), release.

    ``before_release()`` runs after the moves, while the button is still down.
    """
    gens = [cb(viewer, event) for cb in viewer.mouse_drag_callbacks]
    gens = [g for g in gens if g is not None and next(g, StopIteration) is not StopIteration]
    for pos in moves:
        event.type, event.pos = "mouse_move", np.array(pos)
        if to is not None:
            event.position = to
        for g in gens:
            next(g, None)
    if before_release is not None:
        before_release()
    event.type = "mouse_release"
    for g in gens:
        next(g, None)


def test_widget_fuses_and_exports_picked_tiles_only(app, monkeypatch):
    from napari.components import ViewerModel

    viewer = ViewerModel()
    monkeypatch.setattr(mw, "current_viewer", lambda: viewer)
    dock = mw.mosaic_widget()
    m = _stacked_mosaic()
    dock.state["mosaic"] = m
    dock.populate(m, Path("."))
    layer = mw.find_tile_map(viewer.layers, m.path)
    assert layer is not None
    fw = dock.fuse_widget
    fw.ds_z.value, fw.ds_y.value, fw.ds_x.value = 1, 1, 1
    assert "x 8 x 16 x 24 px" in dock.plan_label.text()

    _press(viewer, _Click((0, 4, 20)), moves=[(30, 30)])  # a drag pans: nothing picked
    assert mw.picked_stack_ids(layer) == ["s0", "s1"]
    _press(viewer, _Click((0, 4, 20)), moves=[(11, 11)])  # a click with a little jitter
    assert mw.picked_stack_ids(layer) == ["s0"]
    assert "x 8 x 16 x 16 px" in dock.plan_label.text()   # the output fits the picked tiles

    viewer.dims.ndisplay = 3                               # no picking in 3D
    _press(viewer, _Click((0, 4, 20)))
    assert mw.picked_stack_ids(layer) == ["s0"]
    viewer.dims.ndisplay = 2

    values = {name: getattr(fw, name).value for name in
              ("channels", "groups", "projection", "blend", "ds_z", "ds_y", "ds_x", "levels", "workers", "overwrite")}
    row = mw.batch_row(input_path="acq", microscope="micro-reader", output="out.zarr", values=values,
                       all_groups=["L", "R"], skip_ids=[], picked=["s0"], all_stacks={"s0", "s1"})
    assert row["tiles"] == "s0"
    row = mw.batch_row(input_path="acq", microscope="micro-reader", output="out.zarr", values=values,
                       all_groups=["L", "R"], skip_ids=[], picked=["s0", "s1"], all_stacks={"s0", "s1"})
    assert row["tiles"] == ""                             # every tile: the default


def test_tile_map_box_selection(app, monkeypatch):
    from napari.components import ViewerModel

    class Grid(MosaicManager):  # 3 x 3 tiles of 10 um, overlapping by 2 um
        def _scan(self):
            return [Tile(np.zeros((2, 10, 10), np.uint16), (0, 8 * iy, 8 * ix), (1.0, 1.0, 1.0), "A",
                         attrs={"stack": f"y{iy}x{ix}"}) for iy in range(3) for ix in range(3)]

    viewer = ViewerModel()
    monkeypatch.setattr(mw, "current_viewer", lambda: viewer)
    dock = mw.mosaic_widget()
    m = Grid(".")
    dock.state["mosaic"] = m
    dock.populate(m, Path("."))
    layer = mw.find_tile_map(viewer.layers, m.path)
    fw = dock.fuse_widget
    fw.ds_z.value, fw.ds_y.value, fw.ds_x.value = 1, 1, 1
    # a box inside the first tile also touches the 2 um overlaps of its neighbours (from 8 um)
    assert mw.tiles_in_box(layer, (0, 0, 0), (0, 9, 9)) == [0, 1, 3, 4]
    assert mw.tiles_in_box(layer, (0, 1, 1), (0, 7, 7)) == [0]

    def box_layers():
        return [lay for lay in viewer.layers if lay.metadata.get("mosaic_drag_box")]

    viewer.layers.selection = {viewer.layers[0]}
    seen = {}
    _press(viewer, _Click((0, 0, 0), modifiers=["Control"]), moves=[(30, 30), (60, 60)], to=(0, 9, 9),
           before_release=lambda: seen.update(boxes=[lay.data[0].copy() for lay in box_layers()],
                                              selection=set(viewer.layers.selection),
                                              picked=mw.picked_stack_ids(layer)))
    assert len(seen["boxes"]) == 1                                 # one box, drawn while dragging
    assert seen["boxes"][0].min(axis=0).tolist() == [0, 0] and seen["boxes"][0].max(axis=0).tolist() == [9, 9]
    assert seen["selection"] == {viewer.layers[0]}                 # the layer selection is unchanged
    assert len(seen["picked"]) == 9                                # applied on release only
    assert box_layers() == []                                      # and removed on release
    assert mw.picked_stack_ids(layer) == ["y0x2", "y1x2", "y2x0", "y2x1", "y2x2"]
    assert "x 2 x 26 x 26 px" in dock.plan_label.text()     # still the full extent (corner tiles)
    _press(viewer, _Click((0, 0, 0), modifiers=["Shift"]), moves=[(60, 60)], to=(0, 6, 22))
    assert mw.picked_stack_ids(layer) == ["y0x0", "y0x1", "y0x2", "y1x2", "y2x0", "y2x1", "y2x2"]
    _press(viewer, _Click((0, 15, 15), modifiers=["Shift"]))  # Shift + click picks one tile
    assert "y1x1" in mw.picked_stack_ids(layer) and len(mw.picked_stack_ids(layer)) == 8
    _press(viewer, _Click((0, 15, 15), modifiers=["Shift"]))  # ... and does not toggle it
    assert len(mw.picked_stack_ids(layer)) == 8
    _press(viewer, _Click((0, 15, 15), modifiers=["Control"]))  # Ctrl + click unpicks it
    assert "y1x1" not in mw.picked_stack_ids(layer)
    _press(viewer, _Click((0, 0, 0), modifiers=["Alt"]), moves=[(60, 60)], to=(0, 26, 26))  # Alt: zoom
    assert len(mw.picked_stack_ids(layer)) == 7


def test_show_tiles_follows_picks_and_keeps_contrast(app, monkeypatch):
    from napari.components import ViewerModel

    viewer = ViewerModel()
    monkeypatch.setattr(mw, "current_viewer", lambda: viewer)
    dock = mw.mosaic_widget()
    m = _stacked_mosaic()
    monkeypatch.setattr(m, "contrast_limits", lambda *a, **k: pytest.fail("no contrast estimation"))
    dock.state["mosaic"] = m
    dock.populate(m, Path("."))
    dock.show_widget.channels.value = ["A", "B"]
    dock.show_widget()
    shown = mw.tile_layers(viewer.layers, m.path)
    assert len(shown) == 4 and viewer.layers[-1].name == mw.TILE_MAP  # the map stays on top
    assert tuple(shown[0].contrast_limits) == (0, 65535)              # full range: nothing read
    shown[0].contrast_limits = (0, 500)                               # linked: every A tile

    layer = mw.find_tile_map(viewer.layers, m.path)
    mw.toggle_tile_at(layer, (0, 4, 20))                              # unpick s1
    dock.show_widget()
    shown = mw.tile_layers(viewer.layers, m.path)
    assert [lay.metadata["mosaic_tile_id"] for lay in shown] == ["A/s0", "B/s0"]
    assert tuple(shown[0].contrast_limits) == (0, 500) and tuple(shown[1].contrast_limits) == (0, 65535)
    assert mw.find_tile_map(viewer.layers, m.path) is layer


class TwoFieldMosaic(MosaicManager):
    """One channel, two separate fields: stacks s0/s1 (x 0..24) and s2 (x 100..116)."""

    def _scan(self):
        def t(x, stack):
            return Tile(np.full((8, 16, 16), 7, np.uint16), (0, 0, x), (1.0, 1.0, 1.0), "A", None,
                        attrs={"stack": stack})

        return [t(0, "s0"), t(8, "s1"), t(100, "s2")]


def test_select_tiles_by_field():
    m = TwoFieldMosaic(".")
    assert m.fields == ["field0", "field1"]
    assert [t.attrs["stack"] for t in mw.select_tiles(m, ["A"], [mw.NO_GROUP], ["field1"])] == ["s2"]
    assert len(mw.select_tiles(m, ["A"], [mw.NO_GROUP])) == 3  # no field filter
    assert "field1: 1 stack position(s): s2" in mw.field_summary(m)
    assert mw.field_summary(FakeMosaic(".")) == ""
    assert mw.stack_fields(m) == {"s0": "field0", "s1": "field0", "s2": "field1"}


def test_widget_selects_first_field_and_refuses_several(app, tmp_path):
    dock = mw.mosaic_widget()
    m = TwoFieldMosaic(".")
    dock.state["mosaic"] = m
    dock.populate(m, tmp_path)
    fw = dock.fuse_widget
    assert list(fw.fields.choices) == ["field0", "field1"] and list(fw.fields.value) == ["field0"]
    assert list(dock.show_widget.fields.value) == ["field0"]
    fw.ds_z.value = fw.ds_y.value = fw.ds_x.value = 1
    assert "separate fields" not in dock.plan_label.text()
    assert "x 16 x 24 px" in dock.plan_label.text()  # the output fits field0
    assert Path(fw.output_path.value).name.endswith("_field0.ome.zarr")

    fw.fields.value = ["field1"]
    assert "x 16 x 16 px" in dock.plan_label.text()  # the output fits field1
    assert Path(fw.output_path.value).name.endswith("_field1.ome.zarr")
    assert dock.plan_warning.isHidden()

    # several fields: an error in the warning color, neither fused nor appended to the batch CSV
    fw.fields.value = ["field0", "field1"]
    assert "2 separate fields (field0, field1) cannot be fused" in dock.plan_warning.text()
    assert not dock.plan_warning.isHidden() and "#e8a33d" in dock.plan_warning.styleSheet()
    assert "ERROR" not in dock.plan_label.text() and "x 16 x" in dock.plan_label.text()  # the size stays grey
    fw.output_path.value = tmp_path / "both.ome.zarr"
    fw()
    assert not (tmp_path / "both.ome.zarr").exists()
    dock.batch_widget.batch_csv_path.value = tmp_path / "batch.csv"
    dock.batch_widget()
    assert not (tmp_path / "batch.csv").exists()


def test_each_selected_field_gets_its_own_batch_row(app, tmp_path):
    import pandas as pd

    dock = mw.mosaic_widget()
    m = TwoFieldMosaic(".")
    dock.state["mosaic"] = m
    dock.populate(m, tmp_path)
    fw = dock.fuse_widget
    assert dock.batch_widget.batch_csv_path.value is None  # never filled in on load
    fw.fields.value = ["field0", "field1"]
    csv = tmp_path / "batch.csv"
    dock.batch_widget.batch_csv_path.value = csv
    dock.append_each_field()
    table = pd.read_csv(csv, dtype=str).fillna("")
    assert table["fields"].tolist() == ["field0", "field1"]
    assert [Path(o).name.endswith(f"_{f}.ome.zarr") for o, f in zip(table["output"], table["fields"])] == [True] * 2
    assert list(fw.fields.value) == ["field0", "field1"]  # the selection is given back

    # a typed output: one per field, named after it
    fw.output_path.value = tmp_path / "mine.ome.zarr"
    dock.append_each_field()
    outputs = [Path(o).name for o in pd.read_csv(csv, dtype=str)["output"]]
    assert outputs[2:] == ["mine_field0.ome.zarr", "mine_field1.ome.zarr"]


def test_batch_row_fields():
    values = {"channels": ["A"], "groups": ["L"], "fields": ["field1"], "projection": "max", "blend": "max",
              "ds_z": 1, "ds_y": 2, "ds_x": 2, "levels": 1, "workers": 1, "overwrite": False}
    row = mw.batch_row(input_path="acq", microscope="micro-reader", output="o.zarr", values=values,
                       all_groups=["L"], skip_ids=[], all_fields=["field0", "field1"])
    assert row["fields"] == "field1"
    # an empty cell means the first field, so it is only left empty for a single-field mosaic
    values["fields"] = ["field0"]
    row = mw.batch_row(input_path="acq", microscope="micro-reader", output="o.zarr", values=values,
                       all_groups=["L"], skip_ids=[], all_fields=["field0", "field1"])
    assert row["fields"] == "field0"
    row = mw.batch_row(input_path="acq", microscope="micro-reader", output="o.zarr", values=values,
                       all_groups=["L"], skip_ids=[], all_fields=["field0"])
    assert row["fields"] == ""
    assert "fields" in mw.MOSAIC_BATCH_COLUMNS


def test_batch_row_flatfield():
    values = {"channels": ["A"], "groups": ["L"], "projection": "max", "blend": "max",
              "ds_z": 1, "ds_y": 2, "ds_x": 2, "levels": 1, "workers": 1, "overwrite": False}
    common = dict(input_path="acq", output="o.zarr", values=values, all_groups=["L"], skip_ids=[])
    assert mw.batch_row(microscope="micro-reader", **common)["flatfield"] == ""  # reader without the option
    assert mw.batch_row(microscope="micro-reader", flatfield=False, **common)["flatfield"] == "false"
    assert mw.batch_row(microscope="micro-reader", flatfield=True, **common)["flatfield"] == "true"
    assert "flatfield" in mw.MOSAIC_BATCH_COLUMNS


def test_widget_with_two_cameras(app, tmp_path, monkeypatch):
    """MuVi SPIM: cameras are offered, the tile map has one rectangle per stack, the
    transforms are written (or only written) and a transforms file places the tiles."""
    import json

    import pandas as pd
    from napari.components import ViewerModel

    from zarrsmith.mosaic_manager import MicroReaderMosaicManager, load_transforms

    from .test_muvi_fusion import _muvi

    viewer = ViewerModel()
    monkeypatch.setattr(mw, "current_viewer", lambda: viewer)
    acq = _muvi(tmp_path)
    m = MicroReaderMosaicManager(acq, layout="luxendo", progress=False)
    dock = mw.mosaic_widget()
    dock.state["mosaic"] = m
    dock.populate(m, acq)
    fw = dock.fuse_widget
    assert mw.camera_labels(m) == ["left", "right"]
    assert list(fw.cameras.value) == ["left", "right"] and not fw.cameras.native.isHidden()
    tile_map = mw.find_tile_map(viewer.layers, m.path)
    assert sorted(tile_map.features["stack"]) == ["0-x00-y00", "0-x01-y00", "1"]  # not one per camera
    fw.ds_z.value, fw.ds_y.value, fw.ds_x.value = 1, 1, 1
    assert "2 cameras (blended along z, right -> left)" in dock.plan_label.text()
    fw.cameras.value = ["left"]
    assert "cameras" not in dock.plan_label.text()
    fw.cameras.value = ["left", "right"]

    out = tmp_path / "w.ome.zarr"
    fw.output_path.value = out
    fw.transforms_only.value = True
    fw()  # writes the transforms, fuses nothing
    transforms = tmp_path / "w.transforms.json"
    assert transforms.is_file() and not out.exists()
    doc = load_transforms(transforms)
    assert {e["id"] for e in doc["tiles"]} >= {"DAPI/0-x00-y00/left", "DAPI/0-x00-y00/right"}

    # a transforms file moves the tiles, clearing it puts them back
    moved = next(e for e in doc["tiles"] if e["id"] == "DAPI/0-x01-y00/right")
    moved["translation"][1] += 1.0
    edited = tmp_path / "edited.transforms.json"
    edited.write_text(json.dumps(doc))
    fw.transforms_file.value = edited
    tile = m.tiles_by_ids(["DAPI/0-x01-y00/right"])[0]
    assert tile.attrs.get("transform_method") == "stage" and dock.state["transforms"] == edited
    fw.transforms_file.value = Path()
    assert "transform_method" not in tile.attrs and dock.state["transforms"] is None

    fw.transforms_file.value = edited
    fw.cameras.value = ["right"]
    csv = tmp_path / "b.csv"
    dock.batch_widget.batch_csv_path.value = csv
    dock.batch_widget()
    row = pd.read_csv(csv, dtype=str).fillna("").iloc[0]
    assert row["cameras"] == "right" and row["transforms"] == str(edited) and row["transforms_only"] == "true"


def test_batch_row_cameras_and_transforms(tmp_path):
    values = {"channels": ["A"], "groups": ["(none)"], "cameras": ["left", "right"], "projection": "none (3D)",
              "blend": "sigmoid", "ds_z": 1, "ds_y": 1, "ds_x": 1, "levels": 1, "workers": 1,
              "overwrite": False, "transforms": Path(), "transforms_only": False}
    row = mw.batch_row(input_path="acq", microscope="micro-reader", output="o.zarr", values=values,
                       all_groups=["(none)"], skip_ids=[], all_cameras=["left", "right"])
    assert row["cameras"] == "" and row["transforms"] == "" and row["transforms_only"] == ""
    assert mw.transforms_choice(Path()) is None and mw.transforms_choice(tmp_path / "missing.json") is None


def test_batch_row_register_cameras():
    values = {"channels": ["A", "B"], "groups": ["(none)"], "cameras": ["left", "right"], "projection": "none (3D)",
              "blend": "sigmoid", "ds_z": 1, "ds_y": 1, "ds_x": 1, "levels": 1, "workers": 1,
              "overwrite": False, "transforms": Path(), "transforms_only": False}
    common = dict(input_path="acq", microscope="micro-reader", output="o.zarr", all_groups=["(none)"], skip_ids=[],
                  all_cameras=["left", "right"])
    row = mw.batch_row(values=values, **common)  # no registration options (single camera mosaic)
    assert row["register_cameras"] == row["register_model"] == row["register_channel"] == ""
    off = {**values, "register_cameras": False, "register_model": "rigid", "register_channel": "A"}
    assert mw.batch_row(values=off, **common)["register_cameras"] == ""
    on = {**off, "register_cameras": True}
    row = mw.batch_row(values=on, **common)
    assert (row["register_cameras"], row["register_model"], row["register_channel"]) == ("true", "rigid", "A")
    row = mw.batch_row(values={**on, "register_model": "translation", "register_channel": "all"}, **common)
    assert (row["register_model"], row["register_channel"]) == ("translation", "all")
    for column in ("register_cameras", "register_model", "register_channel"):
        assert column in mw.MOSAIC_BATCH_COLUMNS
    assert mw.register_options(register_cameras=True, register_model="rigid", register_channel="A",
                               reference_timepoint=2) == {"model": "rigid", "reference_channel": "A",
                                                          "reference_timepoint": 2}
    assert mw.register_options(register_cameras=False, register_model="rigid", register_channel="A") is None


def _own_enabled(widget, parent) -> bool:
    """Enabled as set on the widget itself (the parent section may be disabled)."""
    return widget.native.isEnabledTo(parent.native)


class _SyncWorker:
    """Stands in for the napari thread worker: runs at ``start()``, in this thread."""

    def __init__(self, fn, *args, **kwargs):
        self.call, self.done, self.failed = (fn, args, kwargs), [], []
        self.returned = type("S", (), {"connect": lambda _, f: self.done.append(f)})()
        self.errored = type("S", (), {"connect": lambda _, f: self.failed.append(f)})()

    def start(self):
        fn, args, kwargs = self.call
        try:
            result = fn(*args, **kwargs)
        except Exception as e:  # pragma: no cover - reported like the real worker
            for f in self.failed:
                f(e)
            raise
        for f in self.done:
            f(result)


@pytest.mark.slow
def test_widget_registers_cameras(app, tmp_path, monkeypatch):
    """MuVi SPIM: the registration options appear with two cameras, run before the
    fusion (here: before writing the transforms), go to the batch CSV, and the tiles go
    back to the stage positions afterwards."""
    import functools

    import pandas as pd
    from napari.components import ViewerModel

    from zarrsmith.mosaic_manager import MicroReaderMosaicManager, load_transforms
    from zarrsmith.mosaic_manager import registration
    from zarrsmith.mosaic_manager.registration import AffineArray

    from .test_muvi_registration import OPTS, _blobs, _right_of
    from .test_muvi_fusion import _muvi

    viewer = ViewerModel()
    monkeypatch.setattr(mw, "current_viewer", lambda: viewer)
    monkeypatch.setattr(mw, "_fuse_worker", lambda *a, **k: _SyncWorker(mw.run_fusion, *a, **k))
    # the synthetic stack is small: the fine block settings of the registration tests
    monkeypatch.setattr(registration, "estimate_camera_registration",
                        functools.partial(registration.estimate_camera_registration, **OPTS))

    dock = mw.mosaic_widget()
    fake = FakeMosaic(".")
    dock.state["mosaic"] = fake
    dock.populate(fake, Path("."))
    fw = dock.fuse_widget
    assert fw.register_cameras.native.isHidden()  # one camera: nothing to register

    left = _blobs()
    acq = _muvi(tmp_path, left=left, right=_right_of(left))
    m = MicroReaderMosaicManager(acq, layout="luxendo", progress=False)
    dock.state["mosaic"] = m
    dock.populate(m, acq)
    assert not fw.register_cameras.native.isHidden() and not fw.register_cameras.value
    assert fw.register_channel.value == m.channels[0] and not _own_enabled(fw.register_model, fw)
    assert list(fw.register_channel.choices) == ["all", *m.channels]
    fw.fields.value = ["field1"]
    fw.ds_z.value, fw.ds_y.value, fw.ds_x.value = 1, 1, 1
    fw.register_cameras.value = True
    assert _own_enabled(fw.register_model, fw) and "registered on the images first (rigid" in dock.plan_label.text()
    fw.register_channel.value = "DAPI"

    out = tmp_path / "reg.ome.zarr"
    fw.output_path.value = out
    fw.transforms_only.value = True
    fw()  # registers, then writes the transforms
    doc = load_transforms(tmp_path / "reg.transforms.json")
    right = [e for e in doc["tiles"] if e["camera"] == "right"]
    assert right and all(e["method"] == "registration" and "grid" in e["registration"] for e in right)
    assert all(e["method"] == "stage" for e in doc["tiles"] if e["camera"] == "left")
    tile = m.tiles_by_ids(["GFP/1/right"])[0]
    assert isinstance(tile.data, AffineArray) and dock.state["registered"]

    csv = tmp_path / "b.csv"
    dock.batch_widget.batch_csv_path.value = csv
    dock.batch_widget()
    row = pd.read_csv(csv, dtype=str).fillna("").iloc[0]
    assert (row["register_cameras"], row["register_model"], row["register_channel"]) == ("true", "rigid", "DAPI")
    # any later use of the tiles (here the batch export's size estimate) undoes the registration
    assert not isinstance(tile.data, AffineArray) and not dock.state["registered"]


@pytest.mark.slow
def test_run_fusion_registers_then_fuses(tmp_path):
    import functools

    from zarrsmith.mosaic_manager import MicroReaderMosaicManager, load_transforms
    from zarrsmith.mosaic_manager import registration

    from .test_muvi_registration import OPTS, _blobs, _right_of
    from .test_muvi_fusion import _muvi

    left = _blobs()
    m = MicroReaderMosaicManager(_muvi(tmp_path, left=left, right=_right_of(left)), layout="luxendo", progress=False)
    tiles = m.field_tiles("field1")
    register = {"model": "translation", "reference_channel": "DAPI", **OPTS}
    out = tmp_path / "f.ome.zarr"
    zm, regs = mw.run_fusion(m, tiles, out, {"ds": (1, 2, 2), "projection": "max", "tile_id": m.tile_id},
                             register=register)
    assert list(regs) == [("1", 0, None, "right", "DAPI")] and zm.metadata["axes"] == "cyx"
    entry = next(e for e in load_transforms(tmp_path / "f.transforms.json")["tiles"] if e["id"] == "DAPI/1/right")
    assert entry["method"] == "registration"


def test_tile_contrast_is_linked_per_channel_in_linear_time():
    """Changing the contrast or gamma of one tile changes the tiles of its channel, not the others;
    one connection per layer (napari's link_layers connects every pair: 20 s for 400 tiles)."""
    import time

    import dask.array as da
    from napari.components import ViewerModel

    from zarrsmith.mosaic_manager.mosaic import _link_layers

    viewer = ViewerModel()
    data = da.zeros((2, 8, 8), dtype=np.uint16)
    gfp = [viewer.add_image(data, contrast_limits=(0, 65535)) for _ in range(300)]
    dapi = [viewer.add_image(data, contrast_limits=(0, 65535)) for _ in range(3)]
    start = time.perf_counter()
    _link_layers([gfp, dapi])
    assert time.perf_counter() - start < 1.0
    gfp[5].contrast_limits = (10, 500)
    gfp[7].gamma = 0.5
    assert all(list(layer.contrast_limits) == [10, 500] and layer.gamma == 0.5 for layer in gfp)
    assert all(list(layer.contrast_limits) == [0, 65535] and layer.gamma == 1 for layer in dapi)
    viewer.layers.remove(gfp[0])  # a removed layer is skipped, not kept alive
    gfp[1].contrast_limits = (20, 600)
    assert list(gfp[-1].contrast_limits) == [20, 600]
