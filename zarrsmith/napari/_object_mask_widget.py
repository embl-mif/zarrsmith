"""napari widget: where the objects of an image are, and the tiles a segmentation would then run on.

It finds the objects as ``zarrsmith object-mask`` does (:mod:`zarrsmith.utils.masks`): every ticked channel
scaled to its noise, added up, blurred and split by Otsu, per timepoint, on a coarse level, so in a moment on
an image of any size. It shows

* **the object mask** over the image, and per timepoint how the objects were found and how much of the image
  they cover;
* **the tiles** of a tiled segmentation that would run (``zarrsmith plan-tiles --objects``): only those
  holding objects, in the box around them (or each object in its own, ``--per_object``), against the tiles
  of the whole image.

A mask of the objects made with another tool (a label OME-Zarr) can be given instead of finding the
objects.

Then **Write mask** writes the mask (for ``plan-tiles --objects``), and the matching commands can be copied.
"""
from __future__ import annotations

import shlex
import traceback

import numpy as np
from napari import current_viewer
from napari.qt.threading import create_worker
from napari.utils.notifications import show_error, show_info
from qtpy.QtCore import Qt, QTimer
from qtpy.QtGui import QGuiApplication
from qtpy.QtWidgets import (
    QCheckBox, QDoubleSpinBox, QHBoxLayout, QLabel, QLineEdit, QListWidget, QListWidgetItem, QPushButton, QSpinBox,
    QVBoxLayout, QWidget,
)

import zarrsmith.microscope_manager as mm
from zarrsmith.utils.masks import (MARGIN, MIN_CONTRAST, SIGMA, describe, mask_level, object_mask, object_mask_to_zarr,
                                   read_object_mask)
from zarrsmith.utils.provenance import run_as
from zarrsmith.utils.visualize import layer_geometry

from ._dataset_helpers import dataset_axes
from ._explorer_widget import (
    _form, add_image_layers, field_path, image_channel_names, image_contrast_limits, path_field, short_name,
    zarr_path,
)
from ._layout import compose_dock, make_button_holder, make_collapsible_toggle, make_section, make_title
from ._output_check import output_allowed

#: Wait this long after a change of the settings before finding the objects again (ms).
DELAY_MS = 300
#: Names of the layers of the widget.
MASK_LAYER, TILES_LAYER = "object mask", "tiles with objects"
#: Default tile size along y and x (voxels of the tiling level), as a Cellpose tile on one GPU.
TILE_SIZE = 1024


# ---------------------------------------------------------------------------
# what the widget runs (no Qt)
# ---------------------------------------------------------------------------

def open_image(path):
    """The intensity OME-Zarr (runs in a background thread): the image and the contrast limits of its channels."""
    image = mm.ZarrManager(str(zarr_path(path)))
    return image, image_contrast_limits(image)


def level_geometry(image, level):
    """``scale`` (and ``units``, ``translate``) of a layer of ``level`` over the image layers, which show level 0
    at the origin: the level is placed by its NGFF translation relative to level 0's. Axes without ``c``."""
    axes = dataset_axes(image)
    geometry = layer_geometry(image.metadata, axes, level, drop_channel=True, translate=True)
    origin = layer_geometry(image.metadata, axes, 0, drop_channel=True, translate=True).get("translate")
    n = len(geometry["scale"])
    translate = geometry.get("translate") or [0.0] * n
    geometry["translate"] = [a - b for a, b in zip(translate, origin or [0.0] * n)]
    return geometry


def plan_with_objects(image, mask, level, tile_size, overlap, per_object=False):
    """``(plans of the tiles with objects, number of tiles of the whole level)`` at ``level``: one plan, or one
    per object with ``per_object``."""
    sizes = {ax: int(tile_size) for ax in "yx" if ax in dataset_axes(image)}
    whole = image.plan_tiles(level, tile_size=sizes, overlap=int(overlap))
    plans = image.plan_tiles(level, tile_size=sizes, overlap=int(overlap), objects=mask, per_object=per_object)
    return (plans if isinstance(plans, list) else [plans]), len(whole.tiles)


def tile_rectangles(image, plans):
    """The y-x rectangles (world coordinates of the image layers) of the tiles of ``plans``."""
    if not plans:
        return []
    geometry = level_geometry(image, plans[0].level)
    axes = dataset_axes(image).replace("c", "")
    scale = dict(zip(axes, geometry["scale"]))
    offset = dict(zip(axes, geometry["translate"]))
    rectangles = []
    for tile in (tile for plan in plans for tile in plan.tiles):
        (y0, y1), (x0, x1) = tile.bounds["y"], tile.bounds["x"]
        corners = [((y - 0.5) * scale["y"] + offset["y"], (x - 0.5) * scale["x"] + offset["x"])
                   for y, x in ((y0, x0), (y1, x1))]
        rectangles.append(np.array(corners))
    return rectangles


def mask_commands(image_path, output, *, level=None, channels=None, sigma=SIGMA, min_contrast=MIN_CONTRAST,
                  margin=MARGIN, tiling_level=0, tile_size=TILE_SIZE, overlap=0, given_mask=None,
                  per_object=False) -> tuple[str, str]:
    """``(zarrsmith object-mask ..., zarrsmith plan-tiles ... --objects ...)`` with these settings; options left
    at their defaults are left out. With ``given_mask`` (a mask made with another tool), there is no
    object-mask command (``""``) and the tiles follow that mask."""
    output = str(output or "OBJECTS.ome.zarr")
    mask = ["zarrsmith", "object-mask", "-i", str(image_path), "-z", output]
    if level is not None:
        mask += ["-lv", str(level)]
    if channels:
        mask += ["-ch", *[str(c) for c in channels]]
    for flag, value, default in (("--sigma", sigma, SIGMA), ("--min_contrast", min_contrast, MIN_CONTRAST),
                                 ("--margin", margin, MARGIN)):
        if value != default:
            mask += [flag, f"{value:g}"]
    tiles = ["zarrsmith", "plan-tiles", "-i", str(image_path), "-oc", "tiles.csv", "-lv", str(tiling_level),
             "-ts", f"y={tile_size};x={tile_size}", "-ov", str(overlap), "--objects", str(given_mask or output)]
    if per_object:
        tiles.append("--per_object")
    return ("" if given_mask else shlex.join(mask)), shlex.join(tiles)


# ---------------------------------------------------------------------------
# widget
# ---------------------------------------------------------------------------

class ObjectMaskPanel(QWidget):
    """The panel: the object mask, the tiles it keeps, and what to do with them."""

    def __init__(self, viewer):
        super().__init__()
        self.viewer = viewer
        self.image = self.mask = self.plan = None
        self.image_layers, self.mask_layer, self.tiles_layer = [], None, None
        self._opener = self._finder = self._writer = None
        self._again = False  # the settings changed while finding the objects: find them again after it
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(DELAY_MS)
        self._timer.timeout.connect(self.find_objects)

        self.image_field = path_field("d", "intensity .ome.zarr")
        self.image_field.changed.connect(lambda *_: self.open())
        self.given_field = path_field("d", "optional: a mask .ome.zarr made with another tool")
        self.given_field.native.setToolTip("A label OME-Zarr covering the image, made with any tool: every "
                                           "non-zero voxel is an object. Instead of finding them here.")
        self.given_field.changed.connect(lambda *_: self._settings_changed())
        self.channels = QListWidget()
        self.channels.setMaximumHeight(90)
        self.channels.setToolTip("The channels added up to find the objects: -ch (default: every channel)")
        self.level = QSpinBox()
        self.level.setToolTip("Pyramid level the objects are found at (a coarse one: fast): -lv")
        self.sigma = QDoubleSpinBox()
        self.sigma.setRange(0, 20)
        self.sigma.setSingleStep(0.5)
        self.sigma.setValue(SIGMA)
        self.sigma.setToolTip("Gaussian blur of the sum of the channels, in voxels of the level: --sigma")
        self.min_contrast = QDoubleSpinBox()
        self.min_contrast.setRange(0, 1000)
        self.min_contrast.setSingleStep(0.5)
        self.min_contrast.setValue(MIN_CONTRAST)
        self.min_contrast.setToolTip("Noise widths the objects must stand above the background (lower: dimmer "
                                     "objects count, but noise may too): --min_contrast")
        self.margin = QSpinBox()
        self.margin.setRange(0, 50)
        self.margin.setValue(MARGIN)
        self.margin.setToolTip("Voxels of the level the mask is widened by: --margin")
        self.mask_info = QLabel("Drop an intensity OME-Zarr on the field.")
        self.mask_info.setWordWrap(True)
        advanced = _form(("Blur", self.sigma), ("Contrast", self.min_contrast), ("Margin", self.margin))
        self.advanced_toggle = make_collapsible_toggle("Finding the objects", [advanced])

        self.tiling_level = QSpinBox()
        self.tiling_level.setToolTip("Pyramid level the segmentation runs at (resolution_level): -lv of plan-tiles")
        self.tile_size = QSpinBox()
        self.tile_size.setRange(16, 1 << 16)
        self.tile_size.setSingleStep(128)
        self.tile_size.setValue(TILE_SIZE)
        self.tile_size.setToolTip("Tile size along y and x, in voxels of the tiling level: -ts")
        self.overlap = QSpinBox()
        self.overlap.setRange(0, 4096)
        self.overlap.setValue(32)
        self.overlap.setToolTip("Overlap between neighbouring tiles: -ov")
        self.per_object = QCheckBox("Tile each object on its own (--per_object)")
        self.per_object.setToolTip("Each object in its own box, so the background between them is "
                                   "not tiled either")
        self.show_tiles = QCheckBox("Show the tiles with objects")
        self.show_tiles.setChecked(True)
        self.tiles_info = QLabel("")
        self.tiles_info.setWordWrap(True)

        self.output = path_field("w", "mask .ome.zarr")
        self.overwrite = QCheckBox("Overwrite output")
        self.write_button = QPushButton("Write mask")
        self.write_button.clicked.connect(self.write)
        self.mask_command, self.tiles_command = QLineEdit(), QLineEdit()
        rows = []
        for line in (self.mask_command, self.tiles_command):
            line.setReadOnly(True)
            copy = QPushButton("Copy")
            copy.clicked.connect(lambda _=False, line=line: self.copy(line))
            row = QWidget()
            layout = QHBoxLayout(row)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.addWidget(line, 1)
            layout.addWidget(copy)
            rows.append(row)

        self.channels.itemChanged.connect(lambda *_: self._settings_changed())
        for spin in (self.level, self.margin):
            spin.valueChanged.connect(lambda *_: self._settings_changed())
        for spin in (self.sigma, self.min_contrast):
            spin.valueChanged.connect(lambda *_: self._settings_changed())
        for spin in (self.tiling_level, self.tile_size, self.overlap):
            spin.valueChanged.connect(lambda *_: self.update_tiles())
        self.show_tiles.toggled.connect(lambda *_: self.update_tiles())
        self.per_object.toggled.connect(lambda *_: self.update_tiles())
        self.output.changed.connect(lambda *_: self._update_commands())

        objects = _form(("Intensity", self.image_field.native), ("Channels", self.channels), ("Level", self.level),
                        ("Or a mask", self.given_field.native))
        tiles = _form(("Tiling level", self.tiling_level), ("Tile size", self.tile_size), ("Overlap", self.overlap),
                      self.per_object, self.show_tiles)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(make_section(make_title("Objects (all ticked channels, found automatically):"), objects,
                                      self.advanced_toggle, advanced, self.mask_info))
        layout.addWidget(make_section(make_title("Tiles a segmentation would run on:"), tiles, self.tiles_info))
        layout.addWidget(make_section(make_title("Use the mask:"),
                                      _form(("Output", self.output.native), self.overwrite),
                                      make_button_holder(self.write_button),
                                      _form(("Mask", rows[0]), ("Tiles", rows[1]))))
        layout.addStretch(1)
        self._enable(False)

    def _enable(self, on):
        for widget in (self.channels, self.level, self.sigma, self.min_contrast, self.margin, self.tiling_level,
                       self.tile_size, self.overlap, self.write_button):
            widget.setEnabled(on)

    # ----------------------------------------------------------------- image
    def open(self):
        path = field_path(self.image_field)
        if not path or self._opener is not None:
            return
        self._enable(False)
        self.mask_info.setText(f"Opening {short_name(path)} ...")
        self._opener = create_worker(open_image, path, _connect={
            "returned": self._opened, "errored": self._failed("open the image", self.mask_info),
            "finished": lambda: setattr(self, "_opener", None)})

    def _opened(self, result):
        image, limits = result
        for layer in [self.mask_layer, self.tiles_layer, *self.image_layers]:
            if layer is not None and layer in self.viewer.layers:
                self.viewer.layers.remove(layer)
        self.mask_layer = self.tiles_layer = None
        self.image, self.mask, self.plan = image, None, None
        self.image_layers = list(add_image_layers(self.viewer, image, short_name(field_path(self.image_field)), limits))
        widgets = (self.channels, self.level, self.tiling_level)
        for widget in widgets:
            widget.blockSignals(True)
        self.channels.clear()
        for name in image_channel_names(image):
            item = QListWidgetItem(name)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked)
            self.channels.addItem(item)
        for spin in (self.level, self.tiling_level):
            spin.setRange(0, len(image.data) - 1)
        self.level.setValue(mask_level(image))
        self.tiling_level.setValue(0)
        for widget in widgets:
            widget.blockSignals(False)
        self._enable(True)
        self.find_objects()

    # ----------------------------------------------------------------- objects
    def ticked_channels(self):
        """The ticked channels by index, or ``None`` when every channel is ticked (or there is no channel axis)."""
        ticked = [i for i in range(self.channels.count())
                  if self.channels.item(i).checkState() == Qt.CheckState.Checked]
        return None if len(ticked) == self.channels.count() or "c" not in dataset_axes(self.image) else ticked

    def settings(self):
        """The options of :func:`~zarrsmith.utils.masks.object_mask` set in the panel."""
        return dict(level=self.level.value(), channels=self.ticked_channels(), sigma=self.sigma.value(),
                    min_contrast=self.min_contrast.value(), margin=self.margin.value())

    def _settings_changed(self):
        self._update_commands()
        if self.image is not None:
            self._timer.start()

    def find_objects(self):
        if self.image is None:
            return
        if self._finder is not None:
            self._again = True
            return
        given = field_path(self.given_field)
        if given:
            self.mask_info.setText(f"Reading the mask {short_name(given)} ...")
            margin = None if self.margin.value() == MARGIN else self.margin.value()  # None: the default rule
            self._finder = create_worker(read_object_mask, given, image=self.image, margin=margin,
                                         _connect={"returned": self._found,
                                                   "errored": self._failed("read the mask", self.mask_info),
                                                   "finished": self._finding_finished})
            return
        settings = self.settings()
        if settings["channels"] == []:
            self.mask_info.setText("Tick at least one channel.")
            return
        self.mask_info.setText(f"Finding the objects at level {settings['level']} ...")
        self._finder = create_worker(object_mask, self.image, **settings, _connect={
            "returned": self._found, "errored": self._failed("find the objects", self.mask_info),
            "finished": self._finding_finished})

    def _found(self, mask):
        self.mask = mask
        geometry = level_geometry(self.image, mask.level)
        data = mask.mask.astype(np.uint8)
        if self.mask_layer is None or self.mask_layer not in self.viewer.layers:
            self.mask_layer = self.viewer.add_labels(data, name=MASK_LAYER, opacity=0.35, **geometry)
        else:
            self.mask_layer.data = data
            for key, value in geometry.items():
                setattr(self.mask_layer, key, value)
        if mask.labels is not None:  # a mask made with another tool
            n = len(np.unique(mask.labels)) - int((mask.labels == 0).any())
            self.mask_info.setText(f"Mask of level {mask.level} of {short_name(field_path(self.given_field))}: "
                                   f"{n} object id(s), covering {100 * float(np.mean(mask.fraction())):.1f} %")
        else:
            self.mask_info.setText(f"Level {mask.level}:\n{describe(mask.record())}")
        self.update_tiles()
        self._update_commands()

    def _finding_finished(self):
        self._finder = None
        if self._again:
            self._again = False
            self.find_objects()

    # ----------------------------------------------------------------- tiles
    def update_tiles(self):
        if self.image is None or self.mask is None:
            return
        try:
            self.plan, total = plan_with_objects(self.image, self.mask, self.tiling_level.value(),
                                                 self.tile_size.value(), self.overlap.value(),
                                                 per_object=self.per_object.isChecked())
        except Exception as error:  # e.g. an image without y and x
            self.tiles_info.setText(f"Could not plan the tiles: {error}")
            return
        kept = sum(len(plan.tiles) for plan in self.plan)
        if kept == 0:
            self.tiles_info.setText(f"No objects: none of the {total} tiles would run.")
        else:
            where = (f"{len(self.plan)} box(es), one per object or group of close objects"
                     if self.per_object.isChecked() else
                     ", ".join(f"{ax} {lo}:{hi}" for ax, (lo, hi) in self.plan[0].roi.items()))
            self.tiles_info.setText(f"{kept} of {total} tiles would run ({100 * kept / max(total, 1):.0f} %), in "
                                    f"{where} (voxels of level {self.plan[0].level}).")
        rectangles = tile_rectangles(self.image, self.plan) if self.show_tiles.isChecked() else []
        if self.tiles_layer is None or self.tiles_layer not in self.viewer.layers:
            if not rectangles:
                return
            self.tiles_layer = self.viewer.add_shapes(rectangles, shape_type="rectangle", name=TILES_LAYER,
                                                      edge_color="yellow", face_color="transparent", edge_width=2)
        else:
            self.tiles_layer.data = []
            if rectangles:
                self.tiles_layer.add_rectangles(rectangles, edge_color="yellow", face_color="transparent",
                                                edge_width=2)
        self._update_commands()

    # ----------------------------------------------------------------- use the mask
    def _update_commands(self):
        if self.image is None:
            return
        settings = self.settings()
        ticked = settings.pop("channels")
        names = image_channel_names(self.image)
        if settings["level"] == mask_level(self.image):
            settings["level"] = None  # the default level
        mask, tiles = mask_commands(field_path(self.image_field), field_path(self.output),
                                    channels=[names[i] for i in ticked] if ticked else None,
                                    tiling_level=self.tiling_level.value(), tile_size=self.tile_size.value(),
                                    overlap=self.overlap.value(), given_mask=field_path(self.given_field) or None,
                                    per_object=self.per_object.isChecked(), **settings)
        self.mask_command.setText(mask)
        self.tiles_command.setText(tiles)

    def copy(self, line):
        QGuiApplication.clipboard().setText(line.text())
        show_info("Copied the command")

    def write(self):
        if self.image is None or self._writer is not None:
            return
        if field_path(self.given_field):
            show_info("The mask is the one given: give it to plan-tiles --objects as it is")
            return
        output = field_path(self.output)
        if not output_allowed(output, overwrite=self.overwrite.isChecked(), sources=[field_path(self.image_field)]):
            return
        self.write_button.setEnabled(False)
        self.mask_info.setText(f"Writing {short_name(output)} ...")
        self._writer = create_worker(  # run_as: the mask's provenance names this widget
            run_as, "napari: Object Mask", object_mask_to_zarr, self.image, output, **self.settings(),
            overwrite=self.overwrite.isChecked(),
            _connect={"returned": lambda record: self._written(record, output),
                      "errored": self._failed("write the mask", self.mask_info), "finished": self._write_finished})

    def _written(self, record, output):
        message = f"Wrote the object mask of level {record['level']} to {output}"
        print(message)
        self.mask_info.setText(f"{message}\n{describe(record)}")
        show_info(message)

    def _write_finished(self):
        self._writer = None
        self.write_button.setEnabled(self.image is not None)

    def _failed(self, what, label):
        def report(error):
            traceback.print_exception(error)
            label.setText(f"Could not {what}: {error}")
            show_error(f"Could not {what}: {error}")
            if self.image is not None:
                self._enable(True)
        return report


def object_mask_widget():
    """The Object Mask dock. It exposes ``dock.panel`` (:class:`ObjectMaskPanel`)."""
    panel = ObjectMaskPanel(current_viewer())
    dock = compose_dock(panel)
    dock.panel = panel
    return dock
