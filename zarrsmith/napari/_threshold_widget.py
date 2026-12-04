"""napari widget to choose the settings of ``zarrsmith threshold`` while seeing them, on images of any size.

Otsu thresholding has two steps that are kept apart here, as in :mod:`zarrsmith.utils.labels`:

* **the threshold** is global: the Otsu value of the whole channel (at an ``Otsu level``, computed chunk by
  chunk in the background, once per channel and level) times a factor;
* **the objects** are local: connected components of the voxels above it.

So the widget shows

* **the mask** of the whole image, on every pyramid level, computed lazily by napari for the tiles in view
  only: it follows a change of the factor at once, at any zoom, on any size of image;
* **the labels of the view**: the objects of the visible region at the ``labelling level``, with the threshold
  of the whole image (so as the whole image would be segmented; objects are cut at the border of the view),
  updated as the view moves while it holds at most :data:`MAX_VIEW_VOXELS` voxels.

Then **Write whole image** or **Write the view** writes the labels exactly as ``zarrsmith threshold`` does
(the threshold used is recorded in the output), and the matching command can be copied.
"""
from __future__ import annotations

import math
import shlex
import traceback
from pathlib import Path

import dask.array as da
import numpy as np
from napari import current_viewer
from napari.qt.threading import create_worker
from napari.utils.notifications import show_error, show_info
from qtpy.QtCore import QTimer
from qtpy.QtGui import QGuiApplication
from qtpy.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QHBoxLayout, QLabel, QLineEdit, QPushButton, QSpinBox, QVBoxLayout,
    QWidget,
)

import zarrsmith.microscope_manager as mm
from zarrsmith.utils.labels import (format_roi, otsu_thresholds, resolve_channel, threshold_cutoffs, threshold_region,
                                    threshold_to_zarr)
from zarrsmith.utils.provenance import run_as
from zarrsmith.utils.visualize import layer_geometry

from ._dataset_helpers import dataset_axes
from ._explorer_widget import (
    _form, add_image_layers, field_path, image_channel_names, image_contrast_limits, path_field, short_name,
    zarr_path,
)
from ._layout import compose_dock, make_button_holder, make_section, make_title
from ._output_check import output_allowed

#: The Otsu level starts at the finest level with at most this many voxels per channel and timepoint.
OTSU_VOXELS = 2e7
#: The view is labelled only when it holds at most this many voxels at the labelling level.
MAX_VIEW_VOXELS = 3e7
#: Wait this long after a change (settings, pan, zoom) before labelling the view (ms).
DELAY_MS = 300
#: Names of the layers of the widget.
MASK_LAYER, VIEW_LAYER = "threshold mask", "threshold labels (view)"


# ---------------------------------------------------------------------------
# what the widget runs (no Qt)
# ---------------------------------------------------------------------------

def open_image(path):
    """The intensity OME-Zarr (runs in a background thread): the image and the contrast limits of its channels.
    An image without a channel axis is one channel."""
    image = mm.ZarrManager(str(zarr_path(path)))
    return image, image_contrast_limits(image)


def coarse_level(image, max_voxels=OTSU_VOXELS) -> int:
    """The finest level with at most ``max_voxels`` voxels per channel and timepoint (else the coarsest)."""
    axes = dataset_axes(image)
    for level, data in enumerate(image.data):
        if np.prod([n for ax, n in zip(axes, data.shape) if ax in "zyx"]) <= max_voxels:
            return level
    return len(image.data) - 1


def mask_levels(image, channel, cutoffs):
    """The mask (1 above the threshold) of one channel on every level, lazily: dask arrays without the channel
    axis, the threshold of each timepoint applied to it."""
    axes = dataset_axes(image)
    n_channels = int(image.data[0].shape[axes.index("c")]) if "c" in axes else 1
    c = resolve_channel(channel, image.metadata.get("channel_names"), n_channels)
    out_axes = axes.replace("c", "")
    levels = []
    for data in image.data:
        plane = da.asarray(data)[tuple(c if ax == "c" else slice(None) for ax in axes)]
        if "t" in out_axes:
            shape = [1] * len(out_axes)
            shape[out_axes.index("t")] = len(cutoffs)
            levels.append((plane > np.asarray(cutoffs).reshape(shape)).astype(np.uint8))
        else:
            levels.append((plane > cutoffs[0]).astype(np.uint8))
    return levels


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


def view_roi(image, level, center, size):
    """The region of ``level`` (``{"y": (start, stop), "x": (start, stop)}``, voxels) under a 2D view of the
    image layers centred on ``center`` (world y, x) and ``size`` (world height, width) wide; every voxel that
    the view touches, clipped to the image."""
    axes = dataset_axes(image)
    geometry = level_geometry(image, level)
    shape = dict(zip(axes, image.data[level].shape))
    scale = dict(zip(axes.replace("c", ""), geometry["scale"]))
    offset = dict(zip(axes.replace("c", ""), geometry["translate"]))
    roi = {}
    for ax, c, s in zip("yx", center, size):
        lo = (c - s / 2 - offset[ax]) / scale[ax]
        hi = (c + s / 2 - offset[ax]) / scale[ax]
        start, stop = max(0, math.floor(lo + 0.5)), min(shape[ax], math.ceil(hi + 0.5))
        if stop <= start:
            return None
        roi[ax] = (start, stop)
    return roi


def roi_voxels(image, level, roi):
    """Voxels of ``roi`` at ``level``, over every z (and timepoint)."""
    axes = dataset_axes(image)
    shape = dict(zip(axes, image.data[level].shape))
    return int(np.prod([(roi[ax][1] - roi[ax][0]) if ax in roi else shape[ax] for ax in axes if ax != "c"]))


def label_view(image, channel, level, roi, cutoffs):
    """The labels of the view (runs in a background thread): ``(labels, start of the region per axis, objects)``."""
    labels, region, _ = threshold_region(image, channel, level=level, roi=roi, cutoffs=cutoffs)
    start = {ax: region.bounds[ax][0] for ax in region.axes if ax != "c"}
    return labels, start, int(labels.max(initial=0))


def threshold_command(image_path, output, channel, level, factor, otsu_level=None, roi=None) -> str:
    """The ``zarrsmith threshold`` command with these settings."""
    parts = ["zarrsmith", "threshold", "-i", str(image_path), "-z", str(output or "LABELS.ome.zarr")]
    if channel is not None:  # None: an image without a channel axis
        parts += ["-c", str(channel)]
    parts += ["-lv", str(level)]
    if otsu_level is not None and otsu_level != level:
        parts += ["--otsu_level", str(otsu_level)]
    parts += ["-fa", f"{factor:g}"]
    if roi:
        parts += ["-roi", format_roi(roi)]
    return shlex.join(parts)


# ---------------------------------------------------------------------------
# widget
# ---------------------------------------------------------------------------

class ThresholdPreview(QWidget):
    """The panel: the threshold, its mask and the labels of the view, and what to do with them."""

    def __init__(self, viewer):
        super().__init__()
        self.viewer = viewer
        self.image = None
        self.image_layers, self.mask_layer, self.view_layer = [], None, None
        self._otsu = {}  # (channel, otsu level) -> Otsu value per timepoint
        self._opener = self._otsu_worker = self._labeller = self._writer = None
        self._again = False  # the view or the settings changed while labelling: label again after it
        self._view_roi = None  # the region of the last labels of the view
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(DELAY_MS)
        self._timer.timeout.connect(self.label_view)

        self.image_field = path_field("d", "intensity .ome.zarr")
        self.image_field.changed.connect(lambda *_: self.open())
        self.channel = QComboBox()
        self.otsu_level = QSpinBox()
        self.otsu_level.setToolTip("Pyramid level the Otsu value is computed at, over the whole level (a coarser "
                                   "one is faster and gives nearly the same value): --otsu_level")
        self.factor = QDoubleSpinBox()
        self.factor.setRange(0.01, 100)
        self.factor.setDecimals(2)
        self.factor.setSingleStep(0.05)
        self.factor.setValue(1.0)
        self.factor.setToolTip("Multiplies the Otsu value: -fa, otsu_multiplier of the pipeline")
        self.threshold_info = QLabel("Drop an intensity OME-Zarr on the field.")
        self.threshold_info.setWordWrap(True)

        self.show_mask = QCheckBox("Show the mask (the whole image, computed where you look)")
        self.show_mask.setChecked(True)
        self.level = QSpinBox()
        self.level.setToolTip("Pyramid level the objects are labelled at: -lv")
        self.live = QCheckBox("Label the view as it moves")
        self.live.setChecked(True)
        self.label_button = QPushButton("Label the view")
        self.label_button.clicked.connect(self.label_view)
        self.view_info = QLabel("")
        self.view_info.setWordWrap(True)

        self.output = path_field("w", "labels .ome.zarr")
        self.overwrite = QCheckBox("Overwrite output")
        self.write_all = QPushButton("Write whole image")
        self.write_all.clicked.connect(lambda: self.write(view=False))
        self.write_view = QPushButton("Write the view")
        self.write_view.clicked.connect(lambda: self.write(view=True))
        write_buttons = QWidget()
        row = QHBoxLayout(write_buttons)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.write_all)
        row.addWidget(self.write_view)
        self.command = QLineEdit()
        self.command.setReadOnly(True)
        self.for_view = QCheckBox("Command for the view (-roi)")
        copy = QPushButton("Copy")
        copy.clicked.connect(self.copy)
        command_row = QWidget()
        row = QHBoxLayout(command_row)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.command, 1)
        row.addWidget(copy)

        for signal in (self.channel.currentIndexChanged, self.otsu_level.valueChanged):
            signal.connect(lambda *_: self.update_threshold())
        self.factor.valueChanged.connect(lambda *_: self.update_threshold())
        self.level.valueChanged.connect(lambda *_: self._view_changed())
        self.show_mask.toggled.connect(lambda *_: self._show_mask())
        self.live.toggled.connect(lambda *_: self._view_changed())
        self.output.changed.connect(lambda *_: self._update_command())
        self.for_view.toggled.connect(lambda *_: self._update_command())
        if viewer is not None:
            viewer.camera.events.center.connect(self._view_changed)
            viewer.camera.events.zoom.connect(self._view_changed)
            viewer.dims.events.ndisplay.connect(self._view_changed)

        threshold = _form(("Intensity", self.image_field.native), ("Channel", self.channel),
                          ("Otsu level", self.otsu_level), ("Factor", self.factor))
        preview = _form(self.show_mask, ("Labelling level", self.level), self.live)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(make_section(make_title("Threshold (Otsu x factor, of the whole image):"), threshold,
                                      self.threshold_info))
        layout.addWidget(make_section(make_title("Objects of the view:"), preview,
                                      make_button_holder(self.label_button), self.view_info))
        layout.addWidget(make_section(make_title("Use the settings:"),
                                      _form(("Output", self.output.native), self.overwrite), write_buttons,
                                      _form(("Command", command_row), self.for_view)))
        layout.addStretch(1)
        self._enable(False)

    def _enable(self, on):
        for widget in (self.channel, self.otsu_level, self.factor, self.level, self.label_button,
                       self.write_all, self.write_view):
            widget.setEnabled(on)

    # ----------------------------------------------------------------- image
    def open(self):
        path = field_path(self.image_field)
        if not path or self._opener is not None:
            return
        self._enable(False)
        self.threshold_info.setText(f"Opening {short_name(path)} ...")
        self._opener = create_worker(open_image, path, _connect={
            "returned": self._opened, "errored": self._failed("open the image", self.threshold_info),
            "finished": lambda: setattr(self, "_opener", None)})

    def _opened(self, result):
        image, limits = result
        for layer in [self.mask_layer, self.view_layer, *self.image_layers]:
            if layer is not None and layer in self.viewer.layers:
                self.viewer.layers.remove(layer)
        self.mask_layer = self.view_layer = None
        self.image, self._otsu, self._view_roi = image, {}, None
        self.image_layers = list(add_image_layers(self.viewer, image, short_name(field_path(self.image_field)), limits))
        widgets = (self.channel, self.otsu_level, self.level)
        for widget in widgets:
            widget.blockSignals(True)
        self.channel.clear()
        self.channel.addItems(image_channel_names(image))
        for spin in (self.otsu_level, self.level):
            spin.setRange(0, len(image.data) - 1)
        self.otsu_level.setValue(coarse_level(image))
        self.level.setValue(0)
        for widget in widgets:
            widget.blockSignals(False)
        self._enable(True)
        self.update_threshold()

    # ----------------------------------------------------------------- threshold and mask
    def cutoffs(self):
        """The threshold per timepoint (``None`` while the Otsu value is being computed)."""
        otsu = self._otsu.get((self.channel.currentIndex(), self.otsu_level.value()))
        return None if otsu is None else threshold_cutoffs(self.image, None, factor=self.factor.value(), otsu=otsu)

    def update_threshold(self):
        """The settings changed: the threshold (computing the Otsu value when needed), the mask, the view."""
        if self.image is None:
            return
        self._update_command()
        key = (self.channel.currentIndex(), self.otsu_level.value())
        if key not in self._otsu:
            if self._otsu_worker is None:
                self.threshold_info.setText(f"Computing the Otsu value of {self.channel.currentText()} at level "
                                            f"{key[1]} (the whole level, chunk by chunk) ...")
                self._otsu_worker = create_worker(otsu_thresholds, self.image, key[0], level=key[1], _connect={
                    "returned": lambda values: self._otsu_done(key, values),
                    "errored": self._failed("compute the Otsu value", self.threshold_info),
                    "finished": self._otsu_finished})
            return
        cutoffs = self.cutoffs()
        otsu = self._otsu[key]
        per_t = " (per timepoint)" if len(otsu) > 1 else ""
        self.threshold_info.setText(f"Otsu at level {key[1]}: {', '.join(f'{v:g}' for v in otsu)}{per_t}; "
                                    f"threshold x {self.factor.value():g}: {', '.join(f'{v:g}' for v in cutoffs)}")
        self._show_mask()
        self._view_changed()

    def _otsu_done(self, key, values):
        self._otsu[key] = values

    def _otsu_finished(self):
        self._otsu_worker = None
        self.update_threshold()  # this value, or one asked for meanwhile

    def _show_mask(self):
        cutoffs = self.cutoffs()
        if not self.show_mask.isChecked() or cutoffs is None:
            if self.mask_layer is not None and self.mask_layer in self.viewer.layers:
                self.mask_layer.visible = False
            return
        levels = mask_levels(self.image, self.channel.currentIndex(), cutoffs)
        if self.mask_layer is None or self.mask_layer not in self.viewer.layers:
            geometry = layer_geometry(self.image.metadata, dataset_axes(self.image), 0, drop_channel=True)
            self.mask_layer = self.viewer.add_labels(levels, multiscale=True, name=MASK_LAYER, opacity=0.35,
                                                     **geometry)
        else:
            self.mask_layer.data = levels
            self.mask_layer.visible = True

    # ----------------------------------------------------------------- labels of the view
    def current_view(self):
        """The region of the labelling level in view (``None`` in a 3D view)."""
        if self.image is None or self.viewer.dims.ndisplay != 2:
            return None
        center = tuple(self.viewer.camera.center)[-2:]
        height, width = getattr(self.viewer, "_canvas_size", (600, 800))
        zoom = self.viewer.camera.zoom
        return view_roi(self.image, self.level.value(), center, (height / zoom, width / zoom))

    def _view_changed(self, *_):
        self._update_command()
        if self.live.isChecked() and self.image is not None:
            self._timer.start()

    def label_view(self):
        if self.image is None:
            return
        cutoffs = self.cutoffs()
        if cutoffs is None:
            self.view_info.setText("Waiting for the Otsu value ...")
            return
        if self._labeller is not None:
            self._again = True
            return
        roi, level = self.current_view(), self.level.value()
        if roi is None:
            self.view_info.setText("The view is labelled in a 2D view only.")
            return
        voxels = roi_voxels(self.image, level, roi)
        if voxels > MAX_VIEW_VOXELS:
            self.view_info.setText(f"The view holds {voxels:,} voxels at level {level}: zoom in, or label a coarser "
                                   "level, to label it.")
            return
        self.view_info.setText(f"Labelling the view at level {level} ...")
        self._labeller = create_worker(label_view, self.image, self.channel.currentIndex(), level, roi, cutoffs,
                                       _connect={"returned": lambda result: self._labelled(result, level, roi),
                                                 "errored": self._failed("label the view", self.view_info),
                                                 "finished": self._labelling_finished})

    def _labelled(self, result, level, roi):
        labels, start, n = result
        geometry = level_geometry(self.image, level)
        axes = dataset_axes(self.image).replace("c", "")
        scale = dict(zip(axes, geometry["scale"]))
        geometry["translate"] = [t + start.get(ax, 0) * scale[ax] if ax in "zyx" else t
                                 for ax, t in zip(axes, geometry["translate"])]
        if self.view_layer is None or self.view_layer not in self.viewer.layers:
            self.view_layer = self.viewer.add_labels(labels, name=VIEW_LAYER, opacity=0.7, **geometry)
        else:
            self.view_layer.data = labels
            for key, value in geometry.items():
                setattr(self.view_layer, key, value)
        self._view_roi = {"level": level, **roi}
        bounds = ", ".join(f"{ax} {lo}:{hi}" for ax, (lo, hi) in roi.items())
        self.view_info.setText(f"{n} objects in the view ({bounds}, voxels of level {level}; objects are cut at "
                               "its border).")
        self._update_command()

    def _labelling_finished(self):
        self._labeller = None
        if self._again:
            self._again = False
            self.label_view()

    # ----------------------------------------------------------------- use the settings
    def _command_roi(self):
        view = self._view_roi
        if not self.for_view.isChecked() or view is None or view["level"] != self.level.value():
            return None
        return {ax: view[ax] for ax in "yx"}

    def _update_command(self):
        if self.image is None:
            return
        self.command.setText(threshold_command(field_path(self.image_field), field_path(self.output),
                                               self.channel.currentText() if "c" in dataset_axes(self.image) else None,
                                               self.level.value(), self.factor.value(),
                                               self.otsu_level.value(), self._command_roi()))

    def copy(self):
        QGuiApplication.clipboard().setText(self.command.text())
        show_info("Copied the zarrsmith threshold command")

    def write(self, view=False):
        if self.image is None or self._writer is not None:
            return
        cutoffs = self.cutoffs()
        if cutoffs is None:
            show_info("Wait for the Otsu value")
            return
        roi = None
        if view:
            roi = self.current_view()
            if roi is None:
                show_info("Writing the view needs a 2D view")
                return
        output = field_path(self.output)
        if not output_allowed(output, overwrite=self.overwrite.isChecked(), sources=[field_path(self.image_field)]):
            return
        self.write_all.setEnabled(False)
        self.write_view.setEnabled(False)
        self.view_info.setText(f"Writing {Path(output).name} ...")
        self._writer = create_worker(  # run_as: the labels' provenance names this widget
            run_as, "napari: Threshold Preview", threshold_to_zarr, self.image, self.channel.currentIndex(), output,
            level=self.level.value(),
            factor=self.factor.value(), otsu_level=self.otsu_level.value(), cutoffs=cutoffs, roi=roi,
            overwrite=self.overwrite.isChecked(),
            _connect={"returned": lambda record: self._written(record, output),
                      "errored": self._failed("write the labels", self.view_info), "finished": self._write_finished})

    def _written(self, record, output):
        where = f"the view {record['roi']}" if "roi" in record else "the whole image (every level)"
        message = f"Wrote {record['objects']} objects of {where} to {output}"
        print(message)
        self.view_info.setText(message)
        show_info(message)

    def _write_finished(self):
        self._writer = None
        self.write_all.setEnabled(self.image is not None)
        self.write_view.setEnabled(self.image is not None)

    def _failed(self, what, label):
        def report(error):
            traceback.print_exception(error)
            label.setText(f"Could not {what}: {error}")
            show_error(f"Could not {what}: {error}")
            if self.image is not None:
                self._enable(True)
        return report


def threshold_widget():
    """The Threshold Preview dock. It exposes ``dock.panel`` (:class:`ThresholdPreview`)."""
    panel = ThresholdPreview(current_viewer())
    dock = compose_dock(panel)
    dock.panel = panel
    return dock
