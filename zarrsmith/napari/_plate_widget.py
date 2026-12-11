"""napari widget to look at a screen: the whole plate at low resolution, then any well at full resolution.

It opens an OME-Zarr plate, OME-Zarr well stores, or the fields fused by ZarrSmith (one store per
field), see :mod:`zarrsmith.utils.screen`. The plate is one image per channel, built from the coarse
pyramid levels of every field, with the wells outlined and named, and one label image per
label name (the labels of every field, also from coarse levels); picking a well (or
double-clicking it) adds its fields at full resolution, at the same place.
"""

from __future__ import annotations

import traceback

import numpy as np
from napari import current_viewer
from napari.qt.threading import create_worker
from napari.utils.notifications import show_info, show_warning
from qtpy.QtCore import Signal
from qtpy.QtWidgets import QCheckBox, QComboBox, QLabel, QPushButton, QSpinBox, QVBoxLayout, QWidget

from zarrsmith.utils.screen import DEFAULT_OVERVIEW_SIZE, open_screen, screen_overview

from ._layout import compact_row, compose_dock, make_button_holder, make_section, make_title

#: Name of the Shapes layer outlining the wells.
WELLS_LAYER = "wells"
#: Colour of the well outlines and names.
WELL_COLOR = "#ffd54f"


def _colormap(color, index: int, n_channels: int):
    """The colour of a channel, as napari takes it: the file's (OMERO), else ZarrSmith's palette; a
    lone channel without a colour is gray."""
    from zarrsmith.utils.colors import hex_to_rgb, parse_channel_color

    if not color and n_channels == 1:
        return "gray"
    try:
        return hex_to_rgb(parse_channel_color(color, index))
    except (TypeError, ValueError):
        return "gray"


def _contrast(window, values):
    """The stored display window, else the one ZarrSmith computes from the (non-zero) values."""
    from zarrsmith.utils.display_window import window_from_values

    if window is not None and window[1] > window[0]:
        return [float(window[0]), float(window[1])]
    return list(window_from_values(values))


def open_well_fields(screen, well):
    """The field images of ``well`` and their label images (runs in a background thread):
    ``(field, ZarrManager, [(label name, ZarrManager), ...])``, read lazily (only what napari shows
    is read)."""
    import zarrsmith.microscope_manager as mm

    return [(f, mm.ZarrManager(f.path, mode="r"),
             [(name, mm.ZarrManager(path, mode="r")) for name, path in sorted(f.labels.items())])
            for f in screen.wells[well]]


def _shift_to(layers, metadata, shift):
    """Move ``layers`` (one dataset) by ``shift`` ``(dy, dx)`` from where the dataset's own position puts them."""
    from zarrsmith.utils.visualize import layer_geometry

    axes = tuple(metadata["axes"])
    drop = "c" in axes and str(metadata.get("data_type", "intensity")).lower() != "label"
    shown = [ax for ax in axes if not (drop and ax == "c")]
    translate = list(layer_geometry(metadata, axes, 0, drop_channel=drop, translate=True).get("translate")
                     or [0.0] * len(shown))
    translate[shown.index("y")] += shift[0]
    translate[shown.index("x")] += shift[1]
    for layer in layers:
        layer.translate = tuple(translate)


class PlatePanel(QWidget):
    """Path of a screen, its overview and wells in the viewer, and a well picker that opens fields at full
    resolution."""

    #: ``(path, fields read, fields, with labels)`` while the plate image is built; emitted from the reading thread,
    #: delivered on the main thread.
    _progress = Signal(str, int, int, bool)

    def __init__(self, viewer, opener=open_screen, overview=screen_overview):
        super().__init__()
        self.viewer = viewer
        self._opener, self._overview = opener, overview
        self.screen = None
        self.overview = None
        self._plate_layers: list = []
        self._well_layers: list = []
        self._limits: dict = {}
        self._loading = self._opening = None

        from ._explorer_widget import field_path, path_field

        self._field_path = field_path
        self.path_field = path_field("d", "plate .ome.zarr, well stores, or a folder of fused fields")
        self.size = QSpinBox()
        self.size.setRange(256, 16384)
        self.size.setSingleStep(256)
        self.size.setValue(DEFAULT_OVERVIEW_SIZE)
        self.size.setToolTip("Longer side of the plate image, in pixels: larger is sharper, slower and uses more "
                             "memory (channels x size x size values).")
        self.show_labels = QCheckBox("Show labels on the plate image")
        self.show_labels.setChecked(True)
        self.show_labels.setToolTip("Also read the coarse levels of every field's label images (inside the field, "
                                    "or in a label store named after it) and show them over the plate.")
        self.show_button = QPushButton("Show plate")
        self.show_button.setToolTip("Read the coarse levels of every field and show the whole plate.")
        self.show_button.clicked.connect(lambda: self.show_plate())
        self.status = QLabel("")
        self.status.setWordWrap(True)
        self._progress.connect(self._show_progress)

        self.wells = QComboBox()
        self.wells.setToolTip("The wells of the plate: open one at full resolution (or double-click it in the viewer).")
        self.open_button = QPushButton("Open well at full resolution")
        self.open_button.clicked.connect(lambda: self.open_well())
        self.info = QLabel("Double-click a well in the viewer to open it.")
        self.info.setWordWrap(True)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(make_section(make_title("Screen:"), self.path_field.native,
                                      compact_row(self.size, "Plate image"), self.show_labels,
                                      make_button_holder(self.show_button),
                                      self.status))
        layout.addWidget(make_section(make_title("Well:"), self.wells, make_button_holder(self.open_button),
                                      self.info))
        layout.addStretch(1)
        self.viewer.mouse_double_click_callbacks.append(self._double_clicked)
        self._update_buttons()

    def _update_buttons(self):
        self.show_button.setEnabled(self._loading is None)
        self.open_button.setEnabled(self.screen is not None and self.wells.count() > 0 and self._opening is None)

    # ----------------------------------------------------------------- plate
    def show_plate(self, path=None):
        """Read the screen at ``path`` (default: the path field) and show its overview, in the background."""
        path = str(path) if path is not None else self._field_path(self.path_field)
        if not path or self._loading is not None:
            return
        size = int(self.size.value())
        labels = self.show_labels.isChecked()
        opener, overview, progress = self._opener, self._overview, self._progress
        self.status.setText(f"Reading {path}: metadata of every field ...")

        def load():
            screen = opener(path)
            progress.emit(path, 0, len(screen.fields), labels)
            return screen, overview(screen, size, labels=labels,
                                    progress=lambda done, total: progress.emit(path, done, total, labels))

        self._loading = create_worker(load, _connect={
            "returned": self._shown, "errored": self._show_failed, "finished": self._show_finished})
        self._update_buttons()

    def _show_progress(self, path, done, total, labels):
        if self._loading is not None:  # not after the plate is shown
            what = "fields and their labels" if labels else "fields"
            self.status.setText(f"Reading {path}: {done} / {total} {what} on the plate image ...")

    def _shown(self, result):
        screen, ov = result
        self._remove(self._plate_layers + self._well_layers)
        self._plate_layers, self._well_layers = [], []
        self.screen, self.overview = screen, ov
        units = screen.fields[0].units
        geometry = {"scale": (ov.pixel, ov.pixel), "translate": ov.origin}
        if units:
            geometry["units"] = (units, units)
        for i, name in enumerate(ov.channels):
            limits = _contrast(ov.windows[i], ov.data[i])
            self._limits[name] = limits
            layer = self.viewer.add_image(
                ov.data[i], name=f"{screen.name}: {name}", blending="additive", contrast_limits=limits,
                colormap=_colormap(ov.colors[i], i, len(ov.channels)),
                **geometry)
            self._plate_layers.append(layer)
        for name, data in ov.labels.items():
            self._plate_layers.append(self.viewer.add_labels(data, name=f"{screen.name}: {name}", **geometry))
        boxes, names = [], []
        for well in screen.wells:
            y0, x0, y1, x1 = screen.well_box(well)
            boxes.append(np.array([[y0, x0], [y0, x1], [y1, x1], [y1, x0]]))
            names.append(well)
        shapes = self.viewer.add_shapes(
            boxes, shape_type="rectangle", name=f"{screen.name}: {WELLS_LAYER}", edge_color=WELL_COLOR,
            face_color="transparent", edge_width=max(ov.pixel, 1e-9) * 2,
            features={"well": names}, text={"string": "{well}", "color": WELL_COLOR, "anchor": "upper_left",
                                            "size": 10},
            **{k: v for k, v in geometry.items() if k == "units"})
        self._plate_layers.append(shapes)
        self.wells.clear()
        self.wells.addItems(names)
        self.viewer.reset_view()
        n_fields = len(screen.fields)
        where = ("at their positions" if screen.placement == "position" else
                 "in a grid by row and column (the fields have no positions that keep the wells apart)")
        with_labels = f" Labels: {', '.join(ov.labels)}." if ov.labels else ""
        self.status.setText(f"{screen.name}: {len(names)} well(s), {n_fields} field(s), shown {where}. Plate image "
                            f"{ov.data.shape[2]} x {ov.data.shape[1]} pixels of {ov.pixel:.3g} {units or ''}."
                            f"{with_labels}")

    def _show_failed(self, error):
        traceback.print_exception(error)
        message = f"Could not show the plate: {error}"
        self.status.setText(message)
        show_warning(message)

    def _show_finished(self):
        self._loading = None
        self._update_buttons()

    # ----------------------------------------------------------------- wells
    def _double_clicked(self, viewer, event):
        if self.screen is None or self._opening is not None:
            return
        y, x = event.position[-2:]
        well = self.screen.well_at(float(y), float(x))
        if well is not None:
            self.wells.setCurrentText(well)
            self.open_well(well)

    def open_well(self, well=None):
        """Add the fields of ``well`` (default: the picked one) at full resolution, replacing the well
        opened before."""
        well = well or self.wells.currentText()
        if self.screen is None or not well or self._opening is not None:
            return
        self.info.setText(f"Opening {well} ...")
        screen = self.screen
        self._opening = create_worker(open_well_fields, screen, well, _connect={
            "returned": lambda fields: self._well_opened(well, fields),
            "errored": lambda error: self._well_failed(well, error),
            "finished": self._well_finished})
        self._update_buttons()

    def _well_opened(self, well, fields):
        """Add the fields of ``well``, and their labels, where the plate shows them: each field's own
        position moved to its place on the plate, its labels moved with it."""
        from zarrsmith.utils.display_window import widen_contrast_ranges
        from zarrsmith.utils.visualize import add_layers

        self._remove(self._well_layers)
        self._well_layers = []
        n_labels = 0
        for f, image, labels in fields:
            md = image.metadata
            shift = f.shift
            names = md.get("channel_names") or []
            limits = [self._limits.get(n) for n in names] if names and "c" in md["axes"] else \
                [self._limits.get(f.channels[0])]
            extra = {"contrast_limits": limits if "c" in md["axes"] else limits[0]} if all(limits) else {}
            layers = add_layers(self.viewer, image.data, md, name=f"{f.name}", blending="additive", **extra)
            _shift_to(layers, md, shift)
            if extra:
                widen_contrast_ranges(layers)
            self._well_layers += list(layers)
            for name, label in labels:
                label_layers = add_layers(self.viewer, label.data, label.metadata, name=f"{f.name}: {name}")
                _shift_to(label_layers, label.metadata, shift)
                self._well_layers += list(label_layers)
                n_labels += 1
        self._zoom_to(self._well_layers)
        with_labels = f" and {n_labels} label image(s)" if n_labels else ""
        self.info.setText(f"Opened {well}: {len(fields)} field(s){with_labels} at full resolution.")
        show_info(f"Opened well {well}")

    def _zoom_to(self, layers):
        """Fit the view to the opened well (napari 0.6 and later fit to chosen layers)."""
        try:
            self.viewer.fit_to_view(layers=layers)
        except TypeError:  # older napari: no layers argument
            pass

    def _well_failed(self, well, error):
        traceback.print_exception(error)
        message = f"Could not open {well}: {error}"
        self.info.setText(message)
        show_warning(message)

    def _well_finished(self):
        self._opening = None
        self._update_buttons()

    def _remove(self, layers):
        for layer in layers:
            if layer in self.viewer.layers:
                self.viewer.layers.remove(layer)


def plate_widget():
    """The Plate View dock. It exposes ``dock.panel`` (:class:`PlatePanel`)."""
    panel = PlatePanel(current_viewer())
    dock = compose_dock(panel)
    dock.panel = panel
    return dock
