"""The Measure, Filter and Embed sections of the Objects Explorer.

They run the same code as the command line (``zarrsmith measure``, ``zarrsmith filter-labels``,
``zarrsmith embed``), with the same settings, so what is found here can be run as it is by a pipeline:

* **Measure** makes the features table from the intensity and labels OME-Zarr of the panel (when there
  is no table yet), at a chosen pyramid level, writes it as a CSV and loads it.
* **Filter** keeps the objects within limits on any feature: the kept objects are counted and coloured
  in the plot and the viewer (feature ``kept``: 1 kept, 0 left out), the limits are given as the text of
  ``--filters`` / the pipeline's ``filter_properties`` (to copy), and the filtered labels (renumbered
  1..N, every pyramid level) can be written with the CSV of the kept rows.
* **Embed** makes a PCA + UMAP of the objects of the ticked images (those kept by the filter): the PC
  and UMAP coordinates become features (plotted, and limits of the filter), and the table can be saved
  with them as a CSV (every row and column of the loaded table(s), plus ``umap_included``, ``PC*``,
  ``UMAP*``), with what was done in a JSON file beside it.
"""
from __future__ import annotations

import fnmatch
import traceback
from functools import partial
from pathlib import Path

import numpy as np
from napari.qt.threading import create_worker
from napari.utils.notifications import show_error, show_info, show_warning
from qtpy.QtCore import Qt, QTimer
from qtpy.QtGui import QGuiApplication
from qtpy.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QPushButton, QSpinBox,
    QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)

import zarrsmith.microscope_manager as mm
from zarrsmith.utils.embed import (
    INCLUDED, OUTPUT_COLUMN, UMAP, EmbedSettings, candidate_features, combined_output_path, embed, feature_options,
    is_default_feature, is_log_feature, is_number_column, output_path, settings_path, with_columns, write_table,
)
from zarrsmith.utils.labels import filter_labels, format_limits, limits_mask
from zarrsmith.utils.measure import measure_labels
from zarrsmith.utils.output_path import store_stem
from zarrsmith.utils.provenance import records

from ._explorer_widget import (
    _form, as_labels, field_path, field_paths, open_labels, path_field, short_name, zarr_path,
)
from ._layout import make_button_holder, make_collapsible_toggle
from ._output_check import ask_yes_no, output_allowed

#: Feature added by the filter: 1 for a kept object, 0 for one left out.
KEPT = "kept"
#: While a bound is typed, the colours by kept follow once it stops changing for this long (ms).
COLOUR_DELAY_MS = 300


# ---------------------------------------------------------------------------
# what the sections run (no Qt: also usable and testable on their own)
# ---------------------------------------------------------------------------

def default_table_path(image_path) -> Path:
    """Where Measure writes the table when none is given: ``<intensity name>_features.csv`` beside it."""
    image = zarr_path(image_path)
    return image.parent / f"{short_name(image)}_features.csv"


def measure_features(image_path, labels_path, table_path, level=0, channels=None):
    """``zarrsmith measure`` of the panel's files at pyramid ``level`` (of both the intensity and the
    labels), written to ``table_path``. Returns ``(table_path, number of rows)``."""
    notes = []
    image = mm.ZarrManager(str(zarr_path(image_path)))
    labels, _ = open_labels(image, labels_path, notes)
    labels = as_labels(labels, image)
    for name, dataset in (("intensity", image), ("labels", labels)):
        if not 0 <= level < len(dataset.data):
            raise ValueError(f"level {level} is out of range: the {name} have {len(dataset.data)} level(s)")
    table = measure_labels(image, labels, channels=channels or None, level=level, labels_level=level)
    Path(table_path).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(table_path, index=False)
    return str(table_path), len(table)


def kept_rows_path(zarr_output) -> Path:
    """The CSV of the kept rows written next to the filtered labels: ``<name>.csv``."""
    path = Path(str(zarr_output).rstrip("/\\"))
    return path.parent / f"{store_stem(path)}.csv"


@records("Filter labels", "Filtering", "napari: Objects Explorer", output="zarr_output",
         inputs=(("labels", "labels"),), inherit="labels", drop=("table",), result_key="result")
def write_filtered_labels(labels, table, limits, zarr_output, *, zarr_format=3, overwrite=False):
    """``zarrsmith filter-labels``: the labels within ``limits`` of ``table``, renumbered 1..N on every
    level, written to ``zarr_output`` (and the kept rows to :func:`kept_rows_path`). Returns
    ``(number of kept objects, CSV path)``."""
    manager, kept = filter_labels(labels, table, limits)
    zarr_format = int(zarr_format or 3)
    manager.to_zarr(str(zarr_output), zarr_format=zarr_format, ngff_version="0.4" if zarr_format == 2 else "0.5",
                    drop_singleton=False, overwrite=bool(overwrite), progress=False)
    csv_path = kept_rows_path(zarr_output)
    kept.to_csv(csv_path, index=False)
    return len(kept), str(csv_path)


def save_embedding(session, embedding, settings, output):
    """The loaded table(s) (every row and column, :meth:`Session.original_table`) with the columns of
    ``embedding``, written to ``output``, and what was done beside it. Returns ``(output, number of rows)``."""
    original = session.original_table()
    write_table(with_columns(original, session.in_original(original, embedding.columns)), output,
                embedding.record(settings, session.table_paths))
    return str(output), len(original)


def _quoted(text):
    """A word of a command, quoted when the shell would split or expand it."""
    text = str(text)
    return f'"{text}"' if not text or any(c in text for c in " ;&()*?[]$") else text


def _line(*items):
    """Widgets (and texts, as labels) side by side; ``(widget, stretch)`` for one that takes the room."""
    widget = QWidget()
    row = QHBoxLayout(widget)
    row.setContentsMargins(0, 0, 0, 0)
    for item in items:
        item, stretch = item if isinstance(item, tuple) else (item, 0)
        row.addWidget(QLabel(item) if isinstance(item, str) else item, stretch)
    return widget


def _number_box(low, high, value, decimals=None, step=None, special=None, tip=None):
    """A spin box (``decimals``: of floats); ``special``: the text shown at ``low``."""
    box = QSpinBox() if decimals is None else QDoubleSpinBox()
    if decimals is not None:
        box.setDecimals(decimals)
    box.setRange(low, high)
    if step:
        box.setSingleStep(step)
    if special:
        box.setSpecialValueText(special)
    box.setValue(value)
    if tip:
        box.setToolTip(tip)
    return box


def _check_item(checked):
    item = QTableWidgetItem()
    item.setFlags(Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsEnabled)
    item.setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
    return item


def _number(text):
    """A bound typed in a cell: ``None`` when empty, else a float (``ValueError`` if not a number)."""
    text = text.strip()
    return None if not text else float(text)


# ---------------------------------------------------------------------------
# Measure
# ---------------------------------------------------------------------------

class MeasureSection(QWidget):
    """Make the features table from the intensity and labels of the panel, then load it."""

    def __init__(self, explorer):
        super().__init__()
        self.explorer = explorer
        self._worker = None
        self.level = QSpinBox()
        self.level.setRange(0, 30)
        self.level.setToolTip("Pyramid level of the intensity and the labels to measure (0: full resolution). "
                              "A coarser level is faster; areas and positions are then in its voxels.")
        self.channels = QLineEdit()
        self.channels.setPlaceholderText("all channels; or e.g. 0 2, or DAPI")
        self.button = QPushButton("Measure")
        self.button.clicked.connect(self.measure)
        self.holder = make_button_holder(self.button)
        hint = QLabel("No features table yet? Measure the objects of the intensity and labels above "
                      "(as zarrsmith measure), then load the table.")
        hint.setWordWrap(True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(hint)
        layout.addWidget(_form(("Level", self.level), ("Channels", self.channels)))
        layout.addWidget(self.holder)

    def table_path(self):
        """The table field when it names a new .csv, else :func:`default_table_path` (``None``: cancelled)."""
        given = field_paths(self.explorer.table_field)
        if len(given) == 1 and given[0].lower().endswith(".csv") and not Path(given[0]).exists():
            return Path(given[0])
        path = default_table_path(field_path(self.explorer.image_field))
        if path.exists() and not ask_yes_no("Replace the table?", f"{path} exists. Replace it with the new "
                                            "measurements?"):
            return None
        return path

    def measure(self):
        if self._worker is not None:
            return
        if not field_path(self.explorer.image_field):
            show_warning("Give the intensity OME-Zarr (and the labels, if they are not in it) to measure")
            return
        path = self.table_path()
        if path is None:
            return
        channels = [c for c in self.channels.text().replace(",", " ").split() if c] or None
        self.holder.setEnabled(False)
        self.explorer.info.setText(f"Measuring at level {self.level.value()} ...")
        self._worker = create_worker(
            measure_features, field_path(self.explorer.image_field), field_path(self.explorer.labels_field),
            str(path), self.level.value(), channels,
            _connect={"returned": self._measured, "errored": self._failed, "finished": self._finished})

    def _measured(self, result):
        path, n = result
        print(f"Measured {n} objects: {path}")
        explorer = self.explorer
        explorer.table_field.value = path  # -> the label column of the new table
        explorer.centroids_um.setChecked(False)
        explorer.table_level.setValue(self.level.value())  # its centroids are in voxels of that level
        explorer.load()

    def _failed(self, error):
        traceback.print_exception(error)
        self.explorer.info.setText(f"Could not measure: {error}")
        show_error(f"Could not measure: {error}")

    def _finished(self):
        self._worker = None
        self.holder.setEnabled(True)


# ---------------------------------------------------------------------------
# Filter
# ---------------------------------------------------------------------------

class FilterSection(QWidget):
    """Limits on the features: the kept objects, the limits as text, and the filtered labels."""

    def __init__(self, explorer):
        super().__init__()
        self.explorer = explorer
        self._worker = None
        self._columns = []
        self._colour_timer = QTimer(self)
        self._colour_timer.setSingleShot(True)
        self._colour_timer.setInterval(COLOUR_DELAY_MS)
        self._colour_timer.timeout.connect(lambda: self.colour_by_kept())
        self.limits_table = QTableWidget(0, 3)
        self.limits_table.setHorizontalHeaderLabels(["Feature", "Min", "Max"])
        self.limits_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.limits_table.verticalHeader().setVisible(False)
        self.limits_table.setMaximumHeight(140)
        add, remove = QPushButton("Add limit"), QPushButton("Remove limit")
        add.clicked.connect(lambda: self.add_limit())
        remove.clicked.connect(self.remove_limit)
        buttons = _line(add, remove)
        self.colour = QCheckBox("Colour the plot and the labels by kept (1) / left out (0)")
        self.colour.setChecked(True)
        self.colour.toggled.connect(lambda _: self.update())
        self.count = QLabel("Load a table to filter its objects.")
        self.count.setWordWrap(True)
        self.text = QLineEdit()
        self.text.setReadOnly(True)
        self.text.setToolTip("zarrsmith filter-labels --filters, or the filter_properties column of a pipeline "
                             "(area limits included)")
        copy = QPushButton("Copy")
        copy.clicked.connect(self.copy)
        text_row = _line((self.text, 1), copy)
        self.output = path_field("w", "filtered labels .ome.zarr")
        self.overwrite = QCheckBox("Overwrite output")
        self.write_button = QPushButton("Write filtered labels")
        self.write_button.clicked.connect(self.write)
        self.write_holder = make_button_holder(self.write_button)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.limits_table)
        layout.addWidget(buttons)
        layout.addWidget(self.colour)
        layout.addWidget(self.count)
        layout.addWidget(_form(("Filters", text_row), ("Output", self.output.native), self.overwrite))
        layout.addWidget(self.write_holder)

    # ----------------------------------------------------------------- limits
    def session_changed(self):
        """A table was loaded (or cleared): its numeric features become the choices of the limits."""
        s = self.explorer.session
        if s is None:
            self._columns = []
        else:
            skip, table = {s.label_column, "index"}, s.table_with_own_numbers()  # with an embedding's PC, UMAP
            self._columns = [c for c in table.columns if c not in skip and is_number_column(table[c])]
        for r in range(self.limits_table.rowCount()):
            box = self.limits_table.cellWidget(r, 0)
            current = box.currentText()
            box.blockSignals(True)
            box.clear()
            box.addItems(self._columns)
            box.setCurrentText(current if current in self._columns else (self._columns[0] if self._columns else ""))
            box.blockSignals(False)
        self.write_holder.setEnabled(s is not None and not s.multi)
        self.write_holder.setToolTip("Only for a table of one image" if s is not None and s.multi else "")
        self.update()

    def add_limit(self, column=None, low=None, high=None):
        """A row of limits (``column`` and the bounds may be given, e.g. by a script)."""
        r = self.limits_table.rowCount()
        self.limits_table.insertRow(r)
        box = QComboBox()
        box.addItems(self._columns)
        if column is not None:
            box.setCurrentText(column)
        box.currentTextChanged.connect(lambda _: self.update())
        self.limits_table.setCellWidget(r, 0, box)
        for k, value in ((1, low), (2, high)):
            edit = QLineEdit("" if value is None else f"{value:g}")
            edit.setPlaceholderText("none")
            edit.textChanged.connect(lambda _: self.update(now=False))  # coloured once typed
            self.limits_table.setCellWidget(r, k, edit)
        self.update()

    def remove_limit(self):
        r = self.limits_table.currentRow()
        self.limits_table.removeRow(r if r >= 0 else self.limits_table.rowCount() - 1)
        self.update()

    def limits(self):
        """``{feature: (min, max)}`` of the rows (a bound that is not a number is ignored and marked)."""
        limits = {}
        for r in range(self.limits_table.rowCount()):
            column = self.limits_table.cellWidget(r, 0).currentText()
            bounds = []
            for k in (1, 2):
                edit = self.limits_table.cellWidget(r, k)
                try:
                    bounds.append(_number(edit.text()))
                    edit.setStyleSheet("")
                except ValueError:
                    bounds.append(None)
                    edit.setStyleSheet("color: #e0504f")
            if column and any(b is not None for b in bounds):
                # two rows of the same feature: both apply (the larger minimum, the smaller maximum)
                lo, hi = limits.get(column, (None, None))
                new_lo, new_hi = bounds
                lo = new_lo if lo is None else (lo if new_lo is None else max(lo, new_lo))
                hi = new_hi if hi is None else (hi if new_hi is None else min(hi, new_hi))
                limits[column] = (lo, hi)
        return limits

    def update(self, now=True):
        """Count the kept objects and give the limits as text, then colour by kept (when asked): at once, or
        (``now`` False: a bound being typed, another feature chosen) once nothing changed for COLOUR_DELAY_MS."""
        s = self.explorer.session
        limits = self.limits()
        self.text.setText(format_limits(limits))
        if s is None:
            self.count.setText("Load a table to filter its objects.")
            return
        keep = limits_mask(s.table_with_own_numbers(), limits)
        n = len(s.table)
        self.count.setText(f"{int(keep.sum())} of {n} objects kept." if limits else
                           f"No limits: the {n} objects are kept. Add a limit on a feature.")
        if now:
            self._colour_timer.stop()
            self.colour_by_kept(limits, keep)
        else:
            self._colour_timer.start()

    def colour_by_kept(self, limits=None, keep=None):
        """Colour the plot and the labels by kept / left out (when asked and there are limits), else not."""
        s = self.explorer.session
        if s is None:
            return
        if limits is None:
            limits = self.limits()
            keep = limits_mask(s.table_with_own_numbers(), limits)
        coloured, explorer = KEPT in s.extra, self.explorer
        if limits and self.colour.isChecked():
            values = keep.astype(int).astype(object)
            if (coloured and np.array_equal(s.extra[KEPT][0], values) and s.layer is not None
                    and KEPT in s.layer.features.columns):
                return  # the same objects kept: coloured already
            if s.set_own_column(KEPT, values, categorical=True):
                if KEPT in explorer._plot_axes():  # only kept changed: no new features, the plot redrawn
                    explorer.plotter.plot_needs_update.emit()
            elif s.layer is not None:
                with explorer.one_replot():  # kept added to the features, then coloured by it
                    explorer._set_features()
                    if not coloured:
                        explorer._set_plot_features(*explorer._plot_axes()[:2], KEPT)
        elif coloured:
            s.keep_plotter_columns()  # the plotter's own columns (clusters, ...) before kept goes
            s.drop_own_column(KEPT)
            if s.layer is not None:
                with explorer.one_replot():
                    if KEPT in s.layer.features.columns:  # else it is kept as a column of the plotter
                        s.layer.features = s.layer.features.drop(columns=[KEPT])
                    explorer._set_features()

    def copy(self):
        QGuiApplication.clipboard().setText(self.text.text())
        show_info(f"Copied: {self.text.text() or '(no limits)'}")

    # ----------------------------------------------------------------- write
    def write(self):
        s = self.explorer.session
        if self._worker is not None or s is None:
            return
        if s.multi:
            show_warning("Writing filtered labels is for a table of one image")
            return
        limits = self.limits()
        if not limits:
            show_warning("Add a limit first: without one every object is kept")
            return
        output = field_path(self.output)
        source = s.sources[s.active]
        sources = [p for p in (source.image_path, source.labels_path) if p]
        if not output_allowed(output, overwrite=self.overwrite.isChecked(), sources=sources):
            return
        data = s.data(s.active)
        table = s.original_table()  # the table as the pipeline reads it, with an embedding computed here
        own = s.own_numbers()
        if own:
            table = with_columns(table, s.in_original(table, own))
        zarr_format = data["image"].metadata.get("zarr_format") or 3
        self.write_holder.setEnabled(False)
        self.count.setText(f"Writing {Path(output).name} ...")
        self._worker = create_worker(
            write_filtered_labels, data["labels"], table, limits, output, zarr_format=zarr_format,
            overwrite=self.overwrite.isChecked(),
            _connect={"returned": self._written, "errored": self._failed, "finished": self._finished})

    def _written(self, result):
        n, csv_path = result
        message = f"Wrote {n} objects (renumbered 1..{n}) to {field_path(self.output)}, kept rows: {csv_path}"
        print(message)
        self.count.setText(message)
        show_info(message)

    def _failed(self, error):
        traceback.print_exception(error)
        self.count.setText(f"Could not write the filtered labels: {error}")
        show_error(f"Could not write the filtered labels: {error}")

    def _finished(self):
        self._worker = None
        self.write_holder.setEnabled(True)


# ---------------------------------------------------------------------------
# Embed
# ---------------------------------------------------------------------------

#: Distances offered for UMAP (any other one of umap-learn can be typed).
METRICS = ("euclidean", "manhattan", "cosine", "correlation", "chebyshev", "canberra")
#: How many PCA components are kept.
PCA_MODES = ("Keep variance", "Components", "No PCA")
#: Columns of the feature list.
NAME, USE, LOG = range(3)


class EmbedSection(QWidget):
    """PCA + UMAP of the objects of the ticked images, as ``zarrsmith embed``: their PC and UMAP coordinates
    become features, and the table can be saved with them."""

    def __init__(self, explorer):
        super().__init__()
        self.explorer = explorer
        self._worker = None
        self._embedding = self._settings = None  # the last embedding computed, and its settings
        self._candidates = []  # the features that can be embedded
        self._choices = {}  # feature -> (used, log): kept from table to table
        self._default_output = ""
        default = EmbedSettings()

        self.search = QLineEdit()
        self.search.setPlaceholderText("show only the features with ... (e.g. DAPI, or *_ch1_*)")
        self.search.textChanged.connect(lambda _: self._show_matching())
        self.features = QTableWidget(0, 3)
        self.features.setHorizontalHeaderLabels(["Feature", "Use", "Log"])
        self.features.horizontalHeader().setSectionResizeMode(NAME, QHeaderView.ResizeMode.Stretch)
        self.features.verticalHeader().setVisible(False)
        self.features.setMaximumHeight(180)
        self.features.setToolTip("Use: embedded. Log: taken as signed log1p (skewed features: sizes, intensities)")
        self.features.itemChanged.connect(lambda _: self._features_changed())
        buttons = []
        for text, tip, action in (
                ("Default", "Shape, and per channel the mean, std, cv, p25, p75, sbr and snr intensity", "default"),
                ("All", "Use every feature shown", "all"), ("None", "Use none of the features shown", "none")):
            button = QPushButton(text)
            button.setToolTip(f"{tip} (of the features shown)" if action == "default" else tip)
            button.clicked.connect(lambda _=False, action=action: self.tick(action))
            buttons.append(button)
        self.feature_count = QLabel()

        self.only_kept = QCheckBox("Only the objects kept by the filter")
        self.only_kept.setChecked(True)
        self.only_kept.setToolTip("With limits in Filter objects (those on PC and UMAP features are not used here)")
        self.min_area = _number_box(0, 1e12, default.min_area, 1, tip="Objects with a smaller area are left out")
        self.max_area_quantile = _number_box(0, 1, default.max_area_quantile, 4, 0.001,
                                             tip="Objects with an area above this quantile are left out (merges). "
                                                 "1: none")
        self.min_z_slices = _number_box(0, 100000, default.min_z_slices, special="none",
                                        tip="3D objects spanning fewer z-slices (from the bbox columns) are left out")
        self.pca_mode = QComboBox()
        self.pca_mode.addItems(PCA_MODES)
        self.pca_variance = _number_box(0.5, 1, default.pca_variance, 3, 0.01,
                                        tip="PCA keeps the components explaining this fraction of the variance")
        self.pca_components = _number_box(1, 10000, 10, tip="PCA keeps this many components")
        self.pca_mode.currentIndexChanged.connect(self._pca_mode_changed)
        self.n_neighbors = _number_box(2, 100000, default.n_neighbors,
                                       tip="Neighbourhood size: larger keeps more of the global structure")
        self.min_dist = _number_box(0, 100, default.min_dist, 3, 0.01,
                                    tip="Smallest distance between embedded points: smaller makes tighter clusters")
        self.n_components = _number_box(1, 50, default.n_components, tip="Dimensions of the embedding")
        self.metric = QComboBox()
        self.metric.setEditable(True)
        self.metric.addItems(METRICS)
        self.metric.setCurrentText(default.metric)
        self.reproducible = QCheckBox("Reproducible, seed")
        self.reproducible.setToolTip("The same embedding every time (UMAP then runs on one thread: slower)")
        self.seed = _number_box(0, 2 ** 31 - 1, 0)
        self.seed.setEnabled(False)
        self.reproducible.toggled.connect(self.seed.setEnabled)

        self.clip = _number_box(0, 1e6, default.clip, 1, special="not clipped",
                                tip="Robust-scaled features are clipped to +/- this value")
        self.spread = _number_box(0.01, 1000, default.spread, 2, 0.1,
                                  tip="Scale of the embedded points (with Min dist, how clumped they are)")
        self.n_epochs = _number_box(0, 100000, default.n_epochs or 0, special="auto", tip="Optimisation epochs")
        self.learning_rate = _number_box(0.001, 1000, default.learning_rate, 3, 0.1,
                                         tip="Initial learning rate of the optimisation")
        self.init = QComboBox()
        self.init.addItems(["spectral", "random", "pca"])
        self.init.setCurrentText(default.init)
        self.densmap = QCheckBox("densMAP (keeps the local density; slower)")
        self.densmap.setChecked(default.densmap)
        self.low_memory = QCheckBox("Low memory neighbour search")
        self.low_memory.setChecked(default.low_memory)
        self.n_jobs = _number_box(0, 1024, max(default.n_jobs, 0), special="all cores", tip="Threads of UMAP")
        more = _form(("Clip", self.clip), ("Spread", self.spread), ("Epochs", self.n_epochs),
                     ("Learning rate", self.learning_rate), ("Init", self.init), ("Threads", self.n_jobs),
                     self.densmap, self.low_memory)
        toggle = make_collapsible_toggle("More settings", [more])

        self.compute_button = QPushButton("Compute PCA + UMAP")
        self.compute_button.clicked.connect(self.compute)
        self.compute_holder = make_button_holder(self.compute_button)
        self.status = QLabel()
        self.status.setWordWrap(True)
        self.command = QLineEdit()
        self.command.setReadOnly(True)
        self.command.setToolTip("The same embedding with zarrsmith embed, of every object of the table(s): the "
                                "ticked images and the limits of the filter are not part of it")
        copy = QPushButton("Copy")
        copy.clicked.connect(self.copy)
        self.output = path_field("w", "table with the embedding .csv", filter="*.csv")
        self.output.changed.connect(lambda *_: self.update_command())
        self.save_button = QPushButton("Save table with embedding")
        self.save_button.clicked.connect(self.save)
        self.save_holder = make_button_holder(self.save_button)
        self.save_holder.setEnabled(False)

        for box in (self.min_area, self.max_area_quantile, self.min_z_slices, self.pca_variance, self.pca_components,
                    self.n_neighbors, self.min_dist, self.n_components, self.seed, self.clip, self.spread,
                    self.n_epochs, self.learning_rate, self.n_jobs):
            box.valueChanged.connect(lambda _: self.update_command())
        for box in (self.pca_mode, self.metric, self.init):
            box.currentTextChanged.connect(lambda _: self.update_command())
        for check in (self.reproducible, self.densmap, self.low_memory):
            check.toggled.connect(lambda _: self.update_command())

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.search)
        layout.addWidget(self.features)
        layout.addWidget(_line(*buttons, (self.feature_count, 1)))
        layout.addWidget(_form(
            ("Objects", self.only_kept),
            ("Min area", _line((self.min_area, 1), "max area quantile", (self.max_area_quantile, 1))),
            ("Min z-slices", self.min_z_slices),
            ("PCA", _line((self.pca_mode, 1), (self.pca_variance, 1), (self.pca_components, 1))),
            ("Neighbours", _line((self.n_neighbors, 1), "min dist", (self.min_dist, 1))),
            ("Dimensions", _line((self.n_components, 1), "metric", (self.metric, 1))),
            ("", _line(self.reproducible, (self.seed, 1)))))
        layout.addWidget(toggle)
        layout.addWidget(more)
        layout.addWidget(self.compute_holder)
        layout.addWidget(self.status)
        layout.addWidget(_form(("Command", _line((self.command, 1), copy)), ("Output", self.output.native)))
        layout.addWidget(self.save_holder)
        self._pca_mode_changed()
        self.session_changed()

    # ----------------------------------------------------------------- features
    def session_changed(self):
        """A table was loaded (or cleared): its features are listed (ticked as before, else as by default)."""
        s = self.explorer.session
        self._embedding = self._settings = None
        self.save_holder.setEnabled(False)
        self._candidates = [] if s is None else candidate_features(s.table, {s.label_column})
        self.features.blockSignals(True)
        self.features.setRowCount(len(self._candidates))
        for r, name in enumerate(self._candidates):
            used, log = self._choices.get(name, (is_default_feature(name), is_log_feature(name)))
            item = QTableWidgetItem(name)
            item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
            self.features.setItem(r, NAME, item)
            self.features.setItem(r, USE, _check_item(used))
            self.features.setItem(r, LOG, _check_item(log))
        self.features.resizeColumnsToContents()
        self.features.horizontalHeader().setSectionResizeMode(NAME, QHeaderView.ResizeMode.Stretch)
        self.features.blockSignals(False)
        self._show_matching()
        if s is not None:
            paths = s.table_paths  # the output: beside the table (never the table), unless one was chosen
            default = str(Path(output_path(paths[0]) if len(paths) == 1 else combined_output_path(paths)).absolute())
            if not field_path(self.output) or field_path(self.output) == self._default_output:
                self.output.value = default
            self._default_output = default
        self.status.setText("Load a table to embed its objects." if s is None else
                            "Tick the features, then Compute: the objects of the ticked images are embedded.")
        self._features_changed()

    def _checked(self, r, column):
        return self.features.item(r, column).checkState() == Qt.CheckState.Checked

    def chosen(self):
        """``(features, log features)`` ticked, in the order of the list."""
        rows = range(self.features.rowCount())
        features = [self._candidates[r] for r in rows if self._checked(r, USE)]
        return features, [self._candidates[r] for r in rows if self._checked(r, USE) and self._checked(r, LOG)]

    def _features_changed(self):
        for r, name in enumerate(self._candidates):
            self._choices[name] = (self._checked(r, USE), self._checked(r, LOG))
        features, log = self.chosen()
        self.feature_count.setText(f"{len(features)} of {len(self._candidates)} used, {len(log)} as log")
        self.update_command()

    def _show_matching(self):
        """Only the features whose name has the text of the search (or matches it: ``*_ch1_*``)."""
        text = self.search.text().strip().lower()
        pattern = any(c in text for c in "*?[")
        for r, name in enumerate(self._candidates):
            name = name.lower()
            shown = not text or (fnmatch.fnmatchcase(name, text) if pattern else text in name)
            self.features.setRowHidden(r, not shown)

    def tick(self, action):
        """``"default"``, ``"all"`` or ``"none"`` for the features shown."""
        self.features.blockSignals(True)
        for r, name in enumerate(self._candidates):
            if self.features.isRowHidden(r):
                continue
            use = {"all": True, "none": False}.get(action, is_default_feature(name))
            self.features.item(r, USE).setCheckState(Qt.CheckState.Checked if use else Qt.CheckState.Unchecked)
            if action == "default":
                log = is_log_feature(name)
                self.features.item(r, LOG).setCheckState(Qt.CheckState.Checked if log else Qt.CheckState.Unchecked)
        self.features.blockSignals(False)
        self._features_changed()

    # ----------------------------------------------------------------- settings
    def _pca_mode_changed(self, *_):
        mode = self.pca_mode.currentIndex()
        self.pca_variance.setVisible(mode == 0)
        self.pca_components.setVisible(mode == 1)

    def settings(self):
        """The :class:`EmbedSettings` of the panel."""
        mode = self.pca_mode.currentIndex()
        return EmbedSettings(
            min_area=self.min_area.value(), max_area_quantile=self.max_area_quantile.value(),
            min_z_slices=self.min_z_slices.value(), clip=self.clip.value(), pca=mode != 2,
            pca_variance=self.pca_variance.value(), pca_components=self.pca_components.value() if mode == 1 else None,
            n_neighbors=self.n_neighbors.value(), min_dist=self.min_dist.value(), spread=self.spread.value(),
            n_components=self.n_components.value(), metric=self.metric.currentText().strip() or "euclidean",
            n_epochs=self.n_epochs.value() or None, learning_rate=self.learning_rate.value(),
            init=self.init.currentText(), densmap=self.densmap.isChecked(),
            random_state=self.seed.value() if self.reproducible.isChecked() else None,
            n_jobs=self.n_jobs.value() or -1, low_memory=self.low_memory.isChecked())

    def objects(self):
        """Whether each row of the table is embedded: those of the ticked images, kept by the filter (when
        asked; its limits on the outputs of an embedding are not used)."""
        explorer, s = self.explorer, self.explorer.session
        among = np.zeros(len(s.table), bool)
        for i in explorer._ticked:
            among[s.sources[i].rows] = True
        limits = {c: bounds for c, bounds in explorer.filter.limits().items() if not OUTPUT_COLUMN.match(c)}
        if limits and self.only_kept.isChecked():
            among &= limits_mask(s.table_with_own_numbers(), limits)
        return among

    def command_text(self):
        """``zarrsmith embed`` with the tables, features and settings of the panel."""
        s = self.explorer.session
        if s is None:
            return ""
        words = ["zarrsmith", "embed", "-i", *s.table_paths]
        output = field_path(self.output)
        if len(s.table_paths) > 1:
            words += ["--joint", "-oc", output or self._default_output]
        elif output and output != str(output_path(s.table_paths[0])):
            words += ["-oc", output]
        words += feature_options(self._candidates, *self.chosen())
        words += self.settings().command_options()
        return " ".join(map(_quoted, words))

    def update_command(self):
        self.command.setText(self.command_text())

    def copy(self):
        QGuiApplication.clipboard().setText(self.command.text())
        show_info(f"Copied: {self.command.text()}")

    # ----------------------------------------------------------------- compute
    def compute(self):
        s = self.explorer.session
        if self._worker is not None or s is None:
            return
        features, log = self.chosen()
        if not features:
            show_warning("Tick the features to embed")
            return
        among, settings = self.objects(), self.settings()
        self.compute_holder.setEnabled(False)
        self.status.setText(f"Embedding {int(among.sum())} objects with {len(features)} features ... (the first "
                            "time, UMAP is compiled first: up to a minute more)")
        self._worker = create_worker(
            embed, s.table, features, log, settings, among,
            _connect={"returned": partial(self._computed, s, settings), "errored": self._failed,
                      "finished": self._finished})

    def _computed(self, session, settings, embedding):
        explorer, s = self.explorer, self.explorer.session
        if s is not session:  # another table was loaded meanwhile
            return
        self._embedding, self._settings = embedding, settings
        print(embedding.summary())
        self.status.setText(embedding.summary())
        s.keep_plotter_columns()  # the plotter's own columns (clusters, ...) before the features change
        stale = [c for c in s.own_columns if OUTPUT_COLUMN.match(str(c)) and c not in embedding.columns]
        for column in stale:  # e.g. PC8 of an earlier embedding with more components
            s.drop_own_column(column)
        for name, values in embedding.columns.items():
            if name == INCLUDED:  # a category, as kept: 1 embedded, 0 left out
                s.set_own_column(name, values.astype(int).astype(object), categorical=True)
            else:
                s.set_own_column(name, values)
        if s.layer is not None:
            with explorer.one_replot():
                stale = [c for c in stale if c in s.layer.features.columns]
                if stale:
                    s.layer.features = s.layer.features.drop(columns=stale)
                explorer._set_features()
                y = f"{UMAP}2" if f"{UMAP}2" in embedding.columns else explorer._plot_axes()[1]
                explorer._set_plot_features(f"{UMAP}1", y, explorer._plot_axes()[2])
        explorer.filter.session_changed()  # limits on the PC and UMAP features
        self.save_holder.setEnabled(True)

    # ----------------------------------------------------------------- save
    def may_write(self, path):
        """Whether to write the table to ``path``: asked when it replaces a file, the more so a loaded table."""
        loaded = {Path(p).resolve() for p in self.explorer.session.table_paths}
        if path.resolve() in loaded:
            return ask_yes_no("Replace the loaded table?", f"{path} is a table you loaded. Replace it with the table "
                              "and the embedding? Its rows and columns are kept, the embedding columns added (those "
                              "of an earlier embedding replaced).\n\nNo: choose another Output.")
        if path.exists():
            return ask_yes_no("Replace the file?", f"{path} exists. Replace it?")
        return True

    def save(self):
        s = self.explorer.session
        if self._worker is not None or s is None:
            return
        if self._embedding is None:
            show_warning("Compute an embedding first")
            return
        output = field_path(self.output) or self._default_output
        if not output.lower().endswith(".csv"):
            show_warning(f"Not saving to {output}: the output is a .csv file")
            return
        if not self.may_write(Path(output)):
            return
        self.save_holder.setEnabled(False)
        self.status.setText(f"Saving {Path(output).name} ...")
        self._worker = create_worker(
            save_embedding, s, self._embedding, self._settings, output,
            _connect={"returned": self._saved, "errored": self._failed, "finished": self._finished})

    def _saved(self, result):
        output, n = result
        message = f"Saved {n} rows with the embedding to {output} (what was done: {settings_path(output).name})"
        print(message)
        self.status.setText(message)
        show_info(message)

    def _failed(self, error):
        traceback.print_exception(error)
        self.status.setText(f"Failed: {error}")
        show_error(f"Embed: {error}")

    def _finished(self):
        self._worker = None
        self.compute_holder.setEnabled(True)
        self.save_holder.setEnabled(self._embedding is not None)
