"""The Measure and Filter sections of the Objects Explorer.

Both run the same code as the command line (``zarrsmith measure``, ``zarrsmith filter-labels``), with
the same settings, so what is found here can be run as it is by a pipeline:

* **Measure** makes the features table from the intensity and labels OME-Zarr of the panel (when there
  is no table yet), at a chosen pyramid level, writes it as a CSV and loads it.
* **Filter** keeps the objects within limits on any feature: the kept objects are counted and coloured
  in the plot and the viewer (feature ``kept``: 1 kept, 0 left out), the limits are given as the text of
  ``--filters`` / the pipeline's ``filter_properties`` (to copy), and the filtered labels (renumbered
  1..N, every pyramid level) can be written with the CSV of the kept rows.
"""
from __future__ import annotations

import traceback
from pathlib import Path

import numpy as np
from napari.qt.threading import create_worker
from napari.utils.notifications import show_error, show_info, show_warning
from qtpy.QtCore import QTimer
from qtpy.QtGui import QGuiApplication
from qtpy.QtWidgets import (
    QCheckBox, QComboBox, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QPushButton, QSpinBox, QTableWidget,
    QVBoxLayout, QWidget,
)

import zarrsmith.microscope_manager as mm
from zarrsmith.utils.labels import filter_labels, format_limits, limits_mask
from zarrsmith.utils.measure import measure_labels
from zarrsmith.utils.provenance import records

from ._explorer_widget import (
    _form, as_labels, field_path, open_labels, path_field, read_table, short_name, zarr_path,
)
from ._layout import make_button_holder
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
    name = path.name
    for suffix in (".ome.zarr", ".zarr"):
        if name.lower().endswith(suffix):
            name = name[: -len(suffix)]
            break
    return path.parent / f"{name}.csv"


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


def _is_number_column(values) -> bool:
    """Whether a column of the table holds numbers a limit can apply to (not categories or booleans)."""
    import pandas as pd

    types = pd.api.types
    return (types.is_numeric_dtype(values) and not types.is_bool_dtype(values)
            and not isinstance(values.dtype, pd.CategoricalDtype))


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
        given = field_path(self.explorer.table_field)
        if given and given.lower().endswith(".csv") and not Path(given).exists():
            return Path(given)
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
        buttons = QWidget()
        row = QHBoxLayout(buttons)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(add)
        row.addWidget(remove)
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
        text_row = QWidget()
        row = QHBoxLayout(text_row)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.text, 1)
        row.addWidget(copy)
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
            skip = {s.label_column, "index"}
            self._columns = [c for c in s.table.columns if c not in skip and _is_number_column(s.table[c])]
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
        keep = limits_mask(s.table, limits)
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
            keep = limits_mask(s.table, limits)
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
        table = read_table(s.table_path)  # the table as the pipeline reads it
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
