"""napari widget (MIF Public Datasets) that opens the public OME-Zarr datasets of the EMBL Barcelona
Mesoscopic Imaging Facility (MIF), from its mesoscopic-imaging bucket.

The bucket (:data:`PUBLIC_DATA_URL`) is public object storage. The widget reads its list on the spot:

* **when the widget opens**, the list is read and the dropdown opens by itself to choose from;
* **every time the dropdown is clicked**, the list is read again, so a dataset added to the bucket shows
  up at once, without a new ZarrSmith release.

The list is read with one small request (an S3 ``ListObjects`` with ``delimiter=/``): every top-level
folder named ``*.zarr`` is a dataset. **Choosing a dataset** shows its address and its metadata (read from
its ``zarr.json`` files, a few kB). **Open in viewer** adds it to the viewer lazily: napari then reads
only the tiles of the pyramid level it shows.

Without an internet connection (or when the bucket cannot be reached), the widget shows a warning and
reads nothing: no data is downloaded and nothing is cached on disk.
"""
from __future__ import annotations

import html
import re
import socket
import traceback
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime

import numpy as np
from napari import current_viewer
from napari.qt.threading import create_worker
from napari.utils.notifications import show_info, show_warning
from qtpy.QtCore import Qt, QTimer, Signal
from qtpy.QtGui import QGuiApplication
from qtpy.QtWidgets import (
    QComboBox, QFormLayout, QHBoxLayout, QLabel, QLineEdit, QPushButton, QVBoxLayout, QWidget,
)

from ._layout import compose_dock, make_button_holder, make_section, make_title

#: The public bucket of the mesoscopic-imaging datasets.
PUBLIC_DATA_URL = "https://mif-hd.buckets.embl.de/mesoscopic-imaging"
#: Shown at the top of the widget.
DISCLAIMER = ("The datasets listed here come from the EMBL Barcelona Mesoscopic Imaging Facility (MIF). "
              "They are opened from the internet.")
#: Seconds to wait for the bucket before saying it cannot be reached.
TIMEOUT = 8
#: The namespace of the S3 listing XML.
_S3 = "{http://s3.amazonaws.com/doc/2006-03-01/}"
#: At most this many listing pages (1000 entries each), against a server that never stops paging.
_MAX_PAGES = 50


class PublicDataUnavailable(RuntimeError):
    """The bucket cannot be reached (no internet, server down) or its listing cannot be read."""


@dataclass(frozen=True)
class PublicDataset:
    """A dataset of the bucket: its display ``name`` and the ``url`` of its OME-Zarr store."""

    name: str
    url: str


# ---------------------------------------------------------------------------
# what the widget runs (no Qt)
# ---------------------------------------------------------------------------

def dataset_name(store: str) -> str:
    """The display name of a store (``LCS_Coll_mouse.ome.zarr/`` -> ``LCS_Coll_mouse``)."""
    name = store.rstrip("/").rsplit("/", 1)[-1]
    for suffix in (".ome.zarr", ".zarr"):
        if name.lower().endswith(suffix):
            return name[: -len(suffix)]
    return name


def parse_listing(xml_text: str | bytes) -> tuple[list[str], str | None]:
    """The top-level folders of one page of an S3 listing (``delimiter=/``) and the marker of the next
    page (``None`` on the last one)."""
    root = ET.fromstring(xml_text)
    if root.tag != f"{_S3}ListBucketResult":
        raise PublicDataUnavailable(f"Not an S3 bucket listing (root element {root.tag!r}).")
    # a Prefix element also sits at the top (the requested prefix): keep those of CommonPrefixes only
    prefixes = [e.findtext(f"{_S3}Prefix") for e in root.iter(f"{_S3}CommonPrefixes")]
    prefixes = [p for p in prefixes if p]
    truncated = (root.findtext(f"{_S3}IsTruncated") or "").strip().lower() == "true"
    if not truncated:
        return prefixes, None
    keys = [e.findtext(f"{_S3}Key") for e in root.iter(f"{_S3}Contents")]
    marker = root.findtext(f"{_S3}NextMarker") or max([k for k in [*prefixes, *keys] if k], default=None)
    return prefixes, marker


def _get(url: str, timeout: float) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "zarrsmith-napari"})
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def list_public_datasets(url: str = PUBLIC_DATA_URL, *, timeout: float = TIMEOUT, _get=_get) -> list[PublicDataset]:
    """The OME-Zarr datasets at the top of the public bucket ``url``, by name.

    Reads the bucket listing only (no image data). Raises :class:`PublicDataUnavailable` when the
    bucket cannot be reached (no internet connection, timeout, server error) or answers something
    that is not a bucket listing.
    """
    base = url.rstrip("/")
    folders, marker = [], None
    for _ in range(_MAX_PAGES):
        query = {"delimiter": "/"}
        if marker:
            query["marker"] = marker
        try:
            page = _get(f"{base}?{urllib.parse.urlencode(query)}", timeout)
        except urllib.error.HTTPError as e:
            raise PublicDataUnavailable(f"{base} answered HTTP {e.code} ({e.reason}).") from e
        except (urllib.error.URLError, socket.timeout, TimeoutError, OSError) as e:
            reason = getattr(e, "reason", e)
            raise PublicDataUnavailable(f"Cannot reach {base}: {reason}. Check the internet connection.") from e
        try:
            prefixes, marker = parse_listing(page)
        except ET.ParseError as e:
            raise PublicDataUnavailable(f"{base} did not answer a bucket listing: {e}") from e
        folders += prefixes
        if marker is None:
            break
    stores = sorted({f for f in folders if f.rstrip("/").lower().endswith(".zarr")}, key=str.lower)
    return [PublicDataset(dataset_name(s), f"{base}/{s.rstrip('/')}") for s in stores]


def read_dataset(url: str):
    """The OME-Zarr image at ``url``, from its metadata only (runs in a background thread): the levels
    are lazy arrays, read when napari shows them."""
    import zarrsmith.microscope_manager as mm

    return mm.ZarrManager(url)


def dataset_contrast_limits(image):
    """The contrast of each channel: the display windows stored in the file (no pixel is read), else from
    the coarsest level (which is then downloaded)."""
    from ._explorer_widget import image_contrast_limits

    windows = image.metadata.get("channel_windows")
    if windows and all(w is not None for w in windows):
        return [tuple(float(v) for v in w) for w in windows]
    return image_contrast_limits(image)


#: Short names of the common units.
_UNITS = {"micrometer": "\u00b5m", "millimeter": "mm", "nanometer": "nm", "meter": "m", "second": "s",
          "millisecond": "ms", "minute": "min", "hour": "h"}


def _unit(unit) -> str:
    return _UNITS.get(str(unit), str(unit)) if unit else ""


def _times(values) -> str:
    return " \u00d7 ".join(f"{v:g}" if isinstance(v, float) else str(v) for v in values)


def _bytes(n: float) -> str:
    for unit in ("B", "kB", "MB", "GB", "TB"):
        if n < 1000 or unit == "TB":
            return f"{n:.3g} {unit}"
        n /= 1000


def _extent(values, unit) -> str:
    """A physical size, in mm when its micrometres run into the thousands."""
    if unit == "micrometer" and max(values, default=0) >= 1000:
        return f"{_times([round(v / 1000, 2) for v in values])} mm"
    return f"{_times([round(v, 2) for v in values])} {_unit(unit)}".strip()


#: An ORCID iD, bare or as its https://orcid.org/ address.
_ORCID = re.compile(r"^(?:https?://orcid\.org/)?(\d{4}-\d{4}-\d{4}-\d{3}[\dX])$")


def _person(person) -> str:
    """A person of the credits as rich text: the name (linked to the ORCID record when there is one) and
    the role. A plain string is a name."""
    if isinstance(person, str):
        return html.escape(person)
    if not isinstance(person, dict) or not person.get("name"):
        return ""
    text = html.escape(str(person["name"]))
    orcid = _ORCID.match(str(person.get("orcid") or "").strip())
    if orcid:
        text = f"<a href='https://orcid.org/{orcid.group(1)}'>{text}</a>"
    role = person.get("role")
    return f"{text} ({html.escape(str(role))})" if role else text


def _people(people) -> str:
    people = people if isinstance(people, list) else [people]
    return ", ".join(t for t in (_person(p) for p in people) if t)


def _lab(lab) -> str:
    """The lab of the credits: its name and institute, and its head."""
    if isinstance(lab, str):
        return html.escape(lab)
    if not isinstance(lab, dict):
        return ""
    text = html.escape(", ".join(str(lab[k]) for k in ("name", "institute") if lab.get(k)))
    head = _people(lab.get("head")) if lab.get("head") else ""
    return f"{text} (head: {head})" if text and head else text or head


def _microscope(microscope) -> str:
    """The microscope of the credits: its name, then its type and manufacturer."""
    if isinstance(microscope, str):
        return html.escape(microscope)
    if not isinstance(microscope, dict):
        return ""
    details = ", ".join(str(microscope[k]) for k in ("type", "manufacturer") if microscope.get(k))
    name = str(microscope.get("name") or "")
    return html.escape(f"{name} ({details})" if name and details else name or details)


def _objective(objective) -> str:
    """The objective of the credits: magnification, numerical aperture, immersion (``4x, NA 0.28, air``)."""
    if isinstance(objective, (str, int, float)) and not isinstance(objective, bool):
        return html.escape(f"{objective:g}x" if isinstance(objective, (int, float)) else objective)
    if not isinstance(objective, dict):
        return ""
    parts = []
    magnification, na = objective.get("magnification"), objective.get("numerical_aperture")
    if magnification not in (None, ""):
        parts.append(f"{magnification:g}x" if isinstance(magnification, (int, float)) else str(magnification))
    if na not in (None, ""):
        parts.append(f"NA {na:g}" if isinstance(na, (int, float)) else f"NA {na}")
    parts += [str(objective[k]) for k in ("immersion", "name") if objective.get(k)]
    return html.escape(", ".join(parts))


def _sample(sample) -> tuple[str, str]:
    """The sample of the credits: its organism (a plain string is the organism) and its preparation."""
    if isinstance(sample, str):
        return html.escape(sample), ""
    if not isinstance(sample, dict):
        return "", ""
    return (html.escape(str(sample.get("organism") or "")),
            html.escape(str(sample.get("preparation") or "")))


def credits_summary(credits) -> list[tuple[str, str]]:
    """The rows of the ``credits`` attribute of a dataset (see the documentation of the widget): the lab,
    the people of the project, who acquired the data and with which microscope and objective, and the
    sample and its preparation. Anything missing or malformed is left out."""
    if not isinstance(credits, dict):
        return []
    project = credits.get("project") if isinstance(credits.get("project"), dict) else {}
    acquisition = credits.get("acquisition") if isinstance(credits.get("acquisition"), dict) else {}
    rows = [("Lab", _lab(credits.get("lab"))),
            ("People", _people(project.get("people") or [])),
            ("Acquired by", _people(acquisition.get("acquired_by") or [])),
            ("Microscope", _microscope(acquisition.get("microscope", credits.get("microscope")))),
            ("Objective", _objective(acquisition.get("objective", credits.get("objective"))))]
    organism, preparation = _sample(credits.get("sample"))
    rows += [("Sample", organism), ("Preparation", preparation)]
    return [(name, value) for name, value in rows if value]


def dataset_summary(image) -> list[tuple[str, str]]:
    """What the metadata panel shows of an image: ``(label, value)`` rows, the values in Qt rich text."""
    from zarrsmith.utils.visualize import channel_names

    from ._dataset_helpers import dataset_axes

    md, axes = image.metadata, dataset_axes(image)
    shape = dict(zip(axes, image.data[0].shape))
    spatial = [a for a in axes if a in "zyx"]
    esc = html.escape
    rows = credits_summary((md.get("extra_attributes") or {}).get("credits"))
    if "c" in shape:
        names = channel_names(md, shape["c"])
        colours = md.get("channel_colors") or []
        colours = colours if len(colours) == len(names) else [None] * len(names)
        rows.append(("Channels", ", ".join(
            (f"<span style='color:#{esc(str(c).lstrip('#')[:6])}'>\u25a0</span> " if c else "") + esc(n)
            for n, c in zip(names, colours))))
    if "t" in shape:
        step = md.get("time_increment")
        every = f", every {step:g} {_unit(md.get('time_increment_unit'))}".rstrip() if step else ""
        rows.append(("Timepoints", f"{shape['t']}{every}"))
    rows.append(("Size", f"{_times([shape[a] for a in spatial])} px ({''.join(spatial)})"))
    scales, units = md.get("scales"), list(md.get("units") or [])
    if scales:
        unit = units[0] if units and len(set(units)) == 1 else None
        voxel = scales[0][:len(spatial)]
        rows.append(("Voxel", f"{_times(voxel)} {_unit(unit)}".strip()))
        rows.append(("Extent", _extent([shape[a] * s for a, s in zip(spatial, voxel)], unit)))
    levels = [tuple(d.shape[axes.index(a)] for a in spatial) for d in image.data]
    rows.append(("Levels", f"{len(levels)}: {_times(levels[0])} to {_times(levels[-1])}"
                 if len(levels) > 1 else "1"))
    dtype = np.dtype(md.get("dtype") or image.data[0].dtype)
    rows.append(("Data", f"{dtype}, {_bytes(float(np.prod(image.data[0].shape)) * dtype.itemsize)} "
                         "uncompressed at full resolution"))
    chunks = (md.get("chunksize") or [None])[0]
    if chunks:
        shards = (md.get("shards") or [None])[0]
        stored = f"chunks {_times([chunks[axes.index(a)] for a in spatial])}"
        if shards:
            stored += f" in shards of {_times([shards[axes.index(a)] for a in spatial])}"
        rows.append(("Stored", stored))
    version = md.get("ngff_version")
    rows.append(("Format", f"OME-Zarr {version or '?'}, Zarr v{md.get('zarr_format') or '?'}"))
    steps = (md.get("extra_attributes") or {}).get("provenance:steps") or []
    if steps:
        software = steps[0].get("software") or {}
        made = " ".join(str(software.get(k)) for k in ("name", "version") if software.get(k))
        when = str(steps[0].get("ended") or "")[:10]
        rows.append(("Made with", esc(", ".join(x for x in (made, when) if x)) or "?"))
    return rows


# ---------------------------------------------------------------------------
# widget
# ---------------------------------------------------------------------------

class DatasetMenu(QComboBox):
    """A dropdown that says when the user opens it (:attr:`opening`), so its list can be read again then.
    :meth:`show_list` opens it without saying so."""

    opening = Signal()

    def showPopup(self):  # noqa: N802 - Qt name
        self.opening.emit()
        super().showPopup()

    def show_list(self):
        super().showPopup()


class PublicDataPanel(QWidget):
    """The panel: the datasets of the bucket in a dropdown (read again each time it opens), the address and
    metadata of the chosen one, and a button that opens it in the viewer."""

    def __init__(self, viewer, url: str = PUBLIC_DATA_URL, lister=list_public_datasets, reader=read_dataset):
        super().__init__()
        self.viewer, self.url = viewer, url
        self._lister, self._reader = lister, reader
        self._listing = self._reading = self._opening = None  # running workers
        self._first = True  # the first list (when the widget opens) opens the dropdown by itself
        self.datasets: list[PublicDataset] = []
        self._images: dict[str, object] = {}  # url -> image whose metadata was read (in memory only)
        self._failed: set[str] = set()  # urls whose metadata could not be read, until chosen again

        self.menu = DatasetMenu()
        self.menu.setPlaceholderText("Listing the datasets ...")
        self.menu.setToolTip("The datasets of the public bucket: the list is read again each time you open it.")
        self.menu.opening.connect(self.refresh)
        self.menu.currentIndexChanged.connect(lambda *_: self._selected())
        self.menu.activated.connect(lambda *_: self._chosen())
        self.status = QLabel("")
        self.status.setWordWrap(True)

        self.address = QLineEdit()
        self.address.setReadOnly(True)
        self.address.setPlaceholderText("The address of the chosen dataset")
        self.copy_button = QPushButton("Copy")
        self.copy_button.setToolTip("Copy the address")
        self.copy_button.clicked.connect(lambda: QGuiApplication.clipboard().setText(self.address.text()))
        address_row = QWidget()
        row = QHBoxLayout(address_row)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.address, 1)
        row.addWidget(self.copy_button)

        self.metadata = QWidget()
        self.metadata_form = QFormLayout(self.metadata)
        self.metadata_form.setContentsMargins(0, 0, 0, 0)
        self.metadata_form.setLabelAlignment(Qt.AlignRight | Qt.AlignTop)

        self.open_button = QPushButton("Open in viewer")
        self.open_button.setToolTip("Add the dataset to the viewer. Only the tiles you look at are downloaded.")
        self.open_button.clicked.connect(lambda: self.open())
        self.info = QLabel("")
        self.info.setWordWrap(True)

        disclaimer = QLabel(DISCLAIMER)
        disclaimer.setObjectName("zarrsmithDisclaimer")
        disclaimer.setWordWrap(True)
        source = QLabel(f"From <a href='{url}'>{url}</a>")
        source.setOpenExternalLinks(True)
        source.setWordWrap(True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(make_section(disclaimer))
        layout.addWidget(make_section(make_title("MIF public datasets:"), source, self.menu, self.status))
        layout.addWidget(make_section(make_title("Dataset:"), address_row, self.metadata,
                                      make_button_holder(self.open_button), self.info))
        layout.addStretch(1)
        self._show_metadata(None)
        self._update_buttons()
        self.refresh()

    def current(self) -> PublicDataset | None:
        i = self.menu.currentIndex()
        return self.datasets[i] if 0 <= i < len(self.datasets) else None

    def _update_buttons(self):
        dataset = self.current()
        self.open_button.setEnabled(dataset is not None and self._opening is None)
        self.copy_button.setEnabled(dataset is not None)

    # ----------------------------------------------------------------- listing
    def refresh(self):
        """Read the list of the bucket in the background (nothing is read if it cannot be reached)."""
        if self._listing is not None:
            return
        self.status.setText("Updating the list ...")
        self._listing = create_worker(self._lister, self.url, _connect={
            "returned": self._listed, "errored": self._list_failed,
            "finished": lambda: setattr(self, "_listing", None)})

    def _listed(self, datasets):
        datasets = list(datasets)
        n, when = len(datasets), datetime.now().strftime("%H:%M:%S")
        self.status.setText(f"{n} dataset{'s' if n != 1 else ''} available (list read at {when})." if n
                            else f"No dataset found in the bucket (list read at {when}).")
        self.menu.setPlaceholderText("Choose a dataset" if n else "No dataset: click to look again")
        if datasets != self.datasets:  # else leave the dropdown alone (it may be open)
            shown = self.current()
            self.datasets = datasets
            urls = {d.url for d in datasets}
            self._images = {u: im for u, im in self._images.items() if u in urls}
            was_open = self.menu.view().isVisible()
            self.menu.blockSignals(True)
            self.menu.clear()
            self.menu.addItems([d.name for d in datasets])
            self.menu.setCurrentIndex(datasets.index(shown) if shown in datasets else -1)
            self.menu.blockSignals(False)
            if self.current() != shown:  # the dataset shown left the bucket
                self._selected()
            if was_open:  # show the new list at its new size
                self.menu.hidePopup()
                self.menu.show_list()
        if self._first:
            self._first = False
            QTimer.singleShot(0, self._show_first_list)

    def _show_first_list(self):
        """Open the dropdown to choose from, when the widget has just opened and is on screen."""
        if self.isVisible() and self.datasets:
            self.menu.show_list()

    def _list_failed(self, error):
        self._first = False
        self.menu.hidePopup()
        self.datasets, self._images = [], {}
        self.menu.clear()
        self.menu.setPlaceholderText("No connection: click to try again")
        message = (f"No internet connection, or the public data server cannot be reached: the datasets "
                   f"cannot be listed and nothing was downloaded. Click the dropdown to try again.\n({error})")
        self.status.setText(message)
        show_warning(message)

    # ----------------------------------------------------------------- the chosen dataset
    def _chosen(self):
        """The user picked an item (perhaps the one already shown): read its metadata again if it failed."""
        dataset = self.current()
        if dataset is not None and dataset.url in self._failed:
            self._failed.discard(dataset.url)
            self._selected()

    def _selected(self):
        dataset = self.current()
        self.address.setText(dataset.url if dataset else "")
        self.address.setToolTip(dataset.url if dataset else "")  # whole, when the field is too narrow
        self.address.setCursorPosition(0)
        self.info.setText("")
        self._update_buttons()
        if dataset is None:
            self._show_metadata(None)
        elif dataset.url in self._images:
            self._show_metadata(dataset_summary(self._images[dataset.url]))
        elif dataset.url in self._failed:
            self._show_metadata(f"Could not read the metadata of {dataset.name}: choose it again to retry.")
        else:
            self._show_metadata("Reading the metadata ...")
            self._read(dataset)

    def _read(self, dataset):
        if self._reading is not None:  # read when the running one ends (see _read_finished)
            return
        self._reading = create_worker(self._reader, dataset.url, _connect={
            "returned": lambda image: self._read_done(dataset, image),
            "errored": lambda error: self._read_failed(dataset, error),
            "finished": self._read_finished})

    def _read_done(self, dataset, image):
        self._images[dataset.url] = image
        if self.current() == dataset:
            self._show_metadata(dataset_summary(image))

    def _read_failed(self, dataset, error):
        self._failed.add(dataset.url)
        if self.current() == dataset:
            message = (f"Could not read the metadata of {dataset.name}: check the internet connection. "
                       f"Choose it again to retry.\n({type(error).__name__}: {error})")
            self._show_metadata(message)
            show_warning(message)

    def _read_finished(self):
        self._reading = None
        dataset = self.current()  # another dataset was chosen meanwhile
        if dataset is not None and dataset.url not in self._images and dataset.url not in self._failed:
            self._read(dataset)

    def _show_metadata(self, rows):
        """Fill the metadata panel: ``(label, rich text)`` rows, a message, or ``None`` (nothing chosen)."""
        while self.metadata_form.rowCount():
            self.metadata_form.removeRow(0)
        if rows is None or isinstance(rows, str):
            label = QLabel(rows or "Choose a dataset to see its metadata.")
            label.setWordWrap(True)
            self.metadata_form.addRow(label)
            return
        for name, value in rows:
            label = QLabel(value)
            label.setTextFormat(Qt.RichText)
            label.setWordWrap(True)
            label.setTextInteractionFlags(Qt.TextBrowserInteraction)  # selectable, ORCID links clickable
            label.setOpenExternalLinks(True)
            self.metadata_form.addRow(f"{name}:", label)

    # ----------------------------------------------------------------- opening
    def open(self, dataset: PublicDataset | None = None):
        """Add ``dataset`` (default: the chosen one) to the viewer, in the background."""
        dataset = dataset or self.current()
        if dataset is None or self._opening is not None:
            return
        self.info.setText(f"Opening {dataset.name} ...")
        image = self._images.get(dataset.url)
        reader = self._reader

        def prepare():
            im = image if image is not None else reader(dataset.url)
            return im, dataset_contrast_limits(im)

        self._opening = create_worker(prepare, _connect={
            "returned": lambda result: self._opened(dataset, result),
            "errored": lambda error: self._open_failed(dataset, error),
            "finished": self._open_finished})
        self._update_buttons()

    def _opened(self, dataset, result):
        from zarrsmith.utils.display_window import widen_contrast_ranges

        from ._explorer_widget import add_image_layers

        image, limits = result
        self._images[dataset.url] = image
        layers = list(add_image_layers(self.viewer, image, dataset.name, limits))
        widen_contrast_ranges(layers)  # the slider over the whole dtype range, from the stored window
        if layers:
            self.viewer.reset_view()
        self.info.setText(f"Opened {dataset.name} in the viewer.")
        show_info(f"Opened {dataset.name} from {dataset.url}")

    def _open_failed(self, dataset, error):
        traceback.print_exception(error)
        message = (f"Could not open {dataset.name}: check the internet connection. Nothing was added to the "
                   f"viewer.\n({type(error).__name__}: {error})")
        self.info.setText(message)
        show_warning(message)

    def _open_finished(self):
        self._opening = None
        self._update_buttons()


def public_data_widget():
    """The MIF Public Datasets dock. It exposes ``dock.panel`` (:class:`PublicDataPanel`)."""
    panel = PublicDataPanel(current_viewer())
    dock = compose_dock(panel)
    dock.panel = panel
    return dock
