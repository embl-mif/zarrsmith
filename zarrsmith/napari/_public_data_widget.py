"""napari widget that opens the public OME-Zarr datasets of the EMBL mesoscopic-imaging bucket.

The bucket (:data:`PUBLIC_DATA_URL`) is public object storage. The widget lists it every time it
opens, so a dataset added to the bucket shows up the next time napari starts, without a new
ZarrSmith release. **Refresh** lists it again.

* The list is read with one small request (an S3 ``ListObjects`` with ``delimiter=/``): every
  top-level folder named ``*.zarr`` is a dataset.
* **Open in viewer** reads the dataset's metadata (a few kB) and adds it to the viewer lazily: napari
  then reads only the tiles of the pyramid level it shows, as you look around.
* Without an internet connection (or when the bucket cannot be reached), the widget shows a warning
  and reads nothing: no data is downloaded and nothing is cached.
"""
from __future__ import annotations

import socket
import traceback
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime

from napari import current_viewer
from napari.qt.threading import create_worker
from napari.utils.notifications import show_info, show_warning
from qtpy.QtWidgets import QComboBox, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from ._layout import compose_dock, make_button_holder, make_section, make_title

#: The public bucket of the mesoscopic-imaging datasets.
PUBLIC_DATA_URL = "https://mif-hd.buckets.embl.de/mesoscopic-imaging"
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


def open_dataset(url: str):
    """The OME-Zarr image at ``url`` (runs in a background thread): ``(image, contrast limits)``. Reads the
    metadata only when it records display windows; else the contrast comes from the coarsest level."""
    import zarrsmith.microscope_manager as mm

    from ._explorer_widget import image_contrast_limits

    image = mm.ZarrManager(url)
    windows = image.metadata.get("channel_windows")
    if windows and all(w is not None for w in windows):
        return image, [tuple(float(v) for v in w) for w in windows]
    return image, image_contrast_limits(image)


def describe(image) -> str:
    """One line about an opened image: channels, full-resolution size, voxel size, levels."""
    from ._dataset_helpers import dataset_axes
    from zarrsmith.utils.visualize import channel_names

    axes = dataset_axes(image)
    shape = dict(zip(axes, image.data[0].shape))
    parts = []
    if "c" in shape:
        parts.append(f"{shape['c']} ch ({', '.join(channel_names(image.metadata, shape['c']))})")
    parts.append(" x ".join(str(shape[a]) for a in axes if a != "c") + f" px ({axes.replace('c', '')})")
    scales, units = image.metadata.get("scales"), image.metadata.get("units")
    if scales:
        unit = f" {units[0]}" if units and len(set(units)) == 1 else ""
        parts.append("voxel " + " x ".join(f"{s:g}" for s in scales[0]) + unit)
    parts.append(f"{len(image.data)} levels")
    return ", ".join(parts)


# ---------------------------------------------------------------------------
# widget
# ---------------------------------------------------------------------------

class PublicDataPanel(QWidget):
    """The panel: the datasets of the bucket in a menu, and a button to open the chosen one."""

    def __init__(self, viewer, url: str = PUBLIC_DATA_URL, lister=list_public_datasets, opener=open_dataset):
        super().__init__()
        self.viewer, self.url = viewer, url
        self._lister, self._opener = lister, opener
        self._listing = self._opening = None  # running workers
        self.datasets: list[PublicDataset] = []

        self.menu = QComboBox()
        self.menu.setToolTip("The datasets of the public bucket, listed when the widget opens")
        self.menu.currentIndexChanged.connect(lambda *_: self._selected())
        self.refresh_button = QPushButton("Refresh")
        self.refresh_button.setToolTip(f"List the datasets of {url} again")
        self.refresh_button.clicked.connect(self.refresh)
        menu_row = QWidget()
        row = QHBoxLayout(menu_row)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.menu, 1)
        row.addWidget(self.refresh_button)
        self.status = QLabel("")
        self.status.setWordWrap(True)
        self.open_button = QPushButton("Open in viewer")
        self.open_button.setToolTip("Add the dataset to the viewer. Only the tiles you look at are downloaded.")
        self.open_button.clicked.connect(self.open)
        self.info = QLabel("")
        self.info.setWordWrap(True)
        self.info.setOpenExternalLinks(True)

        source = QLabel(f"From <a href='{url}'>{url}</a>")
        source.setOpenExternalLinks(True)
        source.setWordWrap(True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.addWidget(make_section(make_title("Public datasets:"), source, menu_row, self.status,
                                      make_button_holder(self.open_button), self.info))
        layout.addStretch(1)
        self.open_button.setEnabled(False)
        self.refresh()

    def current(self) -> PublicDataset | None:
        i = self.menu.currentIndex()
        return self.datasets[i] if 0 <= i < len(self.datasets) else None

    # ----------------------------------------------------------------- listing
    def refresh(self):
        """List the bucket in the background (nothing is read if it cannot be reached)."""
        if self._listing is not None:
            return
        self.refresh_button.setEnabled(False)
        self.open_button.setEnabled(False)
        self.status.setText("Listing the public datasets ...")
        self._listing = create_worker(self._lister, self.url, _connect={
            "returned": self._listed, "errored": self._list_failed,
            "finished": self._list_finished})

    def _listed(self, datasets):
        chosen = self.current()
        self.datasets = list(datasets)
        self.menu.blockSignals(True)
        self.menu.clear()
        self.menu.addItems([d.name for d in self.datasets])
        names = [d.name for d in self.datasets]
        if chosen is not None and chosen.name in names:
            self.menu.setCurrentIndex(names.index(chosen.name))
        self.menu.blockSignals(False)
        when = datetime.now().strftime("%H:%M")
        n = len(self.datasets)
        self.status.setText(f"{n} dataset{'s' if n != 1 else ''} available (listed at {when})." if n
                            else f"No dataset found in the bucket (listed at {when}).")
        self._selected()

    def _list_failed(self, error):
        self.datasets = []
        self.menu.clear()
        message = (f"No internet connection, or the public data server cannot be reached: the datasets "
                   f"cannot be listed and nothing was downloaded. Click Refresh to try again.\n({error})")
        self.status.setText(message)
        show_warning(message)

    def _list_finished(self):
        self._listing = None
        self.refresh_button.setEnabled(True)
        self.open_button.setEnabled(self.current() is not None and self._opening is None)

    def _selected(self):
        dataset = self.current()
        self.info.setText(f"<a href='{dataset.url}'>{dataset.url}</a>" if dataset else "")
        self.open_button.setEnabled(dataset is not None and self._opening is None and self._listing is None)

    # ----------------------------------------------------------------- opening
    def open(self):
        dataset = self.current()
        if dataset is None or self._opening is not None:
            return
        self.open_button.setEnabled(False)
        self.info.setText(f"Opening {dataset.name} ...")
        self._opening = create_worker(self._opener, dataset.url, _connect={
            "returned": lambda result: self._opened(dataset, result),
            "errored": lambda error: self._open_failed(dataset, error),
            "finished": self._open_finished})

    def _opened(self, dataset, result):
        from zarrsmith.utils.display_window import widen_contrast_ranges

        from ._explorer_widget import add_image_layers

        image, limits = result
        layers = list(add_image_layers(self.viewer, image, dataset.name, limits))
        widen_contrast_ranges(layers)  # the slider over the whole dtype range, from the stored window
        if layers:
            self.viewer.reset_view()
        self.info.setText(f"{dataset.name}: {describe(image)}")
        show_info(f"Opened {dataset.name} from {dataset.url}")

    def _open_failed(self, dataset, error):
        traceback.print_exception(error)
        message = (f"Could not open {dataset.name}: check the internet connection. Nothing was added to the "
                   f"viewer.\n({type(error).__name__}: {error})")
        self.info.setText(message)
        show_warning(message)

    def _open_finished(self):
        self._opening = None
        self.open_button.setEnabled(self.current() is not None and self._listing is None)


def public_data_widget():
    """The Public Datasets dock. It exposes ``dock.panel`` (:class:`PublicDataPanel`)."""
    panel = PublicDataPanel(current_viewer())
    dock = compose_dock(panel)
    dock.panel = panel
    return dock
