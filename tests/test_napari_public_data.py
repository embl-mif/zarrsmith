"""The Public Datasets widget: listing the bucket, opening a dataset, and the warning when offline.

No test reaches the internet: the bucket listing is served by fakes.
"""
from __future__ import annotations

import os
import socket
import time
import urllib.error

import dask.array as da
import numpy as np
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("qtpy")
pytest.importorskip("napari")

from napari.components import ViewerModel
from qtpy.QtWidgets import QApplication

import zarrsmith.microscope_manager as mm
from zarrsmith.napari import _public_data_widget as pw

BASE = "https://example.org/bucket"


def _listing(prefixes, keys=(), truncated=False, next_marker=None):
    """An S3 ListObjects answer (delimiter=/), as the bucket serves it."""
    contents = "".join(f"<Contents><Key>{k}</Key><Size>1</Size></Contents>" for k in keys)
    common = "".join(f"<CommonPrefixes><Prefix>{p}</Prefix></CommonPrefixes>" for p in prefixes)
    marker = f"<NextMarker>{next_marker}</NextMarker>" if next_marker else ""
    return (f'<?xml version="1.0" encoding="UTF-8"?><ListBucketResult xmlns="http://s3.amazonaws.com/doc/'
            f'2006-03-01/"><Name>bucket</Name><Prefix></Prefix><Delimiter>/</Delimiter>{marker}'
            f"<IsTruncated>{'true' if truncated else 'false'}</IsTruncated>{contents}{common}"
            "</ListBucketResult>").encode()


@pytest.fixture(scope="module")
def app():
    return QApplication.instance() or QApplication([])


def _wait(app, done, seconds=20):
    for _ in range(int(seconds / 0.01)):
        if done():
            return
        app.processEvents()
        time.sleep(0.01)
    raise AssertionError("timed out")


def test_list_public_datasets_keeps_the_zarr_folders_by_name():
    page = _listing(["b_second.ome.zarr/", "A_first.ome.zarr/", "notes/", "plain.zarr/"], keys=["urls.txt"])
    datasets = pw.list_public_datasets(BASE + "/", _get=lambda url, timeout: page)
    assert [(d.name, d.url) for d in datasets] == [
        ("A_first", f"{BASE}/A_first.ome.zarr"),
        ("b_second", f"{BASE}/b_second.ome.zarr"),
        ("plain", f"{BASE}/plain.zarr"),
    ]


def test_list_public_datasets_follows_the_pages():
    pages = {None: _listing(["a.ome.zarr/"], truncated=True, next_marker="a.ome.zarr/"),
             "a.ome.zarr/": _listing(["b.ome.zarr/"])}
    asked = []

    def get(url, timeout):
        asked.append(url)
        return pages["a.ome.zarr/" if "marker=" in url else None]

    assert [d.name for d in pw.list_public_datasets(BASE, _get=get)] == ["a", "b"]
    assert asked == [f"{BASE}?delimiter=%2F", f"{BASE}?delimiter=%2F&marker=a.ome.zarr%2F"]


@pytest.mark.parametrize("error", [
    urllib.error.URLError(socket.gaierror(11001, "getaddrinfo failed")),
    socket.timeout("timed out"),
    ConnectionResetError("reset"),
    urllib.error.HTTPError(BASE, 503, "Service Unavailable", {}, None),
])
def test_an_unreachable_bucket_raises(error):
    def get(url, timeout):
        raise error

    with pytest.raises(pw.PublicDataUnavailable):
        pw.list_public_datasets(BASE, _get=get)


def test_an_answer_that_is_not_a_listing_raises():
    with pytest.raises(pw.PublicDataUnavailable):
        pw.list_public_datasets(BASE, _get=lambda url, timeout: b"<html>captive portal</html>")
    with pytest.raises(pw.PublicDataUnavailable):
        pw.list_public_datasets(BASE, _get=lambda url, timeout: b"not xml")


def test_offline_the_widget_warns_and_opens_nothing(app, monkeypatch):
    warnings, opened = [], []
    monkeypatch.setattr(pw, "show_warning", warnings.append)

    def lister(url):
        raise pw.PublicDataUnavailable(f"Cannot reach {url}")

    panel = pw.PublicDataPanel(ViewerModel(), url=BASE, lister=lister, opener=opened.append)
    _wait(app, lambda: panel._listing is None)
    assert len(warnings) == 1 and "internet" in warnings[0] and "nothing was downloaded" in warnings[0]
    assert panel.menu.count() == 0 and not panel.open_button.isEnabled()
    assert panel.refresh_button.isEnabled()
    panel.open()
    assert opened == []


def test_the_widget_lists_and_opens_a_dataset(app, tmp_path, monkeypatch):
    monkeypatch.setattr(pw, "show_info", lambda *_: None)
    data = np.arange(2 * 4 * 32 * 32, dtype=np.uint16).reshape(2, 4, 32, 32)
    md = {"axes": "czyx", "scales": [(2.0, 0.5, 0.5)], "units": ("micrometer",) * 3,
          "channel_names": ["DAPI", "GFP"], "channel_colors": ["0000FF", "00FF00"], "data_type": "intensity"}
    image = mm.ArrayManager([da.from_array(data, chunks=(1, 4, 16, 16))], md)
    image.build_pyramid(num_levels=2, downscale_factor=(1, 2, 2))
    path = tmp_path / "sample.ome.zarr"
    image.to_zarr(str(path), progress=False)

    listed = [pw.PublicDataset("other", str(tmp_path / "missing.ome.zarr")), pw.PublicDataset("sample", str(path))]
    viewer = ViewerModel()
    panel = pw.PublicDataPanel(viewer, url=BASE, lister=lambda url: listed)
    _wait(app, lambda: panel._listing is None)
    assert [panel.menu.itemText(i) for i in range(panel.menu.count())] == ["other", "sample"]
    assert "2 datasets" in panel.status.text()

    panel.menu.setCurrentIndex(1)
    assert panel.open_button.isEnabled()
    panel.open()
    _wait(app, lambda: panel._opening is None)
    assert [layer.name for layer in viewer.layers] == ["sample: DAPI", "sample: GFP"]
    assert all(layer.multiscale and len(layer.data) == 2 for layer in viewer.layers)
    assert "2 ch (DAPI, GFP)" in panel.info.text() and "2 levels" in panel.info.text()

    # a refresh keeps the chosen dataset
    panel.refresh()
    _wait(app, lambda: panel._listing is None)
    assert panel.current().name == "sample"


def test_a_failed_open_warns(app, monkeypatch):
    warnings = []
    monkeypatch.setattr(pw, "show_warning", warnings.append)
    monkeypatch.setattr(pw.traceback, "print_exception", lambda *_: None)

    def opener(url):
        raise OSError("network is unreachable")

    viewer = ViewerModel()
    panel = pw.PublicDataPanel(viewer, url=BASE, lister=lambda url: [pw.PublicDataset("x", f"{url}/x.ome.zarr")],
                               opener=opener)
    _wait(app, lambda: panel._listing is None)
    panel.open()
    _wait(app, lambda: panel._opening is None)
    assert len(warnings) == 1 and "internet" in warnings[0]
    assert len(viewer.layers) == 0 and panel.open_button.isEnabled()
