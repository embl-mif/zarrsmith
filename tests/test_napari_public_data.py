"""The MIF Public Datasets widget: listing the bucket, opening a dataset, and the warning when offline.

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


@pytest.fixture(scope="module")
def sample(tmp_path_factory):
    """A small two-channel OME-Zarr image with two levels."""
    data = np.arange(2 * 4 * 32 * 32, dtype=np.uint16).reshape(2, 4, 32, 32)
    md = {"axes": "czyx", "scales": [(2.0, 0.5, 0.5)], "units": ("micrometer",) * 3,
          "channel_names": ["DAPI", "GFP"], "channel_colors": ["0000FF", "00FF00"], "data_type": "intensity"}
    image = mm.ArrayManager([da.from_array(data, chunks=(1, 4, 16, 16))], md)
    image.build_pyramid(num_levels=2, downscale_factor=(1, 2, 2))
    path = tmp_path_factory.mktemp("public") / "sample.ome.zarr"
    image.to_zarr(str(path), progress=False)
    return path


def _reader(path, calls=None):
    """Reads ``path`` whatever the address asked (no network); records the addresses in ``calls``."""
    def read(url):
        if calls is not None:
            calls.append(url)
        return pw.read_dataset(str(path))
    return read


def _rows(panel):
    """The metadata panel as {label: text}."""
    from qtpy.QtWidgets import QFormLayout

    form, rows = panel.metadata_form, {}
    for i in range(form.rowCount()):
        label = form.itemAt(i, QFormLayout.LabelRole)
        field = form.itemAt(i, QFormLayout.FieldRole) or form.itemAt(i, QFormLayout.SpanningRole)
        key = label.widget().text().rstrip(":") if label else ""
        rows[key] = field.widget().text()
    return rows


def test_dataset_summary(sample):
    rows = dict(pw.dataset_summary(pw.read_dataset(str(sample))))
    assert "DAPI" in rows["Channels"] and "color:#0000FF" in rows["Channels"]
    assert rows["Size"] == "4 × 32 × 32 px (zyx)"
    assert rows["Voxel"] == "2 × 0.5 × 0.5 µm"
    assert rows["Extent"] == "8 × 16 × 16 µm"
    assert rows["Levels"] == "2: 4 × 32 × 32 to 4 × 16 × 16"
    assert rows["Data"].startswith("uint16, 16.4 kB")
    assert rows["Format"].startswith("OME-Zarr 0.")


def test_credits_summary():
    credits = {
        "lab": {"name": "Sharpe Lab", "institute": "EMBL Barcelona", "head": "James Sharpe"},
        "project": {"people": [
            {"name": "Ada <Lovelace>", "orcid": "https://orcid.org/0000-0002-1825-0097", "role": "Investigation"},
            {"name": "Bob"}, "Carol", {"role": "no name"}, 42]},
        "acquisition": {"acquired_by": {"name": "Dan", "orcid": "javascript:alert(1)"}},
    }
    rows = dict(pw.credits_summary(credits))
    assert rows["Lab"] == "Sharpe Lab, EMBL Barcelona (head: James Sharpe)"
    assert rows["People"] == ("<a href='https://orcid.org/0000-0002-1825-0097'>Ada &lt;Lovelace&gt;</a> "
                              "(Investigation), Bob, Carol")
    assert rows["Acquired by"] == "Dan"  # not a link: the ORCID is not one
    assert pw.credits_summary(None) == [] and pw.credits_summary({"lab": 3}) == []
    assert pw.credits_summary({"lab": "Lab X"}) == [("Lab", "Lab X")]


def test_credits_microscope_and_objective():
    rows = dict(pw.credits_summary({"acquisition": {
        "microscope": {"name": "mesoSPIM", "type": "Light-sheet", "manufacturer": "<Lab-built>"},
        "objective": {"magnification": 4, "numerical_aperture": 0.28, "immersion": "air"}}}))
    assert rows["Microscope"] == "mesoSPIM (Light-sheet, &lt;Lab-built&gt;)"
    assert rows["Objective"] == "4x, NA 0.28, air"
    # plain values, at the top of the credits too
    rows = dict(pw.credits_summary({"microscope": "OPT scanner", "objective": 1.5}))
    assert rows == {"Microscope": "OPT scanner", "Objective": "1.5x"}
    assert pw.credits_summary({"acquisition": {"microscope": {}, "objective": [4]}}) == []


def test_credits_sample_and_preparation():
    rows = pw.credits_summary({"sample": {"organism": "Mus musculus", "preparation": "BABB clearing"},
                               "license": "CC-BY-4.0"})
    assert rows == [("Sample", "Mus musculus"), ("Preparation", "BABB clearing")]
    assert pw.credits_summary({"sample": "Zebrafish <larva>"}) == [("Sample", "Zebrafish &lt;larva&gt;")]
    assert pw.credits_summary({"sample": {"preparation": "CUBIC"}}) == [("Preparation", "CUBIC")]
    assert pw.credits_summary({"sample": ["Mus musculus"]}) == []


def test_the_credits_come_first_in_the_summary(sample, tmp_path):
    import shutil

    import zarr

    path = tmp_path / "credited.ome.zarr"
    shutil.copytree(sample, path)
    zarr.open_group(str(path), mode="r+").attrs["credits"] = {
        "lab": "Lab X", "acquisition": {"acquired_by": [{"name": "Eve", "role": "MIF"}]}}
    rows = pw.dataset_summary(pw.read_dataset(str(path)))
    assert rows[:2] == [("Lab", "Lab X"), ("Acquired by", "Eve (MIF)")]
    assert rows[2][0] == "Channels"


def test_offline_the_widget_warns_and_reads_nothing(app, monkeypatch):
    warnings, read, asked = [], [], []
    monkeypatch.setattr(pw, "show_warning", warnings.append)

    def lister(url):
        asked.append(url)
        raise pw.PublicDataUnavailable(f"Cannot reach {url}")

    panel = pw.PublicDataPanel(ViewerModel(), url=BASE, lister=lister, reader=read.append)
    _wait(app, lambda: panel._listing is None)
    assert len(warnings) == 1 and "internet" in warnings[0] and "nothing was downloaded" in warnings[0]
    assert panel.menu.count() == 0 and "try again" in panel.menu.placeholderText()
    assert not panel.open_button.isEnabled() and panel.address.text() == ""
    panel.open()
    # clicking the dropdown tries again
    panel.menu.showPopup()
    _wait(app, lambda: panel._listing is None)
    panel.menu.hidePopup()
    assert len(asked) == 2 and len(warnings) == 2 and read == []


def test_choosing_shows_the_address_and_metadata_and_open_adds_it(app, sample, monkeypatch):
    monkeypatch.setattr(pw, "show_info", lambda *_: None)
    calls = []
    listed = [pw.PublicDataset("other", f"{BASE}/other.ome.zarr"), pw.PublicDataset("sample", f"{BASE}/s.ome.zarr")]
    viewer = ViewerModel()
    panel = pw.PublicDataPanel(viewer, url=BASE, lister=lambda url: list(listed), reader=_reader(sample, calls))
    _wait(app, lambda: panel._listing is None)
    assert [panel.menu.itemText(i) for i in range(panel.menu.count())] == ["other", "sample"]
    assert panel.menu.currentIndex() == -1 and not panel.open_button.isEnabled()
    assert "2 datasets" in panel.status.text()

    panel.menu.setCurrentIndex(1)  # choosing shows the dataset, without opening it
    assert panel.address.text() == f"{BASE}/s.ome.zarr" and panel.open_button.isEnabled()
    _wait(app, lambda: panel._reading is None)
    rows = _rows(panel)
    assert "DAPI" in rows["Channels"] and rows["Size"].endswith("px (zyx)")
    assert len(viewer.layers) == 0

    panel.open_button.click()
    _wait(app, lambda: panel._opening is None)
    assert [layer.name for layer in viewer.layers] == ["sample: DAPI", "sample: GFP"]
    assert all(layer.multiscale and len(layer.data) == 2 for layer in viewer.layers)
    assert calls == [f"{BASE}/s.ome.zarr"]  # the metadata read for the panel is reused to open it
    assert "Opened sample" in panel.info.text()


def test_opening_the_dropdown_reads_the_list_again(app, sample):
    listed = [pw.PublicDataset("a", f"{BASE}/a.ome.zarr")]
    panel = pw.PublicDataPanel(ViewerModel(), url=BASE, lister=lambda url: list(listed), reader=_reader(sample))
    _wait(app, lambda: panel._listing is None)
    panel.menu.setCurrentIndex(0)
    listed.append(pw.PublicDataset("b", f"{BASE}/b.ome.zarr"))  # added to the bucket meanwhile
    panel.menu.showPopup()
    _wait(app, lambda: panel._listing is None)
    panel.menu.hidePopup()
    assert [panel.menu.itemText(i) for i in range(panel.menu.count())] == ["a", "b"]
    assert panel.current().name == "a"  # the dataset shown stays
    # it leaves the bucket: nothing is shown any more
    listed.pop(0)
    panel.refresh()
    _wait(app, lambda: panel._listing is None and panel._reading is None)
    assert panel.current() is None and panel.address.text() == "" and not panel.open_button.isEnabled()


def test_the_disclaimer_is_at_the_top(app):
    from qtpy.QtWidgets import QLabel

    panel = pw.PublicDataPanel(ViewerModel(), url=BASE, lister=lambda url: [], reader=lambda url: None)
    _wait(app, lambda: panel._listing is None)
    first = panel.layout().itemAt(0).widget()
    texts = [label.text() for label in first.findChildren(QLabel)]
    assert texts == [pw.DISCLAIMER] and "EMBL Barcelona Mesoscopic Imaging Facility (MIF)" in pw.DISCLAIMER


def test_the_dropdown_opens_by_itself_when_the_widget_opens(app):
    panel = pw.PublicDataPanel(ViewerModel(), url=BASE, lister=lambda url: [pw.PublicDataset("a", f"{BASE}/a")],
                               reader=lambda url: None)
    panel.show()
    _wait(app, lambda: panel._listing is None)
    _wait(app, lambda: panel.menu.view().isVisible())
    panel.menu.hidePopup()
    panel.close()


def test_failed_reads_warn(app, monkeypatch):
    warnings = []
    monkeypatch.setattr(pw, "show_warning", warnings.append)
    monkeypatch.setattr(pw.traceback, "print_exception", lambda *_: None)

    def reader(url):
        raise OSError("network is unreachable")

    viewer = ViewerModel()
    panel = pw.PublicDataPanel(viewer, url=BASE, lister=lambda url: [pw.PublicDataset("x", f"{url}/x.ome.zarr")],
                               reader=reader)
    _wait(app, lambda: panel._listing is None)
    panel.menu.setCurrentIndex(0)
    _wait(app, lambda: panel._reading is None)
    assert len(warnings) == 1 and "metadata" in warnings[0] and "internet" in warnings[0]
    assert "Could not read" in next(iter(_rows(panel).values()))
    panel.open_button.click()
    _wait(app, lambda: panel._opening is None)
    assert len(warnings) == 2 and "internet" in warnings[1]
    assert len(viewer.layers) == 0
