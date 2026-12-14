"""Label images kept both ways: in their own store named after the image (``<image>_<suffix>.ome.zarr``,
as ZarrSmith pipelines write them) and inside the image (``<image>/labels/<name>``). ``zarrsmith plate``
and the Plate View find both."""
from __future__ import annotations

import logging
import os
import shutil
import time

import numpy as np
import pytest
import zarr

pytest.importorskip("tifffile")  # zarrsmith[readers], for the Opera fixture

from zarrsmith.cli import zarrsmith as cli
from zarrsmith.utils import hcs, screen as sc

from .test_hcs_plate import _fuse_fields, _level0, small_regions  # noqa: F401 (fixture)
from .test_ngff_validation import _MODELS, _ngff_attrs, assert_valid_ome_zarr
from .test_remote_stores import _listing, served  # noqa: F401 (fixture)


def _threshold(image, out):
    cli.main(["threshold", "-i", str(image), "-z", str(out)])
    return out


@pytest.fixture
def results(tmp_path):
    """Fused fields, with label stores: A1_field0 has labels and mask, B1_field0 has labels; and a
    label store named after no field."""
    out = _fuse_fields(tmp_path)
    for stem, suffix in (("expt_A1_field0", "labels"), ("expt_A1_field0", "mask"), ("expt_B1_field0", "labels")):
        _threshold(out / f"{stem}.ome.zarr", out / f"{stem}_{suffix}.ome.zarr")
    shutil.copytree(out / "expt_B1_field0_labels.ome.zarr", out / "unrelated_labels.ome.zarr")
    return out


def test_label_stores_go_with_their_field(results, caplog):
    with caplog.at_level(logging.WARNING, logger="zarrsmith.utils.hcs"):
        images, labels = hcs.collect_stores([results])
    assert sorted(p.name for p in images) == ["expt_A1_field0.ome.zarr", "expt_A1_field1.ome.zarr",
                                              "expt_B1_field0.ome.zarr"]
    a1 = labels[results / "expt_A1_field0.ome.zarr"]
    assert {k: v.name for k, v in a1.items()} == {"labels": "expt_A1_field0_labels.ome.zarr",
                                                  "mask": "expt_A1_field0_mask.ome.zarr"}
    assert labels[results / "expt_A1_field1.ome.zarr"] == {}
    assert "unrelated_labels.ome.zarr match no image" in caplog.text


def test_a_field_given_alone_brings_its_label_stores(results):
    images, labels = hcs.collect_stores([results / "expt_B1_field0.ome.zarr"])
    assert images == [results / "expt_B1_field0.ome.zarr"]
    assert list(labels[images[0]]) == ["labels"]


def test_separate_label_plates(results):
    written = hcs.arrange_fields([results], results.parent / "expt.ome.zarr")
    assert [p.name for p in written] == ["expt.ome.zarr", "expt_labels.ome.zarr", "expt_mask.ome.zarr"]
    labels_plate, mask_plate = written[1], written[2]
    plate = _ngff_attrs(zarr.open_group(str(labels_plate), mode="r"))["plate"]
    assert [w["path"] for w in plate["wells"]] == ["A/01", "B/01"]
    assert [i["path"] for i in _ngff_attrs(zarr.open_group(str(labels_plate / "A" / "01"), mode="r"))["well"]
            ["images"]] == ["0"]  # A1_field1 has no labels
    assert [w["path"] for w in _ngff_attrs(zarr.open_group(str(mask_plate), mode="r"))["plate"]["wells"]] == ["A/01"]
    assert np.array_equal(_level0(labels_plate / "B" / "01" / "0"), _level0(results / "expt_B1_field0_labels.ome.zarr"))
    assert (results / "expt_B1_field0_labels.ome.zarr").exists()  # copied, not moved
    assert not (written[0] / "A" / "01" / "0" / "labels").exists()  # the image plate holds no labels
    _MODELS["0.5"].HCS.from_zarr(zarr.open_group(str(labels_plate), mode="r"))
    assert len(assert_valid_ome_zarr(labels_plate, "0.5")) == 2


def test_separate_label_wells(results):
    written = hcs.arrange_fields([results], results.parent / "wells", "well")
    assert sorted(p.name for p in written) == ["expt_A01.ome.zarr", "expt_A01_labels.ome.zarr", "expt_A01_mask.ome.zarr",
                                               "expt_B01.ome.zarr", "expt_B01_labels.ome.zarr"]


def test_nested_labels(results):
    [plate] = hcs.arrange_fields([results], results.parent / "expt.ome.zarr", labels="nested")
    field = zarr.open_group(str(plate / "A" / "01" / "0"), mode="r")
    assert hcs.nested_label_names(field) == ["labels", "mask"]
    label_attrs = _ngff_attrs(field["labels"]["mask"])
    assert label_attrs["image-label"]["source"] == {"image": "../../"}
    assert np.array_equal(np.asarray(field["labels"]["labels"]["0"][:]),
                          _level0(results / "expt_A1_field0_labels.ome.zarr"))
    checked = assert_valid_ome_zarr(plate, "0.5")
    assert "/A/01/0/labels/mask" in checked and "/B/01/0/labels/labels" in checked


def test_nested_labels_keep_their_metadata_order(results, monkeypatch):
    """The order of labels/ in the metadata, whatever order the filesystem lists the groups in."""
    from zarrsmith.utils import remote

    [plate] = hcs.arrange_fields([results], results.parent / "expt.ome.zarr", labels="nested")
    field = zarr.open_group(str(plate / "A" / "01" / "0"), mode="r")
    listed = remote.group_names
    monkeypatch.setattr(remote, "group_names", lambda group: list(reversed(sorted(listed(group)))))
    assert hcs.nested_label_names(field) == ["labels", "mask"]


def test_nested_name_clash_refused(results, tmp_path):
    [plate] = hcs.arrange_fields([results], tmp_path / "first.ome.zarr", labels="nested")
    # a field that already holds labels named "labels", next to a label store with that suffix
    shutil.copytree(plate / "A" / "01" / "0", tmp_path / "again" / "expt_A1_field0.ome.zarr")
    shutil.copytree(results / "expt_A1_field0_labels.ome.zarr", tmp_path / "again" / "expt_A1_field0_labels.ome.zarr")
    with pytest.raises(ValueError, match="already holds labels named labels"):
        hcs.arrange_fields([tmp_path / "again"], tmp_path / "second.ome.zarr", labels="nested")


@pytest.mark.parametrize("arrange", [None, "plate-separate", "plate-nested", "well-separate"])
def test_screen_finds_labels_in_every_layout(results, arrange):
    if arrange is None:
        where = results
    else:
        layout, mode = arrange.split("-")
        out = results.parent / ("expt.ome.zarr" if layout == "plate" else "wells")
        written = hcs.arrange_fields([results], out, layout, labels=mode)
        where = written[0] if layout == "plate" else out
    s = sc.open_screen(where)
    assert [f.name for f in s.fields] == ["A1/0", "A1/1", "B1/0"]
    assert [sorted(f.labels) for f in s.fields] == [["labels", "mask"], [], ["labels"]]


@pytest.mark.parametrize("arrange", [None, "plate-nested"])
def test_overview_shows_labels_of_every_field(results, arrange):
    where = results if arrange is None else hcs.arrange_fields(
        [results], results.parent / "expt.ome.zarr", labels="nested")[0]
    s = sc.open_screen(where)
    ov = sc.screen_overview(s, max_size=100_000)  # 1 overview pixel per field pixel
    assert ov.pixel == pytest.approx(min(s.fields[0].pixel))
    assert sorted(ov.labels) == ["labels", "mask"]
    assert ov.labels["labels"].shape == ov.data.shape[1:]
    ids = {}
    for f in s.fields:
        r, c = (sc._cell(v, o, ov.pixel) for v, o in zip(f.origin, ov.origin))
        h, w = (round(v / ov.pixel) for v in f.size)
        for name, path in f.labels.items():
            expected = sc.read_field_plane(sc.read_field(path, f.row, f.column, f.index), 0)[0] > 0
            shown = ov.labels[name][r:r + h, c:c + w]
            assert expected.any() and np.array_equal(shown > 0, expected[:h, :w])
            ids[(f.name, name)] = set(np.unique(shown[shown > 0]).tolist())
        if not f.labels:
            assert not ov.labels["labels"][r:r + h, c:c + w].any()
    assert not ids[("A1/0", "labels")] & ids[("B1/0", "labels")]  # each field's ids apart


def test_overview_keeps_labels_smaller_than_its_pixels(results):
    s = sc.open_screen(results)
    ov = sc.screen_overview(s, max_size=64)  # a whole field is smaller than one overview pixel
    assert sorted(ov.labels) == ["labels", "mask"]
    for f in s.fields:
        r, c = (sc._cell(v, o, ov.pixel) for v, o in zip(f.origin, ov.origin))
        assert bool(ov.labels["labels"][r, c]) == ("labels" in f.labels)  # each field's objects still show


def test_overview_without_labels(results):
    assert sc.screen_overview(sc.open_screen(results), max_size=64, labels=False).labels == {}


def test_remote_plate_finds_its_label_stores(results, served, request, caplog):
    folder, url = served
    hcs.arrange_fields([results], folder / "expt.ome.zarr")  # expt, expt_labels and expt_mask
    with caplog.at_level(logging.INFO, logger="zarrsmith.utils.screen"):
        s = sc.open_screen(f"{url}/expt.ome.zarr")
    assert [f.name for f in s.fields] == ["A1/0", "A1/1", "B1/0"]
    if not _listing(request):  # object storage over https: the folder cannot be listed
        assert all(not f.labels for f in s.fields)
        assert "Label stores next to" in caplog.text
        return
    assert [sorted(f.labels) for f in s.fields] == [["labels", "mask"], [], ["labels"]]  # A1/1 has none
    assert s.fields[0].labels["mask"] == f"{url}/expt_mask.ome.zarr/A/01/0"
    assert sorted(sc.screen_overview(s, max_size=100_000).labels) == ["labels", "mask"]  # fields not sub-pixel


@pytest.fixture(scope="module")
def app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("napari")
    from qtpy.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def test_plate_view_opens_labels(app, results):
    from napari.components import ViewerModel
    from napari.layers import Labels

    from zarrsmith.napari._plate_widget import PlatePanel

    viewer = ViewerModel()
    panel = PlatePanel(viewer)
    steps = []
    panel._progress.connect(lambda path, done, total, labels: steps.append((done, total, labels)))
    panel.show_plate(results)
    for _ in range(3000):
        if panel._loading is None:
            break
        app.processEvents()
        time.sleep(0.01)
    plate_labels = [layer for layer in viewer.layers if isinstance(layer, Labels)]
    assert [layer.name for layer in plate_labels] == [f"{panel.screen.name}: labels", f"{panel.screen.name}: mask"]
    assert tuple(plate_labels[0].scale) == pytest.approx((panel.overview.pixel,) * 2)
    assert "Labels: labels, mask." in panel.status.text()
    assert steps == [(0, 3, True), (1, 3, True), (2, 3, True), (3, 3, True)]  # every field, as it is read
    panel.open_well("A1")
    for _ in range(3000):
        if panel._opening is None:
            break
        app.processEvents()
        time.sleep(0.01)
    labels = {layer.name: layer for layer in viewer.layers if isinstance(layer, Labels)
              and layer not in plate_labels}
    assert sorted(labels) == ["A1/0: labels", "A1/0: mask"]
    image = next(layer for layer in viewer.layers if layer.name == "A1/0")
    assert tuple(labels["A1/0: labels"].translate[-2:]) == pytest.approx(tuple(image.translate[-2:]))
    assert "2 label image(s)" in panel.info.text()
