"""Fused Opera fields know their plate position, and ``zarrsmith plate`` arranges them into an
OME-Zarr plate or one OME-Zarr well per store that validates and that readers open."""
from __future__ import annotations

import numpy as np
import pytest
import zarr

pytest.importorskip("tifffile")  # zarrsmith[readers]

from zarrsmith.cli import zarrsmith as cli
from zarrsmith.mosaic_manager import MicroReaderMosaicManager, fusion
from zarrsmith.utils import hcs

from .test_ngff_validation import _MODELS, _ngff_attrs, assert_valid_ome_zarr
from .test_opera_mosaic import write_export

FIELDS = ("A1_field0", "A1_field1", "B1_field0")
FORMATS = [("0.4", 2), ("0.5", 3)]


@pytest.fixture(autouse=True)
def small_regions(monkeypatch):
    monkeypatch.setattr(fusion, "_REGION_3D", (4, 4))
    monkeypatch.setattr(fusion, "_REGION_2D", (4, 4))


def _fuse_fields(tmp_path, zarr_format=3):
    """The three fields of the test plate, fused as ``results/expt_<field>.ome.zarr``."""
    export = write_export(tmp_path / "plate-Measurement 1")
    m = MicroReaderMosaicManager(export, layout="opera", progress=False)
    out = tmp_path / "results"
    out.mkdir()
    for f in FIELDS:
        m.fuse(out / f"expt_{f}.ome.zarr", field=f, channels=["EGFP"], projection="max", blend="max",
               progress=False, zarr_format=zarr_format)
    return out


def _level0(path):
    return np.asarray(zarr.open_group(str(path), mode="r")["0"][:])


def test_names():
    assert [hcs.row_name(r) for r in (1, 8, 26, 27, 32)] == ["A", "H", "Z", "AA", "AF"]
    assert [hcs.row_number(n) for n in ("A", "h", "AA")] == [1, 8, 27]
    assert hcs.column_name(1, 12) == "01" and hcs.column_name(12, 12) == "12"
    assert hcs.column_name(3, 4) == "03" and hcs.column_name(7, 100) == "007"
    assert hcs.well_name(2, 1) == "B1"
    assert hcs.parse_well("C9") == (3, 9) and hcs.parse_well("AA01") == (27, 1)
    assert hcs.parse_well("expt_A01") is None and hcs.parse_well("expt_A01", at_end=True) == (1, 1)
    assert hcs.parse_well("A1_field0") is None


def test_store_stem():
    from zarrsmith.utils.output_path import store_stem

    assert store_stem("a/expt_A1_field0.ome.zarr") == "expt_A1_field0"
    assert store_stem("x/b.ZARR/") == "b" and store_stem("plain") == "plain"
    with pytest.raises(ValueError):
        hcs.row_name(0)


def test_fused_fields_record_their_well(tmp_path):
    out = _fuse_fields(tmp_path)
    attrs = zarr.open_group(str(out / "expt_A1_field1.ome.zarr"), mode="r").attrs[hcs.HCS_KEY]
    assert attrs == {"plate": "plate-Measurement 1", "plate_format": [8, 12], "well": "A1", "row": 1,
                     "column": 1, "field": "A1_field1", "field_index": 1}
    assert zarr.open_group(str(out / "expt_B1_field0.ome.zarr"), mode="r").attrs[hcs.HCS_KEY]["row"] == 2


@pytest.mark.parametrize("ngff_version,zarr_format", FORMATS)
def test_plate(tmp_path, ngff_version, zarr_format):
    results = _fuse_fields(tmp_path, zarr_format)
    before = {p.name: _level0(p) for p in results.iterdir() if p.name.endswith(".zarr")}
    [plate] = hcs.arrange_fields([results], tmp_path / "expt.ome.zarr")

    attrs = _ngff_attrs(zarr.open_group(str(plate), mode="r"))["plate"]
    assert [r["name"] for r in attrs["rows"]] == list("ABCDEFGH")
    assert [c["name"] for c in attrs["columns"]] == [f"{c:02d}" for c in range(1, 13)]
    assert attrs["wells"] == [{"path": "A/01", "rowIndex": 0, "columnIndex": 0},
                              {"path": "B/01", "rowIndex": 1, "columnIndex": 0}]
    assert attrs["field_count"] == 2 and attrs["name"] == "plate-Measurement 1"
    well = _ngff_attrs(zarr.open_group(str(plate / "A" / "01"), mode="r"))["well"]
    assert [i["path"] for i in well["images"]] == ["0", "1"]

    # the fields are unchanged, and still there (copied)
    for f, where in zip(FIELDS, ("A/01/0", "A/01/1", "B/01/0")):
        assert np.array_equal(_level0(plate / where), before[f"expt_{f}.ome.zarr"])
        assert (results / f"expt_{f}.ome.zarr").exists()

    models = _MODELS[ngff_version]
    models.HCS.from_zarr(zarr.open_group(str(plate), mode="r"))
    models.Well.from_zarr(zarr.open_group(str(plate / "B" / "01"), mode="r"))
    assert len(assert_valid_ome_zarr(plate, ngff_version)) == 3  # the three field images


def test_plate_readers(tmp_path):
    """Readers that tile fields side by side open a plate whose fields have one shape."""
    from ome_zarr.io import parse_url
    from ome_zarr.reader import Reader

    results = _fuse_fields(tmp_path)
    same_size = [results / "expt_A1_field1.ome.zarr", results / "expt_B1_field0.ome.zarr"]  # one tile each
    [plate] = hcs.arrange_fields(same_size, tmp_path / "expt.ome.zarr")
    nodes = list(Reader(parse_url(str(plate)))())
    assert "Plate" in [type(s).__name__ for s in nodes[0].specs]
    napari_ome_zarr = pytest.importorskip("napari_ome_zarr")
    layers = napari_ome_zarr.napari_get_reader(str(plate))(str(plate))
    assert np.asarray(layers[0][0][-1]).size  # the plate image, computed


def test_uneven_fields_warn(tmp_path, caplog):
    """A1_field0 (3 tiles) is larger than A1_field1 and B1_field0 (1 tile each)."""
    with caplog.at_level("WARNING", logger="zarrsmith.utils.hcs"):
        hcs.arrange_fields([_fuse_fields(tmp_path)], tmp_path / "expt.ome.zarr")
    text = caplog.text
    assert "well(s) A1 differ in size" in text
    assert "napari-ome-zarr cannot show this plate" in text


def test_well_stores(tmp_path):
    results = _fuse_fields(tmp_path)
    written = hcs.arrange_fields([results], tmp_path / "wells", "well")
    assert [p.name for p in written] == ["expt_A01.ome.zarr", "expt_B01.ome.zarr"]
    a1 = zarr.open_group(str(written[0]), mode="r")
    assert [i["path"] for i in _ngff_attrs(a1)["well"]["images"]] == ["0", "1"]
    assert a1.attrs[hcs.HCS_KEY]["well"] == "A1"
    assert np.array_equal(_level0(written[0] / "1"), _level0(results / "expt_A1_field1.ome.zarr"))
    _MODELS["0.5"].Well.from_zarr(a1)


def test_move(tmp_path):
    results = _fuse_fields(tmp_path)
    expected = _level0(results / "expt_B1_field0.ome.zarr")
    [plate] = hcs.arrange_fields([results], tmp_path / "expt.ome.zarr", move=True)
    assert not any(p.name.endswith(".ome.zarr") for p in results.iterdir())
    assert any(p.name.endswith(".transforms.json") for p in results.iterdir())  # left where they were
    assert np.array_equal(_level0(plate / "B" / "01" / "0"), expected)


def test_fields_placed_from_their_names(tmp_path):
    """Fields fused before zarrsmith_hcs existed: the well and field come from the store name."""
    results = _fuse_fields(tmp_path)
    for p in results.glob("*.ome.zarr"):
        del zarr.open_group(str(p), mode="r+").attrs[hcs.HCS_KEY]
    [plate] = hcs.arrange_fields([results], tmp_path / "expt.ome.zarr")
    attrs = _ngff_attrs(zarr.open_group(str(plate), mode="r"))["plate"]
    assert attrs["name"] == "expt"
    assert [c["name"] for c in attrs["columns"]] == ["01"]  # no plate format recorded: just the wells used
    assert [r["name"] for r in attrs["rows"]] == ["A", "B"]
    assert (plate / "A" / "01" / "1").is_dir()


def test_refusals(tmp_path):
    results = _fuse_fields(tmp_path)
    # the same field twice
    zarr.open_group(str(results / "expt_A1_field1.ome.zarr"), mode="r+").attrs[hcs.HCS_KEY] = {
        **zarr.open_group(str(results / "expt_A1_field0.ome.zarr"), mode="r").attrs[hcs.HCS_KEY]}
    with pytest.raises(ValueError, match="both field 0 of well A1"):
        hcs.arrange_fields([results], tmp_path / "expt.ome.zarr")
    assert not (tmp_path / "expt.ome.zarr").exists()

    good = [results / "expt_A1_field0.ome.zarr", results / "expt_B1_field0.ome.zarr"]
    hcs.arrange_fields(good, tmp_path / "expt.ome.zarr")
    with pytest.raises(FileExistsError):
        hcs.arrange_fields(good, tmp_path / "expt.ome.zarr")
    hcs.arrange_fields(good, tmp_path / "expt.ome.zarr", overwrite=True)

    # a plate is not a field
    with pytest.raises(ValueError, match="already an OME-Zarr plate"):
        hcs.arrange_fields([tmp_path / "expt.ome.zarr"], tmp_path / "again.ome.zarr")


def test_mixed_versions_refused(tmp_path):
    v3 = _fuse_fields(tmp_path / "v3", 3)
    v2 = _fuse_fields(tmp_path / "v2", 2)
    with pytest.raises(ValueError, match="mix OME-Zarr versions"):
        hcs.arrange_fields([v3 / "expt_A1_field0.ome.zarr", v2 / "expt_B1_field0.ome.zarr"],
                           tmp_path / "expt.ome.zarr")


def test_cli_plate(tmp_path, capsys):
    results = _fuse_fields(tmp_path)
    cli.main(["plate", "-i", str(results), "-z", str(tmp_path / "wells"), "--layout", "well", "--name", "screen1"])
    assert sorted(p.name for p in (tmp_path / "wells").iterdir()) == ["screen1_A01.ome.zarr", "screen1_B01.ome.zarr"]
    assert "Wrote 2 store(s)" in capsys.readouterr().out
