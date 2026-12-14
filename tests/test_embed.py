"""PCA + UMAP of features tables (zarrsmith.utils.embed, zarrsmith embed) and putting tables of one image
each together (zarrsmith.utils.feature_tables)."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from zarrsmith.cli import zarrsmith as cli
from zarrsmith.cli.__arguments import _parse_arguments
from zarrsmith.utils import embed as em
from zarrsmith.utils import feature_tables as ft


def _table(n=60, seed=0, label_start=1):
    """A 3D features table of ``n`` objects (one channel, with a background), a few to leave out."""
    rng = np.random.default_rng(seed)
    table = pd.DataFrame({
        "label": np.arange(label_start, label_start + n), "area": rng.lognormal(6, 0.4, n),
        "solidity": rng.uniform(0.7, 1, n), "extent": rng.uniform(0.3, 0.8, n),
        "centroid-0": rng.uniform(0, 9, n), "bbox-0": 0, "bbox-1": 0, "bbox-2": 0, "bbox-3": 8, "bbox-4": 9,
        "bbox-5": 9, "mean_intensity_ch0_A": rng.lognormal(5, 1, n), "bg_median_intensity_ch0_A": 50.0,
        "max_intensity_ch0_A": 1000.0, "kind": "x"})
    table.loc[0, "solidity"] = np.nan  # non-finite
    table.loc[1, "area"] = 10  # too small
    table.loc[2, "bbox-3"] = 1  # one z-slice
    return table


@pytest.fixture
def fake_umap(monkeypatch):
    """UMAP replaced by the first PCA scores (real UMAP: numba compiles for seconds)."""
    monkeypatch.setattr(em, "umap_coordinates", lambda array, settings: array[:, :settings.n_components] * 2)


def test_features_offered_chosen_and_taken_as_log():
    table = _table()
    assert em.candidate_features(table, {"label"}) == [
        "area", "solidity", "extent", "mean_intensity_ch0_A", "bgsub_mean_intensity_ch0_A",
        "bg_median_intensity_ch0_A", "max_intensity_ch0_A"]  # no ids, positions, text; bgsub after its mean
    features, log = em.choose_features(table)
    assert features == ["area", "solidity", "extent", "mean_intensity_ch0_A", "bgsub_mean_intensity_ch0_A"]
    assert log == ["area", "mean_intensity_ch0_A", "bgsub_mean_intensity_ch0_A"]
    features, log = em.choose_features(table, features=["*_ch0_*", "area"], exclude=["max_*"], log=["solidity"],
                                       no_log=["area"])
    assert features == ["area", "mean_intensity_ch0_A", "bgsub_mean_intensity_ch0_A", "bg_median_intensity_ch0_A"]
    assert log == ["mean_intensity_ch0_A", "bgsub_mean_intensity_ch0_A", "bg_median_intensity_ch0_A"]
    with pytest.raises(ValueError, match="no feature matches nope"):
        em.choose_features(table, features=["nope"])
    derived = em.feature_matrix(table, ["bgsub_mean_intensity_ch0_A"])
    assert derived.iloc[3, 0] == pytest.approx(table["mean_intensity_ch0_A"][3] - 50)
    # earlier outputs and the time are never features
    assert em.candidate_features(table.assign(PC1=1.0, UMAP2=1.0, umap_included=True, frame=0), {"label"})[-1] == \
        "max_intensity_ch0_A"


def test_options_of_the_command_say_what_differs_from_the_defaults():
    candidates = em.candidate_features(_table(), {"label"})
    features, log = em.choose_features(_table())
    assert em.feature_options(candidates, features, log) == []
    assert em.feature_options(candidates, ["area", "solidity"], ["solidity"]) == [
        "--features", "area", "solidity", "--log", "solidity", "--no_log", "area"]
    settings = em.EmbedSettings(pca_components=5, n_neighbors=30, random_state=0, low_memory=False)
    words = settings.command_options()
    assert words == ["--pca_components", "5", "--n_neighbors", "30", "--random_state", "0", "--no_low_memory"]
    assert em.EmbedSettings(pca=False, pca_variance=0.9).command_options() == ["--no_pca"]
    parsed = _parse_arguments(["embed", "-i", "t.csv", *words])  # the words give back the settings
    assert em.EmbedSettings.from_options(parsed) == settings


def test_embedding_leaves_objects_out_and_fills_their_rows_with_nan(fake_umap):
    table = _table()
    among = np.ones(len(table), bool)
    among[-5:] = False  # e.g. an image that is not ticked
    embedding = em.embed(table, *em.choose_features(table), em.EmbedSettings(n_neighbors=5), among)
    assert embedding.objects == 55 and embedding.left_out["non-finite feature"] == 1
    assert embedding.left_out["area < 100"] == 1 and embedding.left_out["z-slices < 3"] == 1
    included = embedding.columns[em.INCLUDED]
    assert included.dtype == bool and not included[[0, 1, 2]].any() and not included[-5:].any()
    assert included.sum() == embedding.embedded and 55 - 3 - 1 <= embedding.embedded <= 55 - 3  # 1: largest area
    assert 0.99 <= embedding.pca_variance <= 1 and embedding.pca_components >= 1
    for name in ("PC1", "UMAP1", "UMAP2"):
        assert np.isnan(embedding.columns[name][~included]).all()
        assert np.isfinite(embedding.columns[name][included]).all()
    assert "Embedded" in embedding.summary() and "PCA:" in embedding.summary()
    with pytest.raises(ValueError, match="more than n_neighbors"):
        em.embed(table, ["area"], settings=em.EmbedSettings(n_neighbors=100))
    with pytest.raises(ValueError, match="at least one feature"):
        em.embed(table, [])

    no_pca = em.embed(table, ["area", "solidity"], settings=em.EmbedSettings(pca=False, n_neighbors=5))
    assert no_pca.pca_components == 0 and "PC1" not in no_pca.columns
    two = em.embed(table, *em.choose_features(table), em.EmbedSettings(pca_components=2, n_neighbors=5))
    assert two.pca_components == 2

    # a second embedding replaces the columns of the first one, also those it does not make again
    first = em.with_columns(table.assign(PC9=1.0), embedding.columns)
    second = em.with_columns(first, two.columns)
    assert list(second.columns[len(table.columns):]) == [em.INCLUDED, "PC1", "PC2", "UMAP1", "UMAP2"]
    assert list(second.columns[:len(table.columns)]) == list(table.columns)


def _store(path, labels=False):
    """A minimal OME-Zarr image (or label image) group."""
    import zarr

    group = zarr.open_group(str(path), mode="w", zarr_format=3)
    group.attrs["ome"] = {"multiscales": [{}], **({"image-label": {}} if labels else {})}
    return path


def test_images_found_beside_the_tables(tmp_path):
    a = tmp_path / "plate"
    _store(a / "B3_F1.ome.zarr")
    _store(a / "B3_F10.ome.zarr")
    _store(a / "B3_F1_labels.ome.zarr", labels=True)
    _store(a / "B3_F10_nuclei.zarr", labels=True)  # labels by their metadata, not their name
    _store(a / "B3_F10_cells.zarr", labels=True)
    b = tmp_path / "single"
    _store(b / "cells.ome.zarr")
    _store(b / "seg_labels.ome.zarr", labels=True)
    matches = ft.match_images([a / "B3_F1_features.csv", a / "B3_F10_cells_features.csv",
                               a / "B3_F2_features.csv", b / "features.csv"])
    assert matches[a / "B3_F1_features.csv"] == (a / "B3_F1.ome.zarr", a / "B3_F1_labels.ome.zarr")
    assert matches[a / "B3_F10_cells_features.csv"] == (a / "B3_F10.ome.zarr", a / "B3_F10_cells.zarr")
    assert matches[a / "B3_F2_features.csv"] == (None, None)  # B3_F1 is not B3_F2's image
    # the only image beside the only table; labels not named after it: those inside the image
    assert matches[b / "features.csv"] == (b / "cells.ome.zarr", None)
    # two tables beside one image: not the image of both
    assert ft.match_images([b / "x.csv", b / "y.csv"])[b / "x.csv"] == (None, None)
    assert ft.match_images([tmp_path / "nowhere" / "t.csv"])[tmp_path / "nowhere" / "t.csv"] == (None, None)


def test_tables_assembled_with_their_images(tmp_path):
    _store(tmp_path / "a.ome.zarr")
    (tmp_path / "a.ome.zarr" / "labels").mkdir()
    (tmp_path / "other").mkdir()
    _table(5).to_csv(tmp_path / "a_features.csv", index=False)
    _table(4, 1).drop(columns=["extent"]).assign(image_path="../b.zarr", labels_path="b_labels.zarr").to_csv(
        tmp_path / "other" / "b.csv", index=False)
    notes = []
    table = ft.assemble_tables([tmp_path / "a_features.csv", tmp_path / "other" / "b.csv"], notes)
    assert len(table) == 9 and table["label"].tolist() == [1, 2, 3, 4, 5, 1, 2, 3, 4]
    assert table[ft.IMAGE_PATH].tolist() == [(tmp_path / "a.ome.zarr").as_posix()] * 5 + [
        (tmp_path / "other" / ".." / "b.zarr").as_posix()] * 4
    assert table[ft.LABELS_PATH].tolist()[4:6] == ["", (tmp_path / "other" / "b_labels.zarr").as_posix()]
    assert table[ft.SOURCE_TABLE].iloc[0] == (tmp_path / "a_features.csv").as_posix()
    assert np.isnan(table["extent"].iloc[-1])  # a column of one table only: empty for the others
    assert notes == ["a_features.csv: a.ome.zarr, the labels inside it"]
    assert [p.name for p in ft.expand_tables([str(tmp_path / "*.csv"), tmp_path / "a_features.csv"], "_umap")] == [
        "a_features.csv"]


def test_command_embeds_each_table_on_its_own(tmp_path, fake_umap, capsys):
    for name, seed in (("a", 0), ("b", 1)):
        _table(40, seed).to_csv(tmp_path / f"{name}_features.csv", index=False)
    (tmp_path / "b_features_umap.csv").write_text("label\n1\n")  # an earlier output: not an input, kept
    cli.main(["embed", "-i", str(tmp_path / "*_features*.csv"), "--n_neighbors", "5", "--exclude", "extent"])
    out = capsys.readouterr().out
    assert "[1/2]" in out and "skipped" in out and "exist" in out
    a = pd.read_csv(tmp_path / "a_features_umap.csv")
    assert list(a.columns[:15]) == list(_table().columns) and {"umap_included", "PC1", "UMAP2"} <= set(a.columns)
    assert pd.read_csv(tmp_path / "a_features.csv").shape == (40, 15)  # the input is unchanged
    record = json.loads((tmp_path / "a_features_umap.json").read_text())
    assert "extent" not in record["features"] and record["settings"]["n_neighbors"] == 5
    assert pd.read_csv(tmp_path / "b_features_umap.csv").shape == (1, 1)  # existing: not replaced

    cli.main(["embed", "-i", str(tmp_path / "b_features.csv"), "--n_neighbors", "5", "-ow"])
    assert len(pd.read_csv(tmp_path / "b_features_umap.csv")) == 40
    with pytest.raises(SystemExit, match="is for one table"):
        cli.main(["embed", "-i", str(tmp_path / "a_features.csv"), str(tmp_path / "b_features.csv"),
                  "-oc", str(tmp_path / "x.csv")])


def test_command_embeds_tables_together(tmp_path, fake_umap):
    _table(30, 0).to_csv(tmp_path / "a.csv", index=False)
    _table(30, 1).to_csv(tmp_path / "b.csv", index=False)
    with pytest.raises(SystemExit, match="is an input table"):
        cli.main(["embed", "-i", str(tmp_path / "a.csv"), str(tmp_path / "b.csv"), "--joint", "--suffix", "",
                  "-ow"])
    cli.main(["embed", "-i", str(tmp_path / "a.csv"), str(tmp_path / "b.csv"), "--joint", "--n_neighbors", "5",
              "--output_dir", str(tmp_path / "out")])
    a, b = pd.read_csv(tmp_path / "out" / "a_umap.csv"), pd.read_csv(tmp_path / "out" / "b_umap.csv")
    assert len(a) == len(b) == 30 and "image_path" not in a.columns  # each table as it was, plus the embedding
    record = json.loads((tmp_path / "out" / "a_umap.json").read_text())
    assert record["objects"] == 60 and len(record["tables"]) == 2  # one embedding of both
    cli.main(["embed", "-i", str(tmp_path / "a.csv"), str(tmp_path / "b.csv"), "--joint", "--n_neighbors", "5",
              "-oc", str(tmp_path / "all.csv")])
    combined = pd.read_csv(tmp_path / "all.csv")
    assert len(combined) == 60 and {"image_path", "labels_path", "source_table", "UMAP1"} <= set(combined.columns)
    with pytest.raises(SystemExit, match="give --overwrite"):
        cli.main(["embed", "-i", str(tmp_path / "a.csv"), str(tmp_path / "b.csv"), "--joint", "-oc",
                  str(tmp_path / "all.csv")])


@pytest.mark.slow
def test_command_with_umap(tmp_path):
    pytest.importorskip("umap")
    _table(80).to_csv(tmp_path / "t.csv", index=False)
    cli.main(["embed", "-i", str(tmp_path / "t.csv"), "--random_state", "0", "--n_epochs", "20",
              "--n_neighbors", "10"])
    out = pd.read_csv(tmp_path / "t_umap.csv")
    assert out["umap_included"].sum() > 70 and out.loc[out["umap_included"], "UMAP2"].notna().all()
