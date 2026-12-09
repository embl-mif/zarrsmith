"""zarrsmith zip: zipped OME-Zarr (.ozx) following RFC-9."""
from __future__ import annotations

import json
import struct
import sys
import warnings
import zipfile

import numpy as np
import pytest
import zarr

import zarrsmith.microscope_manager as mm
from zarrsmith.cli import zarrsmith as cli
from zarrsmith.utils.ozx import write_ozx


def _image(path, *, sharded=True, zarr_format=3):
    """A tiny 2-channel image with 2 levels and a label image (``labels/cells``)."""
    data = (np.arange(2 * 8 * 32 * 48) % 251).astype(np.uint16).reshape(2, 8, 32, 48)
    md = {"axes": "czyx", "scales": [(2.0, 0.5, 0.5)], "channel_names": ["a", "b"]}
    m = mm.ArrayManager(data, md, chunks=(1, 4, 16, 16))
    m.build_pyramid(num_levels=2, downscale_factor=(1, 2, 2))
    options = {"shards": (1, 8, 32, 48)} if sharded and zarr_format == 3 else {"shards": None}
    m.to_zarr(str(path), zarr_format=zarr_format, ngff_version="0.5" if zarr_format == 3 else "0.4",
              progress=False, **options)
    image = mm.ZarrManager(str(path), mode="r+")
    labels = np.zeros((8, 32, 48), np.uint16)
    labels[2:6, 4:12, 4:12] = 7
    lab_md = dict(image.metadata, axes="zyx", size=[labels.shape], chunksize=[(4, 16, 16)], dtype="uint16",
                  scales=image.metadata["scales"][:1], translations=image.metadata["translations"][:1], shards=None)
    image.create_empty_group("cells", lab_md, data_type="label")
    image.write_label_region(labels, group="labels/cells")
    return data, labels


def _has_zip64_extra(extra: bytes) -> bool:
    i = 0
    while i + 4 <= len(extra):
        tag, size = struct.unpack("<HH", extra[i:i + 4])
        if tag == 0x0001:
            return True
        i += 4 + size
    return False


def test_ozx_follows_rfc9_and_reads_back(tmp_path):
    data, labels = _image(tmp_path / "img.ome.zarr")
    (tmp_path / "img.ome.zarr" / ".DS_Store").write_bytes(b"not part of the store")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the label image has no shards: warned about, tested below
        out = write_ozx(tmp_path / "img.ome.zarr", tmp_path / "img.ozx")

    with zipfile.ZipFile(out) as z:
        assert z.testzip() is None  # every CRC matches
        infos = z.infolist()
        names = [i.filename for i in infos]
        comment = json.loads(z.comment)
    # the root zarr.json first, then every zarr.json breadth-first, then the chunks and shards
    assert names[0] == "zarr.json"
    is_meta = [n.rsplit("/", 1)[-1] == "zarr.json" for n in names]
    n_meta = is_meta.index(False)
    assert not any(is_meta[n_meta:])
    assert [n.count("/") for n in names[:n_meta]] == sorted(n.count("/") for n in names[:n_meta])
    assert "labels/cells/0/zarr.json" in names and ".DS_Store" not in names
    # stored (no zip compression), ZIP64 everywhere, the OME version in the comment
    assert {i.compress_type for i in infos} == {zipfile.ZIP_STORED}
    assert all(_has_zip64_extra(i.extra) for i in infos)
    assert b"PK\x06\x06" in out.read_bytes()  # ZIP64 end of central directory record
    assert comment == {"ome": {"version": "0.5", "zipFile": {"centralDirectory": {"jsonFirst": True}}}}

    root = zarr.open_group(zarr.storage.ZipStore(str(out), mode="r"), mode="r")
    np.testing.assert_array_equal(root["0"][:], data)
    np.testing.assert_array_equal(root["labels/cells/0"][:], labels)
    assert (tmp_path / "img.ome.zarr" / "zarr.json").exists()  # the input is kept


def test_unsharded_arrays_are_packed_with_a_warning(tmp_path):
    _image(tmp_path / "img.ome.zarr", sharded=False)
    with pytest.warns(UserWarning, match="without shards"):
        write_ozx(tmp_path / "img.ome.zarr", tmp_path / "img.ozx")


def test_refusals(tmp_path, monkeypatch):
    _image(tmp_path / "v2.ome.zarr", zarr_format=2)
    with pytest.raises(ValueError, match="Zarr v2"):
        write_ozx(tmp_path / "v2.ome.zarr", tmp_path / "v2.ozx")
    assert not (tmp_path / "v2.ozx").exists()

    _image(tmp_path / "img.ome.zarr")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        write_ozx(tmp_path / "img.ome.zarr", tmp_path / "img.ozx")
        with pytest.raises(FileExistsError, match="overwrite"):
            write_ozx(tmp_path / "img.ome.zarr", tmp_path / "img.ozx")
        write_ozx(tmp_path / "img.ome.zarr", tmp_path / "img.ozx", overwrite=True)
        with pytest.raises(FileExistsError):  # inside the store it packs
            write_ozx(tmp_path / "img.ome.zarr", tmp_path / "img.ome.zarr" / "copy.ozx")
    with pytest.warns(UserWarning, match="does not end with .ozx"):
        write_ozx(tmp_path / "img.ome.zarr", tmp_path / "img.zip")
    assert not list(tmp_path.glob(".*.partial"))  # no leftover

    monkeypatch.setattr(sys, "argv", ["zarrsmith", "zip", "-i", str(tmp_path / "img.ome.zarr"),
                                      "-z", "s3://bucket/img.ozx"])
    with pytest.raises(SystemExit):  # remote outputs are refused when the arguments are read
        cli.main()


def test_command_line(tmp_path, monkeypatch, capsys):
    _image(tmp_path / "img.ome.zarr")
    monkeypatch.setattr(sys, "argv", ["zarrsmith", "zip", "-i", str(tmp_path / "img.ome.zarr"),
                                      "-z", str(tmp_path / "img.ozx")])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cli.main()
    assert "Wrote" in capsys.readouterr().out
    with zipfile.ZipFile(tmp_path / "img.ozx") as z:
        assert z.namelist()[0] == "zarr.json"


# ---- BioImage Archive (.ome.zarr.zip) ------------------------------------------------------

from zarrsmith.utils import ozx  # noqa: E402
from zarrsmith.utils.ozx import default_bia_zip_path, write_bia_zip  # noqa: E402


@pytest.mark.parametrize("zarr_format", [3, 2])
def test_bia_zip_unzips_to_the_image_folder(tmp_path, zarr_format):
    data, labels = _image(tmp_path / "img.ome.zarr", zarr_format=zarr_format)
    out = write_bia_zip(tmp_path / "img.ome.zarr", verify=True)
    assert out == tmp_path / "img.ome.zarr.zip"

    with zipfile.ZipFile(out) as z:
        infos = z.infolist()
        names = [i.filename for i in infos]
        assert z.testzip() is None and z.comment == b""
        z.extractall(tmp_path / "unzipped")
    assert all(n.startswith("img.ome.zarr/") for n in names)
    assert names[0] == ("img.ome.zarr/zarr.json" if zarr_format == 3 else "img.ome.zarr/.zgroup")
    assert {i.compress_type for i in infos} == {zipfile.ZIP_STORED}
    # unzipping gives the image back, file for file
    original = sorted(p.relative_to(tmp_path / "img.ome.zarr") for p in (tmp_path / "img.ome.zarr").rglob("*")
                      if p.is_file())
    restored = tmp_path / "unzipped" / "img.ome.zarr"
    assert sorted(p.relative_to(restored) for p in restored.rglob("*") if p.is_file()) == original
    zm = mm.ZarrManager(str(restored))
    np.testing.assert_array_equal(zm.data[0].compute(), data)
    np.testing.assert_array_equal(zm.labels["cells"].data[0].compute(), labels)


def test_bia_zip_names_and_size_limits(tmp_path, monkeypatch):
    assert default_bia_zip_path("/d/img.ome.zarr") == default_bia_zip_path("/d/img.zarr") == \
        default_bia_zip_path("/d/img").with_name("img.ome.zarr.zip")
    _image(tmp_path / "img.ome.zarr")
    with pytest.raises(ValueError, match="does not end with .ome.zarr.zip"):
        write_bia_zip(tmp_path / "img.ome.zarr", tmp_path / "img.zip")
    with pytest.raises(ValueError, match="does not end with .ome.zarr.zip"):
        write_bia_zip(tmp_path / "img.ome.zarr", tmp_path / "img.OME.ZARR.ZIP")  # lower case

    monkeypatch.setattr(ozx, "BIA_RECOMMENDED_BYTES", 1)
    with pytest.warns(UserWarning, match="recommends zips below"):
        write_bia_zip(tmp_path / "img.ome.zarr", tmp_path / "a.ome.zarr.zip")
    monkeypatch.setattr(ozx, "BIA_MAX_BYTES", 1)
    with pytest.raises(ValueError, match="accepts no file larger than"):
        write_bia_zip(tmp_path / "img.ome.zarr", tmp_path / "b.ome.zarr.zip")
    assert not (tmp_path / "b.ome.zarr.zip").exists()  # refused before writing


def test_bia_zip_command_line(tmp_path, monkeypatch, capsys):
    _image(tmp_path / "img.ome.zarr")
    monkeypatch.setattr(sys, "argv", ["zarrsmith", "bioimage-archive-zip", "-i", str(tmp_path / "img.ome.zarr"),
                                      "--verify"])
    cli.main()
    assert "unzips to img.ome.zarr/" in capsys.readouterr().out
    assert (tmp_path / "img.ome.zarr.zip").is_file()
