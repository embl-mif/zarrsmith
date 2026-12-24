"""Reading OME-Zarr stores at remote addresses, served here over http from a local folder."""
from __future__ import annotations

import functools
import http.server
import sys
import threading

import os
import re

import numpy as np
import pytest

import zarrsmith.microscope_manager as mm
from zarrsmith.cli import zarrsmith as cli
from zarrsmith.utils import remote


class _ObjectStore(http.server.SimpleHTTPRequestHandler):
    """Serves files with byte ranges, also suffix ranges (``bytes=-N``, used to read a shard's
    index), as object stores (S3, https) do."""

    def log_message(self, *args):  # quiet
        pass

    def send_head(self):
        match = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", ""))
        path = self.translate_path(self.path)
        if match is None or not os.path.isfile(path):
            return super().send_head()
        size = os.path.getsize(path)
        first, last = match.groups()
        if first == "":  # the last N bytes
            start, end = max(0, size - int(last)), size - 1
        else:
            start, end = int(first), min(size - 1, int(last)) if last else size - 1
        if start > end:
            self.send_error(416, "Range not satisfiable")
            return None
        handle = open(path, "rb")
        handle.seek(start)
        self.send_response(206)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Content-Length", str(end - start + 1))
        self.end_headers()
        self._remaining = end - start + 1
        return handle

    def copyfile(self, source, outputfile):
        remaining = getattr(self, "_remaining", None)
        if remaining is None:
            return super().copyfile(source, outputfile)
        outputfile.write(source.read(remaining))
        self._remaining = None


class _NoListing(_ObjectStore):
    """No folder listings either, like S3 over https."""

    def list_directory(self, path):
        self.send_error(404, "No listing")
        return None


class _Listing(_ObjectStore):
    pass


def _serve(folder, handler):
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(handler, directory=str(folder)))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, f"http://127.0.0.1:{server.server_address[1]}"


@pytest.fixture(params=[_NoListing, _Listing], ids=["no-listing", "listing"])
def served(tmp_path, request):
    """A folder served over http; yields (folder, base url)."""
    folder = tmp_path / "bucket"
    folder.mkdir()
    server, url = _serve(folder, request.param)
    yield folder, url
    server.shutdown()


def _image(folder, name="img.ome.zarr", zarr_format=3):
    data = (np.arange(2 * 3 * 8 * 32 * 48) % 251).astype(np.uint16).reshape(2, 3, 8, 32, 48)
    md = {"axes": "tczyx", "scales": [(2.0, 0.5, 0.5)], "units": ("micrometer",) * 3,
          "translations": {"z": 1.0, "y": 10.0, "x": 20.0}, "channel_names": ["a", "b", "c"]}
    m = mm.ArrayManager(data, md, chunks=(1, 1, 8, 16, 16))
    m.build_pyramid(num_levels=2, downscale_factor=(1, 2, 2))
    m.to_zarr(str(folder / name), zarr_format=zarr_format, ngff_version="0.4" if zarr_format == 2 else "0.5",
              progress=False)
    return data


def _run(monkeypatch, *argv):
    monkeypatch.setattr(sys, "argv", ["zarrsmith", *map(str, argv)])
    cli.main()


@pytest.mark.parametrize("zarr_format", [2, 3])
def test_a_remote_store_reads_like_a_local_one(served, zarr_format):
    folder, url = served
    data = _image(folder, zarr_format=zarr_format)
    local = mm.ZarrManager(str(folder / "img.ome.zarr"))
    zm = mm.ZarrManager(f"{url}/img.ome.zarr")
    assert zm.metadata["axes"] == local.metadata["axes"] and zm.metadata["scales"] == local.metadata["scales"]
    assert zm.metadata["translations"] == local.metadata["translations"]
    assert zm.metadata["channel_names"] == ["a", "b", "c"] and len(zm.data) == 2
    np.testing.assert_array_equal(zm.data[0].compute(), data)
    np.testing.assert_array_equal(zm.data[1].compute(), local.data[1].compute())


def test_remote_labels_are_found_without_listing(served):
    folder, url = served
    _image(folder)
    image = mm.ZarrManager(str(folder / "img.ome.zarr"), mode="r+")
    labels = np.zeros((2, 8, 32, 48), np.uint16)
    labels[:, :, 4:12, 4:12] = 7
    md = dict(image.metadata, axes="tzyx", size=[labels.shape], chunksize=[(1, 8, 16, 16)], dtype="uint16",
              scales=image.metadata["scales"][:1], translations=image.metadata["translations"][:1],
              shards=None)  # the image's shards have 5 axes; the labels have 4
    image.create_empty_group("cells", md, data_type="label")
    image.write_label_region(labels, group="labels/cells")
    zm = mm.ZarrManager(f"{url}/img.ome.zarr")
    assert "cells" in zm.labels
    np.testing.assert_array_equal(zm.labels["cells"].data[0].compute(), labels)


def test_remote_stores_are_read_only(served, tmp_path):
    folder, url = served
    _image(folder)
    with pytest.raises(ValueError, match="can only be read"):
        mm.ZarrManager(f"{url}/img.ome.zarr", mode="r+")
    zm = mm.ZarrManager(f"{url}/img.ome.zarr")
    with pytest.raises(FileExistsError, match="remote address"):
        zm.to_zarr(f"{url}/copy.ome.zarr")
    assert not (folder / "copy.ome.zarr").exists()


def test_a_missing_remote_store_names_the_endpoint(served):
    # e.g. s3://idr/... read from AWS when the bucket is on another S3 service: no group there
    _, url = served
    with pytest.raises(FileNotFoundError, match="endpoint_url"):
        mm.ZarrManager(f"{url}/missing.ome.zarr")


def test_cli_commands_read_remote_inputs(served, tmp_path, monkeypatch):
    folder, url = served
    data = _image(folder)
    src = f"{url}/img.ome.zarr"

    _run(monkeypatch, "convert", "-i", src, "-z", tmp_path / "copy.ome.zarr")  # the reader is detected
    np.testing.assert_array_equal(mm.ZarrManager(str(tmp_path / "copy.ome.zarr")).data[0].compute(), data)

    _run(monkeypatch, "project", "-i", src, "-z", tmp_path / "mip.ome.zarr")
    np.testing.assert_array_equal(mm.ZarrManager(str(tmp_path / "mip.ome.zarr")).data[0].compute(), data.max(axis=2))

    _run(monkeypatch, "plan-tiles", "-i", src, "-oc", tmp_path / "tiles.csv", "-ts", "y=16;x=24")
    assert len((tmp_path / "tiles.csv").read_text().splitlines()) == 1 + 4

    _run(monkeypatch, "allocate", "-t", src, "-z", tmp_path / "empty.ome.zarr", "-dt", "float32")
    empty = mm.ZarrManager(str(tmp_path / "empty.ome.zarr"))
    assert empty.data[0].shape == data.shape and empty.metadata["translations"][0]["x"] == 20.0

    with pytest.raises(SystemExit):  # refused when the arguments are read: nothing is written anywhere
        _run(monkeypatch, "project", "-i", src, "-z", f"{url}/mip.ome.zarr")
    assert not any(p.name.startswith("http") for p in tmp_path.iterdir())


def test_storage_options():
    assert remote.is_remote("https://host/a.zarr") and remote.is_remote("s3://bucket/a.zarr")
    assert remote.is_remote("gs://bucket/a.zarr")
    assert not remote.is_remote("/data/a.zarr") and not remote.is_remote("file:///data/a.zarr")
    assert not remote.is_remote("C:/data/a.zarr")
    assert remote.local_path("file:///data/a.zarr") == "/data/a.zarr"
    assert remote.default_storage_options("https://host/a.zarr") == {}
    assert remote.default_storage_options("s3://b/a.zarr", {"endpoint_url": "https://s3.example"}) == \
        {"endpoint_url": "https://s3.example"}


def test_s3_without_credentials_reads_anonymously(monkeypatch):
    botocore_session = pytest.importorskip("botocore.session")

    class _Session:
        def get_credentials(self):
            return None

    monkeypatch.setattr(botocore_session, "get_session", lambda: _Session())
    remote._aws_credentials_found.cache_clear()  # looked up once per process
    try:
        assert remote.default_storage_options("s3://bucket/a.zarr") == {"anon": True}
    finally:
        remote._aws_credentials_found.cache_clear()


# ---- fuse and fuse-labels with remote tile stores --------------------------------------------

def _tile(folder, name, x0, value, *, label=False):
    """One tile store, 4 x 16 x 24, at x0 (tiles 16 apart overlap by 8)."""
    data = np.full((4, 16, 24), value, np.uint16)
    md = {"axes": "zyx", "scales": [(1.0, 1.0, 1.0)], "translations": {"z": 0.0, "y": 0.0, "x": float(x0)}}
    if label:
        md["data_type"] = "label"
    mm.ArrayManager(data, md).to_zarr(str(folder / name), drop_singleton=False, progress=False)


def _listing(request) -> bool:
    return "no-listing" not in request.node.name


def test_fuse_reads_remote_tile_stores(served, tmp_path, monkeypatch, request):
    folder, url = served
    for name, x0, value in (("a.ome.zarr", 0, 100), ("b.ome.zarr", 16, 300)):
        _tile(folder, name, x0, value)
    _run(monkeypatch, "fuse", "-i", folder, "-z", tmp_path / "local.ome.zarr", "-nl", "1")
    if not _listing(request):  # object storage over https cannot list the folder: name the stores
        with pytest.raises(ValueError, match="Cannot list the stores"):
            _run(monkeypatch, "fuse", "-i", url, "-z", tmp_path / "remote.ome.zarr", "-nl", "1")
        stores = tmp_path / "stores.txt"
        stores.write_text("store\na.ome.zarr\nb.ome.zarr\n")
        _run(monkeypatch, "fuse", "-i", url, "--stores", stores, "-z", tmp_path / "remote.ome.zarr", "-nl", "1")
    else:
        _run(monkeypatch, "fuse", "-i", url, "-z", tmp_path / "remote.ome.zarr", "-nl", "1")
    local, remote_out = (mm.ZarrManager(str(tmp_path / n)) for n in ("local.ome.zarr", "remote.ome.zarr"))
    np.testing.assert_array_equal(remote_out.data[0].compute(), local.data[0].compute())
    assert remote_out.data[0].shape[-1] == 40


def test_fuse_labels_reads_remote_tile_stores_named_by_the_tiles_csv(served, tmp_path, monkeypatch):
    folder, url = served
    for name, x0, value in (("t1_labels.ome.zarr", 0, 1), ("t2_labels.ome.zarr", 16, 1)):
        _tile(folder, name, x0, value, label=True)
    csv = tmp_path / "tiles.csv"
    csv.write_text("tile_index,segmented_tile_path\n1,/elsewhere/t1_labels.ome.zarr\n2,/elsewhere/t2_labels.ome.zarr\n")
    args = ["--tiles_csv", csv, "--label_offset_step", 1000, "-nl", "1"]
    _run(monkeypatch, "fuse-labels", "-i", folder, "-z", tmp_path / "local.ome.zarr", *args)
    _run(monkeypatch, "fuse-labels", "-i", url, "-z", tmp_path / "remote.ome.zarr", *args)  # listing or not
    local = mm.ZarrManager(str(tmp_path / "local.ome.zarr")).data[0].compute()
    remote_out = mm.ZarrManager(str(tmp_path / "remote.ome.zarr")).data[0].compute()
    np.testing.assert_array_equal(remote_out, local)
    assert set(np.unique(remote_out)) == {1001, 2001}


def test_raw_acquisitions_are_not_read_remotely(monkeypatch, tmp_path):
    with pytest.raises(ValueError, match="only OME-Zarr tile stores are read remotely"):
        _run(monkeypatch, "fuse", "-i", "https://host/acquisition", "-m", "micro-reader", "-z", tmp_path / "o.ome.zarr")


def test_storage_options_from_the_command_line(tmp_path, monkeypatch, capsys):
    import pickle

    from zarrsmith.mosaic_manager import ZarrTileArray

    _image(tmp_path)  # a local input, so the command runs; the options apply to remote reads
    argv = ["plan-tiles", "-i", tmp_path / "img.ome.zarr", "-oc", tmp_path / "tiles.csv", "-ts", "y=16;x=24"]
    with pytest.raises(SystemExit):  # credentials are refused before anything runs
        _run(monkeypatch, *argv, "--storage_options", '{"key": "x", "endpoint_url": "https://s3.example.org"}')
    assert "holds credentials (key)" in capsys.readouterr().err
    try:
        _run(monkeypatch, *argv, "--storage_options", '{"endpoint_url": "https://s3.example.org"}')
        assert remote.default_storage_options("s3://bucket/a.zarr") == {"endpoint_url": "https://s3.example.org"}
        tile = ZarrTileArray("s3://bucket/a.zarr", "0", "zyx", None, None, (1, 2, 3), "uint16")
    finally:
        remote.set_storage_options(None)
    # a worker process (started fresh) reads with the options of the process that made the tile
    assert pickle.loads(pickle.dumps(tile)).storage_options == {"endpoint_url": "https://s3.example.org"}
    assert remote.default_storage_options("https://host/a.zarr") == {}
