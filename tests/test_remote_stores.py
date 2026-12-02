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
    assert remote.default_storage_options("s3://bucket/a.zarr") == {"anon": True}
