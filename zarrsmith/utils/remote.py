"""Reading OME-Zarr stores at remote addresses (``https://``, ``s3://``, ``gs://``...) through fsspec.

Remote stores are read only: every output of ZarrSmith is written to a local path (copy it to
remote storage afterwards). The core install reads ``https://``, ``s3://`` and ``gs://``
(``fsspec``, ``aiohttp`` and ``s3fs`` come with ``ome-zarr``; ``gcsfs`` is a core dependency).
"""
from __future__ import annotations

import functools
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

#: A URL with a scheme other than file:// (e.g. https://, s3://, gs://).
_URL = re.compile(r"^(?P<scheme>[a-zA-Z][a-zA-Z0-9+.-]*)://")

#: The fsspec package each common protocol needs, for a helpful error when it is missing.
_PROTOCOL_PACKAGES = {"s3": "s3fs", "s3a": "s3fs", "gs": "gcsfs", "gcs": "gcsfs", "http": "aiohttp",
                      "https": "aiohttp", "az": "adlfs", "abfs": "adlfs", "abfss": "adlfs"}


def remote_scheme(path: Any) -> Optional[str]:
    """The scheme of ``path`` when it is a remote address (``"https"``, ``"s3"``...), else ``None``
    (local paths, ``file://`` URLs, ``Path`` objects)."""
    if path is None or isinstance(path, Path):
        return None
    match = _URL.match(str(path).strip())
    if match is None or match.group("scheme").lower() == "file":
        return None
    return match.group("scheme").lower()


def is_remote(path: Any) -> bool:
    """Whether ``path`` is a remote address such as ``https://...``, ``s3://...`` or ``gs://...``."""
    return remote_scheme(path) is not None


def local_path(path: Any) -> Any:
    """``path`` without a ``file://`` scheme (other values unchanged)."""
    text = str(path) if path is not None else path
    if text is not None and text.lower().startswith("file://"):
        return text[len("file://"):]
    return path


#: Options for every remote read of this process (``zarrsmith ... --storage_options``), see
#: :func:`set_storage_options`.
_PROCESS_OPTIONS: Optional[Dict[str, Any]] = None


def set_storage_options(storage_options: Optional[Dict[str, Any]]) -> None:
    """Use ``storage_options`` for every remote read of this process that is not given its own (what
    ``--storage_options`` sets); ``None`` goes back to the defaults of :func:`default_storage_options`."""
    global _PROCESS_OPTIONS
    _PROCESS_OPTIONS = dict(storage_options) if storage_options is not None else None


def default_storage_options(url: str, storage_options: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The fsspec options to read ``url`` with: ``storage_options`` when given; for ``s3://`` without
    credentials configured (environment, ``~/.aws``), anonymous access, which reads public buckets.
    The endpoint of a non-AWS S3 service is set as for any AWS tool (``AWS_ENDPOINT_URL``), or with
    ``storage_options={"endpoint_url": ...}``."""
    if storage_options is not None:
        return dict(storage_options)
    if _PROCESS_OPTIONS is not None:
        return dict(_PROCESS_OPTIONS)
    if remote_scheme(url) in ("s3", "s3a") and not _aws_credentials_found():
        return {"anon": True}
    return {}


@functools.lru_cache(maxsize=None)
def _aws_credentials_found() -> bool:
    """Whether AWS credentials are configured, looked up once per process: the lookup can take
    seconds (botocore also asks the cloud metadata endpoint), and every remote store needs it.
    Without botocore, ``True``: s3fs then decides."""
    try:
        import botocore.session

        return botocore.session.get_session().get_credentials() is not None
    except Exception:  # noqa: BLE001
        return True


def remote_store(url: str, *, storage_options: Optional[Dict[str, Any]] = None):
    """A read-only Zarr store for the remote ``url`` (``zarr.storage.FsspecStore``)."""
    import zarr

    scheme = remote_scheme(url)
    if scheme is None:
        raise ValueError(f"{url} is not a remote address.")
    options = default_storage_options(url, storage_options)
    try:
        return zarr.storage.FsspecStore.from_url(str(url).rstrip("/"), read_only=True, storage_options=options)
    except ImportError as e:
        package = _PROTOCOL_PACKAGES.get(scheme)
        hint = f" (pip install {package})" if package else ""
        raise ImportError(f"Reading {scheme}:// stores needs an fsspec backend for {scheme}{hint}: {e}") from e


def open_group(path: Any, *, storage_options: Optional[Dict[str, Any]] = None):
    """The Zarr group at a local path or a remote address, read only."""
    import zarr

    return zarr.open_group(remote_store(str(path), storage_options=storage_options) if is_remote(path) else str(path),
                           mode="r")


def remote_output_refusal(path: Any) -> Optional[str]:
    """Why ``path`` cannot be written to when it is a remote address, else ``None``: ZarrSmith writes
    only to local paths."""
    if not is_remote(path):
        return None
    return (f"{path} is a remote address: ZarrSmith only reads remote stores. Write the output to a local "
            "path and copy it to remote storage afterwards.")


def refuse_remote_output(path: Any) -> None:
    """Raise ``ValueError`` when ``path`` is a remote address (see :func:`remote_output_refusal`)."""
    refusal = remote_output_refusal(path)
    if refusal is not None:
        raise ValueError(refusal)


# ---- remote folders of stores (e.g. the tile stores of a mosaic) ----------------------------

#: Files that mark the root of a Zarr store (v3, then v2).
_STORE_MARKERS = ("zarr.json", ".zattrs", ".zgroup")


def group_names(group) -> List[str]:
    """The names of the subgroups of ``group`` its store lists. A remote store served over plain https
    (an object store) lists nothing: callers add the groups the NGFF metadata names."""
    try:
        return list(group.group_keys())
    except Exception:  # noqa: BLE001 - listing is an optional capability of remote stores
        return []


def remote_join(url: str, *names: str) -> str:
    """``url`` with ``names`` appended as path parts (``s3://b/f`` + ``x`` -> ``s3://b/f/x``)."""
    return "/".join([str(url).rstrip("/")] + [str(n).strip("/") for n in names])


def remote_name(url: str) -> str:
    """The last part of ``url`` (``s3://b/f/tile.ome.zarr/`` -> ``tile.ome.zarr``)."""
    return str(url).rstrip("/").rsplit("/", 1)[-1]


def remote_parent(url: str) -> str:
    """``url`` without its last part."""
    return str(url).rstrip("/").rsplit("/", 1)[0]


def _filesystem(url: str, storage_options: Optional[Dict[str, Any]] = None):
    import fsspec

    return fsspec.core.url_to_fs(str(url), **default_storage_options(url, storage_options))


def is_remote_store(url: str, *, storage_options: Optional[Dict[str, Any]] = None, _fs=None) -> bool:
    """Whether a Zarr store starts at ``url`` (its ``zarr.json``, or ``.zattrs``/``.zgroup`` for v2,
    exists). Needs no listing, so it works on any https server."""
    if _fs is None:
        fs, path = _filesystem(url, storage_options)
    else:  # the filesystem of the folder, for many stores in a row
        fs, path = _fs, _fs._strip_protocol(str(url))
    for marker in _STORE_MARKERS:
        try:
            if fs.exists(f"{path.rstrip('/')}/{marker}"):
                return True
        except Exception:  # noqa: BLE001 - e.g. a server refusing the request: not a store
            continue
    return False


def remote_stores(url: str, *, storage_options: Optional[Dict[str, Any]] = None) -> List[str]:
    """The Zarr stores directly inside the remote folder ``url``, as URLs, by name.

    Raises ``ValueError`` when the folder cannot be listed: object storage served over plain
    https does not list folders. Use its ``s3://`` (or ``gs://``) address, or name the stores
    (e.g. ``zarrsmith fuse-labels --tiles_csv``)."""
    fs, path = _filesystem(url, storage_options)
    try:
        entries = fs.ls(path.rstrip("/"), detail=True)
    except Exception as e:  # noqa: BLE001 - FileNotFoundError, permission or listing refused
        entries, reason = [], f" ({type(e).__name__}: {e})"
    else:
        reason = ""
    folders = [str(e["name"]).rstrip("/") for e in entries if e.get("type") == "directory"]
    if not folders:
        raise ValueError(f"Cannot list the stores in {url}{reason}: object storage over https does not list "
                         "folders. Use its s3:// or gs:// address, or name the stores (zarrsmith fuse-labels "
                         "--tiles_csv).")
    from concurrent.futures import ThreadPoolExecutor

    candidates = [remote_join(url, n) for n in sorted(remote_name(f) for f in folders)]
    with ThreadPoolExecutor(max_workers=min(16, len(candidates))) as pool:  # one small request each
        found = list(pool.map(lambda c: is_remote_store(c, _fs=fs), candidates))
    return [c for c, ok in zip(candidates, found) if ok]
