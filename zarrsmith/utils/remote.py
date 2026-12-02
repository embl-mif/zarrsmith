"""Reading OME-Zarr stores at remote addresses (``https://``, ``s3://``, ``gs://``...) through fsspec.

Remote stores are read only: every output of ZarrSmith is written to a local path (copy it to
remote storage afterwards). ``https://`` and ``s3://`` work with the core install (``fsspec``,
``aiohttp`` and ``s3fs`` come with ``ome-zarr``); ``gs://`` needs ``gcsfs``
(``pip install zarrsmith[remote]``).
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, Optional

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


def default_storage_options(url: str, storage_options: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """The fsspec options to read ``url`` with: ``storage_options`` when given; for ``s3://`` without
    credentials configured (environment, ``~/.aws``), anonymous access, which reads public buckets.
    The endpoint of a non-AWS S3 service is set as for any AWS tool (``AWS_ENDPOINT_URL``), or with
    ``storage_options={"endpoint_url": ...}``."""
    if storage_options is not None:
        return dict(storage_options)
    if remote_scheme(url) in ("s3", "s3a"):
        try:
            import botocore.session

            if botocore.session.get_session().get_credentials() is None:
                return {"anon": True}
        except Exception:  # noqa: BLE001 - without botocore, s3fs decides
            pass
    return {}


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
        hint = f" (pip install {package}{', or zarrsmith[remote]' if package == 'gcsfs' else ''})" if package else ""
        raise ImportError(f"Reading {scheme}:// stores needs an fsspec backend for {scheme}{hint}: {e}") from e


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
