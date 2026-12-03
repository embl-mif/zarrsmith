"""Pack an OME-Zarr into one zip file, in two layouts:

* :func:`write_ozx`, a zipped OME-Zarr (``.ozx``) following RFC-9 of OME-NGFF ("Zipped OME-Zarr",
  https://ngff.openmicroscopy.org/rfc/9/index.html; a proposal under review);
* :func:`write_bia_zip`, the ``.ome.zarr.zip`` the BioImage Archive (EMBL-EBI) asks submitters for
  (https://www.ebi.ac.uk/bioimage-archive/help-zarr/).

Both write the archive the same way:

- Entries are stored without zip compression: the chunks are already compressed by their codecs,
  and stored entries can be read in place, by byte range.
- ZIP64 is used for every entry and for the end of the archive, whatever the size. Python's
  :mod:`zipfile` adds ZIP64 only where it is needed, so the archive is written here.
- The metadata comes first: the root ``zarr.json`` (Zarr v2: ``.zgroup``/``.zattrs``), then the
  metadata of every group and array breadth-first, then the chunks and shards; the central
  directory lists them in the same order.
- Files and folders whose name starts with ``.`` (e.g. ``.DS_Store``) are left out, except the
  Zarr v2 metadata files.
- The archive is written next to the output and moved there once complete, so an interrupted run
  never leaves a partial zip. Outputs are local only.

The layouts differ:

- RFC-9 (``.ozx``): the zip's root is the OME-Zarr root (no enclosing folder); the store must be
  Zarr v3 (NGFF 0.5 or later); the archive comment is
  ``{"ome": {"version": ..., "zipFile": {"centralDirectory": {"jsonFirst": true}}}}``; arrays
  without shards are warned about (RFC-9 recommends sharding, for fewer entries).
- BioImage Archive (``<name>.ome.zarr.zip``): the zip holds the ``<name>.ome.zarr`` folder, so
  unzipping it gives the folder back; Zarr v2 and v3 are both packed; no archive comment. The
  Archive does not accept files larger than 2 TB (refused before anything is written) and
  recommends zips below 100 GB (warned about).
"""
from __future__ import annotations

import json
import os
import struct
import time
import warnings
import zipfile
import zlib
from pathlib import Path
from typing import Iterator, List, Optional, Tuple

from .output_path import output_refusal

#: Size of the pieces a file is copied (and its CRC computed) by, so a large shard is never held whole.
_COPY_BYTES = 16 * 1024 * 1024
_VERSION = 45  # "version needed to extract" for ZIP64
_UTF8 = 0x0800  # general purpose flag: names are UTF-8
_MAX32 = 0xFFFFFFFF
_MAX16 = 0xFFFF
#: Zarr metadata files (v3, then v2): they come first in the archive.
_METADATA = ("zarr.json", ".zgroup", ".zattrs", ".zarray", ".zmetadata")

#: The BioImage Archive accepts no file larger than this ("2 TB").
BIA_MAX_BYTES = 2 * 10**12
#: The BioImage Archive recommends zips below this, for reliable uploads.
BIA_RECOMMENDED_BYTES = 100 * 10**9
#: The extension the BioImage Archive asks for (lower case).
BIA_SUFFIX = ".ome.zarr.zip"


def _dos_time(mtime: float) -> Tuple[int, int]:
    t = time.localtime(max(mtime, 315532800))  # the zip format starts in 1980
    return ((t.tm_hour << 11) | (t.tm_min << 5) | (t.tm_sec // 2),
            ((t.tm_year - 1980) << 9) | (t.tm_mon << 5) | t.tm_mday)


def _is_metadata(name: str) -> bool:
    return name.rsplit("/", 1)[-1] in _METADATA


def _store_files(root: Path) -> List[str]:
    """The files of the store under ``root`` as zip names (``/``-separated, relative to it): the
    metadata first, breadth-first (the root's first), then the other files in name order."""
    names = []
    for folder, dirs, files in os.walk(root):
        dirs[:] = sorted(d for d in dirs if not d.startswith("."))
        rel = Path(folder).relative_to(root)
        names += [(rel / f).as_posix() for f in files if not f.startswith(".") or f in _METADATA]
    meta = sorted((n for n in names if _is_metadata(n)),
                  key=lambda n: (n.count("/"), n.rsplit("/", 1)[0] if "/" in n else "",
                                 _METADATA.index(n.rsplit("/", 1)[-1])))
    return meta + sorted(n for n in names if not _is_metadata(n))


def _ome_version(root: Path, *, v2: bool = False) -> str:
    """The NGFF version of the OME-Zarr at ``root``; ``ValueError`` for a store that is not one.
    Zarr v2 stores (NGFF 0.4 and earlier) are accepted only with ``v2``."""
    meta_path = root / "zarr.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        version = ((meta.get("attributes") or {}).get("ome") or {}).get("version")
        if meta.get("node_type") != "group" or not version:
            raise ValueError(f"{root}/zarr.json is not the root group of an OME-Zarr (no attributes.ome.version).")
        return str(version)
    old = (root / ".zattrs").is_file() or (root / ".zgroup").is_file()
    if old and v2:
        attrs = json.loads((root / ".zattrs").read_text(encoding="utf-8")) if (root / ".zattrs").is_file() else {}
        found = [m.get("version") for m in attrs.get("multiscales") or [] if isinstance(m, dict)]
        if not (found or "plate" in attrs or "well" in attrs):
            raise ValueError(f"{root} is a Zarr v2 store without OME metadata (no multiscales): not an OME-Zarr.")
        return str(found[0] if found and found[0] else "0.4")
    raise ValueError(
        f"{root} has no zarr.json at its root"
        + (": it is Zarr v2 (NGFF 0.4), and a zipped OME-Zarr holds a Zarr v3 store (NGFF 0.5 or later). "
           "Convert it first, e.g. zarrsmith convert -i IN -z OUT -zf 3." if old else ": it is not an OME-Zarr."))


def _unsharded_arrays(root: Path, names: List[str]) -> List[str]:
    """The Zarr v3 arrays of the store whose chunks are separate files (no sharding codec)."""
    found = []
    for name in names:
        if not _is_metadata(name):
            break  # the metadata comes first
        if name.rsplit("/", 1)[-1] != "zarr.json":
            continue
        meta = json.loads((root / name).read_text(encoding="utf-8"))
        if meta.get("node_type") == "array" and not any(
                c.get("name") == "sharding_indexed" for c in meta.get("codecs") or []):
            found.append(name.rsplit("/", 1)[0] if "/" in name else ".")
    return found


def _write_entry(out, path: Path, name: str) -> Tuple[int, int, int, int, int]:
    """Write one stored entry (local header with ZIP64 sizes, then the data of ``path``); return
    ``(offset, size, crc, dos time, dos date)``. The CRC is patched into the header afterwards,
    so every file is read once."""
    stat = path.stat()
    size = stat.st_size
    mod_time, mod_date = _dos_time(stat.st_mtime)
    encoded = name.encode("utf-8")
    extra = struct.pack("<HHQQ", 0x0001, 16, size, size)
    offset = out.tell()
    out.write(struct.pack("<IHHHHHIIIHH", 0x04034B50, _VERSION, _UTF8, 0, mod_time, mod_date, 0, _MAX32, _MAX32,
                          len(encoded), len(extra)))
    out.write(encoded)
    out.write(extra)
    crc = 0
    with open(path, "rb") as src:
        while True:
            piece = src.read(_COPY_BYTES)
            if not piece:
                break
            crc = zlib.crc32(piece, crc)
            out.write(piece)
    end = out.tell()
    out.seek(offset + 14)  # the CRC field of the local header
    out.write(struct.pack("<I", crc))
    out.seek(end)
    return offset, size, crc, mod_time, mod_date


def _central_directory(entries) -> Iterator[bytes]:
    for name, (offset, size, crc, mod_time, mod_date) in entries:
        encoded = name.encode("utf-8")
        extra = struct.pack("<HHQQQ", 0x0001, 24, size, size, offset)
        yield struct.pack("<IHHHHHHIIIHHHHHII", 0x02014B50, (3 << 8) | _VERSION, _VERSION, _UTF8, 0, mod_time,
                          mod_date, crc, _MAX32, _MAX32, len(encoded), len(extra), 0, 0, 0, 0o100644 << 16,
                          _MAX32) + encoded + extra


def _check_paths(root: Path, out: Path, overwrite: bool) -> None:
    """Refuse an input that is not a local folder, and an output that is a folder, exists (without
    ``overwrite``), is remote or lies inside the input."""
    if not root.is_dir():
        raise FileNotFoundError(f"{root} is not a folder: give a local OME-Zarr store.")
    if out.is_dir():
        raise FileExistsError(f"{out} is a folder: give the path of the zip file to write.")
    if out.exists() and not overwrite:
        raise FileExistsError(f"{out} already exists; pass overwrite=True (--overwrite) to replace it, or choose "
                              "another path.")
    # the rules about the input (not inside it, not a remote address), for a path that does not exist yet
    probe = out.with_name(f".{out.name}.probe") if out.exists() else out
    refusal = output_refusal(probe, sources=[root])
    if refusal is not None:
        raise FileExistsError(refusal.replace(str(probe), str(out)))


def _write_archive(root: Path, out: Path, names: List[str], *, prefix: str = "", comment: bytes = b"") -> None:
    """Write the files ``names`` of ``root`` to the zip ``out``, as ``prefix + name``."""
    partial = out.with_name(f".{out.name}.partial")
    try:
        with open(partial, "wb") as handle:
            entries = [(prefix + name, _write_entry(handle, root / name, prefix + name)) for name in names]
            directory_start = handle.tell()
            for record in _central_directory(entries):
                handle.write(record)
            directory_size = handle.tell() - directory_start
            zip64_end = handle.tell()
            handle.write(struct.pack("<IQHHIIQQQQ", 0x06064B50, 44, (3 << 8) | _VERSION, _VERSION, 0, 0,
                                     len(entries), len(entries), directory_size, directory_start))
            handle.write(struct.pack("<IIQI", 0x07064B50, 0, zip64_end, 1))
            handle.write(struct.pack("<IHHHHIIH", 0x06054B50, 0, 0, _MAX16, _MAX16, _MAX32, _MAX32, len(comment)))
            handle.write(comment)
        os.replace(partial, out)  # replaces an existing file (overwrite) in one step
    finally:
        if partial.exists():
            partial.unlink()


def _check_archive(out: Path, names: List[str], *, verify: bool) -> None:
    """Read the archive back: its entries and sizes from the central directory; with ``verify``,
    also every byte against its CRC (reads the whole archive)."""
    with zipfile.ZipFile(out) as z:
        listed = [i.filename for i in z.infolist()]
        if listed != names:
            raise RuntimeError(f"{out} does not list the files written ({len(listed)} of {len(names)}).")
        if verify:
            bad = z.testzip()
            if bad is not None:
                raise RuntimeError(f"{out}: entry {bad} does not match its CRC.")


def write_ozx(zarr_path: str | Path, ozx_path: str | Path, *, overwrite: bool = False,
              verify: bool = False) -> Path:
    """Pack the local OME-Zarr ``zarr_path`` (Zarr v3, NGFF 0.5 or later) into the zipped OME-Zarr
    ``ozx_path`` following RFC-9 (see the module description), and return its path.

    ``zarr_path`` is left as it is. An existing ``ozx_path`` is refused unless ``overwrite``. The
    archive's entries are read back once written; ``verify`` also reads every byte against its CRC.
    """
    root, out = Path(zarr_path), Path(ozx_path)
    _check_paths(root, out, overwrite)
    if out.suffix.lower() != ".ozx":
        warnings.warn(f"{out} does not end with .ozx, the extension RFC-9 gives zipped OME-Zarr files.",
                      UserWarning, stacklevel=2)
    version = _ome_version(root)
    names = _store_files(root)
    if any(n.lower().endswith((".ozx", ".zip")) for n in names):
        raise ValueError(f"{root} holds a zip file: RFC-9 does not allow zips inside a zipped OME-Zarr.")
    unsharded = _unsharded_arrays(root, names)
    if unsharded:
        warnings.warn(f"Arrays without shards ({', '.join(unsharded[:5])}{', ...' if len(unsharded) > 5 else ''}): "
                      "every chunk becomes a zip entry. RFC-9 recommends sharded arrays, for fewer entries.",
                      UserWarning, stacklevel=2)
    comment = json.dumps({"ome": {"version": version, "zipFile": {"centralDirectory": {"jsonFirst": True}}}},
                         separators=(",", ":")).encode("utf-8")
    _write_archive(root, out, names, comment=comment)
    _check_archive(out, names, verify=verify)
    return out


def default_bia_zip_path(zarr_path: str | Path) -> Path:
    """The BioImage Archive zip of ``zarr_path``, next to it: ``image.ome.zarr`` -> ``image.ome.zarr.zip``
    (``image.zarr`` or ``image`` -> ``image.ome.zarr.zip``)."""
    root = Path(zarr_path)
    name = root.name
    for suffix in (".ome.zarr", ".zarr"):
        if name.lower().endswith(suffix):
            name = name[:-len(suffix)]
            break
    return root.parent / f"{name}{BIA_SUFFIX}"


def write_bia_zip(zarr_path: str | Path, zip_path: Optional[str | Path] = None, *, overwrite: bool = False,
                  verify: bool = False) -> Path:
    """Pack the local OME-Zarr ``zarr_path`` (Zarr v2 or v3) into the ``.ome.zarr.zip`` the BioImage
    Archive asks for, and return its path (default: :func:`default_bia_zip_path`).

    The zip holds one folder, the zip's name without ``.zip`` (``image.ome.zarr.zip`` holds
    ``image.ome.zarr/``), so unzipping it gives the image folder back. The name must end with
    ``.ome.zarr.zip`` (lower case). An image larger than the Archive accepts (:data:`BIA_MAX_BYTES`)
    is refused before anything is written; one above :data:`BIA_RECOMMENDED_BYTES` is packed with
    a warning. The archive's entries are read back once written; ``verify`` also reads every byte
    against its CRC, as the Archive advises checking a zip before uploading it.
    """
    root = Path(zarr_path)
    out = Path(zip_path) if zip_path is not None else default_bia_zip_path(root)
    _check_paths(root, out, overwrite)
    if not out.name.endswith(BIA_SUFFIX):
        raise ValueError(f"{out.name} does not end with {BIA_SUFFIX}: the BioImage Archive asks for that extension, "
                         f"in lower case (e.g. {default_bia_zip_path(root).name}).")
    _ome_version(root, v2=True)
    names = _store_files(root)
    size = sum((root / n).stat().st_size for n in names)
    overhead = sum(150 + 2 * len(n.encode("utf-8")) for n in names)  # headers, a bound
    if size + overhead > BIA_MAX_BYTES:
        raise ValueError(f"{root} holds {size / 1e12:.2f} TB: the BioImage Archive accepts no file larger than "
                         f"{BIA_MAX_BYTES / 1e12:.0f} TB. Split the data (e.g. one image per position or batch of "
                         "timepoints), or ask the Archive how to submit it.")
    if size + overhead > BIA_RECOMMENDED_BYTES:
        warnings.warn(f"{root} holds {size / 1e9:.0f} GB: the BioImage Archive recommends zips below "
                      f"{BIA_RECOMMENDED_BYTES / 1e9:.0f} GB, for more reliable uploads.", UserWarning, stacklevel=2)
    prefix = out.name[:-len(".zip")] + "/"
    _write_archive(root, out, names, prefix=prefix)
    _check_archive(out, [prefix + n for n in names], verify=verify)
    return out
