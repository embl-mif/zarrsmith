"""High-content screening (HCS) layouts: where a fused field sits on its plate, and OME-Zarr plates.

ZarrSmith writes one OME-Zarr image per field (``expt_A1_field0.ome.zarr``). Each such image
records where it belongs on its plate under the root attribute :data:`HCS_KEY`::

    "zarrsmith_hcs": {"plate": "expt", "plate_format": [8, 12], "well": "A1", "row": 1,
                      "column": 1, "field": "A1_field0", "field_index": 0}

(``row`` and ``column`` count from 1, as Harmony does). :func:`arrange_fields` then puts those
images, unchanged, into the layouts other tools read:

- ``"plate"``: one OME-Zarr plate (``expt.ome.zarr/A/01/0``), as napari-ome-zarr, vizarr and
  OMERO show it;
- ``"well"``: one OME-Zarr well per store (``expt_A01.ome.zarr/0``), each field an image.

A field image is the same group in every layout, so arranging copies (or moves) folders and
writes the well and plate metadata; no pixel data is rewritten. Column names are zero-padded
(``01`` ... ``12``, so wells sort in order), rows are letters (``A`` ... ``Z``, ``AA`` ...).
"""

from __future__ import annotations

import logging
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import zarr

logger = logging.getLogger(__name__)

#: Root attribute of a field image: where it sits on its plate (see the module docstring).
HCS_KEY = "zarrsmith_hcs"

#: Layouts :func:`arrange_fields` writes.
LAYOUTS = ("plate", "well")

_ZARR_SUFFIXES = (".ome.zarr", ".zarr")
#: ``..._A1_field0`` at the end of a store name (stores fused before :data:`HCS_KEY` existed).
_FIELD_NAME = re.compile(r"^(?P<stem>.*?)_?(?P<row>[A-Za-z]+)(?P<col>\d+)_field(?P<index>\d+)$")


# ---------------------------------------------------------------------------
# names
# ---------------------------------------------------------------------------

def row_name(row: int) -> str:
    """Name of a plate row counted from 1: ``1`` -> ``"A"``, ``27`` -> ``"AA"``."""
    if row < 1:
        raise ValueError(f"Plate rows count from 1, not {row}.")
    letters = ""
    while row > 0:
        row, rest = divmod(row - 1, 26)
        letters = chr(ord("A") + rest) + letters
    return letters


def row_number(name: str) -> int:
    """Inverse of :func:`row_name`: ``"A"`` -> ``1``, ``"AA"`` -> ``27``."""
    if not re.fullmatch(r"[A-Za-z]+", name):
        raise ValueError(f"{name!r} is not a plate row name (letters only).")
    row = 0
    for letter in name.upper():
        row = row * 26 + ord(letter) - ord("A") + 1
    return row


def column_name(column: int, n_columns: int) -> str:
    """Name of a plate column counted from 1, zero-padded to the widest column of the plate
    (at least 2 digits): ``(1, 12)`` -> ``"01"``, ``(7, 1536 // 32)`` -> ``"07"``."""
    if column < 1:
        raise ValueError(f"Plate columns count from 1, not {column}.")
    return f"{column:0{max(2, len(str(max(column, n_columns))))}d}"


def well_name(row: int, column: int) -> str:
    """The well's name as microscopes write it: ``(1, 3)`` -> ``"A3"``."""
    return f"{row_name(row)}{column}"


def store_stem(path: str | Path) -> str:
    """Name of a store without ``.ome.zarr`` / ``.zarr``."""
    name = Path(path).name
    for suffix in _ZARR_SUFFIXES:
        if name.lower().endswith(suffix):
            return name[: -len(suffix)]
    return name


# ---------------------------------------------------------------------------
# where a field sits on its plate
# ---------------------------------------------------------------------------

def field_identity(tiles: Sequence[Any]) -> Optional[Dict[str, Any]]:
    """The :data:`HCS_KEY` record of a field fused from ``tiles``, or ``None`` when the tiles
    come from no well (their reader records none) or from several wells.

    Readers that know the plate (Opera) give each tile ``attrs["row"]``, ``attrs["col"]``
    (from 1), and may give ``attrs["plate"]``, ``attrs["plate_format"]`` and
    ``attrs["well_field"]`` (index of the field within its well).
    """
    if not tiles:
        return None
    wells = {(t.attrs.get("row"), t.attrs.get("col")) for t in tiles}
    if len(wells) != 1:
        return None
    row, column = next(iter(wells))
    if row is None or column is None:
        return None
    first = tiles[0].attrs
    fields = {getattr(t, "field", None) for t in tiles}
    indices = {t.attrs.get("well_field") for t in tiles}
    record: Dict[str, Any] = {"plate": first.get("plate"), "plate_format": first.get("plate_format"),
                              "well": well_name(int(row), int(column)), "row": int(row), "column": int(column),
                              "field": next(iter(fields)) if len(fields) == 1 else None,
                              "field_index": int(next(iter(indices))) if len(indices) == 1 and None not in indices
                              else None}
    if record["plate_format"] is not None:
        record["plate_format"] = [int(v) for v in record["plate_format"]]
    return {k: v for k, v in record.items() if v is not None}


def write_field_identity(group: zarr.Group | str | Path, record: Optional[Dict[str, Any]]) -> None:
    """Store ``record`` (see :func:`field_identity`) on an image; nothing when it is ``None``."""
    if not record:
        return
    if not isinstance(group, zarr.Group):
        group = zarr.open_group(str(group), mode="r+")
    group.attrs[HCS_KEY] = dict(record)


@dataclass
class FieldStore:
    """A field image and where it sits on its plate."""

    path: Path
    plate: str
    stem: str  # the store's name without the field (``expt_A1_field0.ome.zarr`` -> ``expt``)
    row: int
    column: int
    index: int
    plate_format: Optional[Tuple[int, int]]
    zarr_format: int
    ngff_version: str
    channels: Tuple[str, ...]
    scale: Tuple[float, ...]
    shape: Tuple[int, ...]  # of the full-resolution level
    identity: Dict[str, Any]

    @property
    def well(self) -> Tuple[int, int]:
        return self.row, self.column


def read_field_store(path: str | Path) -> FieldStore:
    """Open the field image at ``path`` and find where it sits on its plate: from its
    :data:`HCS_KEY` attribute, else (stores fused by older ZarrSmith versions) from a name
    ending in ``_<well>_field<k>``, e.g. ``expt_A1_field0.ome.zarr``."""
    from .ngff import _get_group_ome_attrs, _infer_ngff_version

    path = Path(path)
    group = zarr.open_group(str(path), mode="r")
    ome = _get_group_ome_attrs(group)
    multiscales = ome.get("multiscales")
    if not multiscales:
        if "well" in ome or "plate" in ome:
            raise ValueError(f"{path} is already an OME-Zarr {'well' if 'well' in ome else 'plate'}, not a field "
                             "image: pass the field images ZarrSmith fused.")
        raise ValueError(f"{path} is not an OME-Zarr image (no multiscales metadata).")
    identity = dict(group.attrs.get(HCS_KEY) or {})
    stem = store_stem(path)
    if not identity:
        m = _FIELD_NAME.match(stem)
        if m is None:
            raise ValueError(f"{path} does not say which well it belongs to: it has no {HCS_KEY} attribute and its "
                             "name does not end in _<well>_field<k> (e.g. expt_A1_field0.ome.zarr).")
        row, column = row_number(m["row"]), int(m["col"])
        identity = {"plate": m["stem"] or None, "well": well_name(row, column), "row": row, "column": column,
                    "field": f"{m['row'].upper()}{column}_field{m['index']}", "field_index": int(m["index"])}
        identity = {k: v for k, v in identity.items() if v is not None}
        logger.info("%s: well %s, field %d, read from its name.", path.name, identity["well"], identity["field_index"])
    if "row" not in identity or "column" not in identity:
        raise ValueError(f"{path}: its {HCS_KEY} attribute has no row and column.")
    index = identity.get("field_index")
    if index is None:
        m = re.search(r"field(\d+)$", str(identity.get("field", "")))
        index = int(m.group(1)) if m else 0
    m = _FIELD_NAME.match(stem)
    short = (m["stem"] if m else "") or stem
    plate = identity.get("plate") or short
    fmt = identity.get("plate_format")
    datasets = multiscales[0].get("datasets") or [{}]
    level0 = group.get(str(datasets[0].get("path", "0")))
    shape = tuple(int(v) for v in level0.shape) if level0 is not None else ()
    scale = next((t.get("scale") for t in datasets[0].get("coordinateTransformations", [])
                  if t.get("type") == "scale"), None) or ()
    omero = ome.get("omero") or {}
    channels = tuple(str(c.get("label", "")) for c in omero.get("channels", []))
    return FieldStore(path=path, plate=str(plate), stem=short, row=int(identity["row"]), column=int(identity["column"]),
                      index=int(index), plate_format=tuple(int(v) for v in fmt) if fmt else None,
                      zarr_format=int(group.metadata.zarr_format), ngff_version=_infer_ngff_version(group),
                      channels=channels, scale=tuple(float(v) for v in scale), shape=shape, identity=identity)


def find_field_stores(paths: Iterable[str | Path]) -> List[Path]:
    """The field images among ``paths``: each path is an image, or a folder whose
    ``*.zarr`` / ``*.ome.zarr`` entries are taken (not recursively)."""
    from .output_path import is_zarr_store

    found: List[Path] = []
    for p in paths:
        p = Path(p)
        if is_zarr_store(p):
            found.append(p)
        elif p.is_dir():
            found += sorted(c for c in p.iterdir() if c.is_dir() and c.name.lower().endswith(".zarr")
                            and is_zarr_store(c))
        else:
            raise FileNotFoundError(f"{p} is neither an OME-Zarr image nor a folder of them.")
    if not found:
        raise FileNotFoundError(f"No OME-Zarr image in {', '.join(str(p) for p in paths)}.")
    return found


# ---------------------------------------------------------------------------
# metadata
# ---------------------------------------------------------------------------

def _format(ngff_version: str):
    from .ngff import _ngff_format

    return _ngff_format(ngff_version)


def plate_shape(fields: Sequence[FieldStore]) -> Tuple[int, int]:
    """``(rows, columns)`` of the plate: its format when the fields record one (the largest,
    and never fewer than the wells used), else just enough for the wells used."""
    rows = max(f.row for f in fields)
    cols = max(f.column for f in fields)
    formats = [f.plate_format for f in fields if f.plate_format]
    if formats:
        rows = max(rows, max(r for r, _ in formats))
        cols = max(cols, max(c for _, c in formats))
    return rows, cols


def write_well_metadata(group: zarr.Group, field_paths: Sequence[str], ngff_version: str) -> None:
    """NGFF ``well`` metadata of ``group``, listing its field images."""
    from ome_zarr.writer import write_well_metadata as _write

    _write(group, [{"path": str(p)} for p in field_paths], fmt=_format(ngff_version))


def write_plate_metadata(group: zarr.Group, shape: Tuple[int, int], wells: Sequence[Tuple[int, int]],
                         field_count: int, name: str, ngff_version: str) -> None:
    """NGFF ``plate`` metadata of ``group``: every row and column of a ``shape`` plate, and the
    ``wells`` (row, column from 1) it holds, at ``<row>/<column>``."""
    from ome_zarr.writer import write_plate_metadata as _write

    n_rows, n_cols = shape
    rows = [row_name(r) for r in range(1, n_rows + 1)]
    cols = [column_name(c, n_cols) for c in range(1, n_cols + 1)]
    entries = [{"path": f"{rows[r - 1]}/{cols[c - 1]}", "rowIndex": r - 1, "columnIndex": c - 1}
               for r, c in sorted(set(wells))]
    _write(group, rows, cols, entries, fmt=_format(ngff_version), field_count=int(field_count), name=str(name))


# ---------------------------------------------------------------------------
# arranging fields into plates and wells
# ---------------------------------------------------------------------------

def _check_fields(fields: Sequence[FieldStore]) -> None:
    """Refuse fields that cannot share a plate; warn about ones viewers will show unevenly."""
    plates = sorted({f.plate for f in fields})
    if len(plates) > 1:
        raise ValueError(f"The fields come from {len(plates)} plates ({', '.join(plates)}): arrange one plate at "
                         "a time.")
    formats = {(f.zarr_format, f.ngff_version) for f in fields}
    if len(formats) > 1:
        raise ValueError("The fields mix OME-Zarr versions "
                         f"({', '.join(f'NGFF {v} (Zarr v{z})' for z, v in sorted(formats))}): one plate holds one "
                         "version. Convert them to one first (zarrsmith convert -zf).")
    seen: Dict[Tuple[int, int, int], Path] = {}
    for f in fields:
        key = (f.row, f.column, f.index)
        if key in seen:
            raise ValueError(f"{seen[key].name} and {f.path.name} are both field {f.index} of well "
                             f"{well_name(f.row, f.column)}.")
        seen[key] = f.path
    if len({f.channels for f in fields}) > 1:
        logger.warning("The fields do not all have the same channels: viewers show a plate with the channels of "
                       "its first field.")
    if len({f.scale for f in fields}) > 1:
        logger.warning("The fields do not all have the same pixel size: viewers place a plate's fields side by "
                       "side as if they had.")


def _warn_uneven_shapes(by_well: Dict[Tuple[int, int], List["FieldStore"]], layout: str) -> None:
    """Warn when viewers that tile fields side by side will not open the result: napari-ome-zarr
    (and ome-zarr-py) show a plate from the first field of every well, and ome-zarr-py a well
    from all its fields, and both need those fields to have one shape."""
    def sizes(fields):
        return ", ".join(sorted({"x".join(map(str, f.shape)) for f in fields}))

    uneven = [well_name(*w) for w, fs in by_well.items() if len({f.shape for f in fs}) > 1]
    if uneven:
        logger.warning("The fields of well(s) %s differ in size: ome-zarr-py (and so napari-ome-zarr) cannot show "
                       "such a well as one image; each field image still opens on its own.", ", ".join(uneven))
    firsts = [fs[0] for fs in by_well.values()]
    if layout == "plate" and len({f.shape for f in firsts}) > 1:
        logger.warning("The first fields of the wells differ in size (%s): napari-ome-zarr cannot show this plate. "
                       "Each well's fields still open on their own (e.g. expt.ome.zarr/A/01/0).", sizes(firsts))


def _place(src: Path, dst: Path, move: bool) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if move:
        shutil.move(str(src), str(dst))
    else:
        shutil.copytree(src, dst)


def _record(path: Path, layout: str, fields: Sequence[FieldStore], move: bool) -> None:
    from .provenance import append_step, data_reference, now, software

    append_step(path, {
        "name": "Arrange fields into an OME-Zarr plate" if layout == "plate" else "Arrange fields into an OME-Zarr well",
        "category": "Layout",
        "software": software("zarrsmith.utils.hcs.arrange_fields"),
        "parameters": {"layout": layout, "move": bool(move), "fields": len(fields)},
        "inputs": [data_reference(f.path, "field") for f in fields],
        "ended": now(),
    })


def arrange_fields(inputs: Iterable[str | Path], output: str | Path, layout: str = "plate", *, move: bool = False,
                   overwrite: bool = False, name: Optional[str] = None) -> List[Path]:
    """Arrange field images fused by ZarrSmith into an OME-Zarr plate, or one OME-Zarr well per store.

    Parameters
    ----------
    inputs
        Field images, or folders of them (see :func:`find_field_stores`). Each says where it sits
        on its plate (see :func:`read_field_store`). They must come from one plate and share one
        OME-Zarr version.
    output
        ``layout="plate"``: the plate store (``expt.ome.zarr``). ``layout="well"``: the folder the
        well stores are written to, as ``<name>_<row><column>.ome.zarr`` (``expt_A01.ome.zarr``).
    layout
        ``"plate"`` or ``"well"`` (see the module docstring).
    move
        Move the field images instead of copying them: instant on one filesystem, but the field
        stores are then gone from where they were. Their ``.transforms.json`` files stay there.
    overwrite
        Replace outputs that exist.
    name
        Name of the plate, in its metadata and the well store names. Default: in the metadata, the
        plate the fields record (Opera: the Harmony export folder); for the well stores, the name
        the fields were fused under (``expt_A1_field0.ome.zarr`` -> ``expt_A01.ome.zarr``).

    Returns the stores written: the plate, or one per well.
    """
    from .output_path import output_refusal

    if layout not in LAYOUTS:
        raise ValueError(f"layout must be one of {', '.join(LAYOUTS)}, not {layout!r}.")
    inputs = [Path(p) for p in inputs]
    fields = [read_field_store(p) for p in find_field_stores(inputs)]
    _check_fields(fields)
    plate = name or fields[0].plate
    stems = {f.stem for f in fields}
    stem = name or (stems.pop() if len(stems) == 1 else plate)
    shape = plate_shape(fields)
    version = fields[0].ngff_version
    zarr_format = fields[0].zarr_format
    by_well: Dict[Tuple[int, int], List[FieldStore]] = {}
    for f in sorted(fields, key=lambda f: (f.row, f.column, f.index)):
        by_well.setdefault(f.well, []).append(f)
    _warn_uneven_shapes(by_well, layout)

    def well_folder(row: int, column: int) -> str:
        return f"{row_name(row)}/{column_name(column, shape[1])}"

    output = Path(output)
    sources = [f.path for f in fields]
    if layout == "plate":
        targets = {output: list(by_well)}
    else:
        targets = {output / f"{stem}_{well_folder(*w).replace('/', '')}.ome.zarr": [w] for w in by_well}
    for target in targets:
        refusal = output_refusal(target, overwrite=overwrite, sources=sources, hint="pass --overwrite")
        if refusal is not None:
            raise FileExistsError(refusal)

    written: List[Path] = []
    moved: List[Tuple[Path, Path]] = []
    try:
        for target, wells in targets.items():
            if target.exists():
                shutil.rmtree(target)
            root = zarr.open_group(str(target), mode="w", zarr_format=zarr_format)
            written.append(target)
            for w in wells:
                folder = well_folder(*w) if layout == "plate" else ""
                group = root.require_group(folder) if folder else root
                if folder:
                    root.require_group(folder.split("/")[0])
                for f in by_well[w]:
                    dst = target / folder / str(f.index)
                    _place(f.path, dst, move)
                    if move:
                        moved.append((f.path, dst))
                write_well_metadata(group, [str(f.index) for f in by_well[w]], version)
                group.attrs[HCS_KEY] = {"plate": plate, "well": well_name(*w), "row": w[0], "column": w[1],
                                        "plate_format": list(shape)}
            if layout == "plate":
                write_plate_metadata(root, shape, wells, max(len(by_well[w]) for w in wells), plate, version)
                root.attrs[HCS_KEY] = {"plate": plate, "plate_format": list(shape)}
            _record(target, layout, [f for w in wells for f in by_well[w]], move)
    except BaseException:
        for src, dst in reversed(moved):  # put moved fields back before removing the partial outputs
            if dst.exists() and not src.exists():
                shutil.move(str(dst), str(src))
        for target in written:
            shutil.rmtree(target, ignore_errors=True)
        raise
    logger.info("%s %d field(s) of %d well(s) into %s.", "Moved" if move else "Copied", len(fields), len(by_well),
                written[0] if layout == "plate" else f"{len(written)} well stores in {output}")
    return written
