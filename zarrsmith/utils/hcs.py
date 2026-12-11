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

Label images are found in both places they are kept: inside an image (``<image>/labels/<name>``,
as many tools write them) and in their own store named after the image
(``expt_A1_field0_labels.ome.zarr``: suffix ``labels``), as ZarrSmith pipelines write them so an
image is never edited in place. The same naming holds for wells and plates
(``expt_A01_labels.ome.zarr``, ``expt_labels.ome.zarr``), whose fields match the image's.
"""

from __future__ import annotations

import logging
import re
import shutil
from dataclasses import dataclass, field as dataclass_field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import zarr

from .output_path import store_stem

logger = logging.getLogger(__name__)

#: Root attribute of a field image: where it sits on its plate (see the module docstring).
HCS_KEY = "zarrsmith_hcs"

#: Layouts :func:`arrange_fields` writes.
LAYOUTS = ("plate", "well")
#: Where :func:`arrange_fields` puts label images kept in their own stores: in parallel stores
#: (``expt_labels.ome.zarr``) or inside the field images (``expt.ome.zarr/A/01/0/labels/labels``).
LABEL_MODES = ("separate", "nested")

#: A well name: row letters and column number (``A1``, ``A01``, ``AF48``).
_WELL = r"(?P<row>[A-Za-z]+)(?P<col>\d+)"
#: ``..._A1_field0`` at the end of a store name (stores fused before :data:`HCS_KEY` existed).
_FIELD_NAME = re.compile(rf"^(?P<stem>.*?)_?{_WELL}_field(?P<index>\d+)$")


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


def parse_well(name: str, *, at_end: bool = False) -> Optional[Tuple[int, int]]:
    """``(row, column)``, from 1, of a well name: ``"C9"`` -> ``(3, 9)``, ``"AA01"`` -> ``(27, 1)``;
    ``None`` if ``name`` is not one. With ``at_end``, the well that ends ``name``
    (``"expt_A01"`` -> ``(1, 1)``)."""
    m = re.search(rf"(?:^|[^A-Za-z]){_WELL}$", name) if at_end else re.fullmatch(_WELL, name)
    return (row_number(m["row"]), int(m["col"])) if m else None


def refuse_duplicate_fields(fields: Iterable[Any]) -> None:
    """Refuse two fields (with ``row``, ``column``, ``index`` and ``path``) at one place on the plate."""
    seen: Dict[Tuple[int, int, int], Any] = {}
    for f in fields:
        key = (f.row, f.column, f.index)
        if key in seen:
            raise ValueError(f"{seen[key]} and {f.path} are both field {f.index} of well {well_name(f.row, f.column)}.")
        seen[key] = f.path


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
    identity: Dict[str, Any]
    image: Any  # its geometry and channels (:class:`~zarrsmith.utils.screen.ScreenField`)
    labels: Dict[str, Path] = dataclass_field(default_factory=dict)  # its label stores, by suffix

    @property
    def well(self) -> Tuple[int, int]:
        return self.row, self.column

    @property
    def channels(self) -> Tuple[str, ...]:
        return tuple(self.image.channels)

    @property
    def scale(self) -> Tuple[float, ...]:
        return self.image.scales[0]

    @property
    def shape(self) -> Tuple[int, ...]:
        """Of the full-resolution level."""
        return self.image.shapes[0]


def read_field_store(path: str | Path) -> FieldStore:
    """Open the field image at ``path`` and find where it sits on its plate: from its
    :data:`HCS_KEY` attribute, else (stores fused by older ZarrSmith versions) from a name
    ending in ``_<well>_field<k>``, e.g. ``expt_A1_field0.ome.zarr``."""
    from .ngff import _get_group_ome_attrs, _infer_ngff_version
    from .screen import read_field

    path = Path(path)
    group = zarr.open_group(str(path), mode="r")
    ome = _get_group_ome_attrs(group)
    if "multiscales" not in ome and ("well" in ome or "plate" in ome):
        raise ValueError(f"{path} is already an OME-Zarr {'well' if 'well' in ome else 'plate'}, not a field "
                         "image: pass the field images ZarrSmith fused.")
    identity = dict(group.attrs.get(HCS_KEY) or {})
    stem = store_stem(path)
    named = _FIELD_NAME.match(stem)
    if not identity:
        if named is None:
            raise ValueError(f"{path} does not say which well it belongs to: it has no {HCS_KEY} attribute and its "
                             "name does not end in _<well>_field<k> (e.g. expt_A1_field0.ome.zarr).")
        row, column = row_number(named["row"]), int(named["col"])
        identity = {"well": well_name(row, column), "row": row, "column": column,
                    "field": f"{well_name(row, column)}_field{named['index']}", "field_index": int(named["index"])}
        logger.info("%s: well %s, field %d, read from its name.", path.name, identity["well"], identity["field_index"])
    if "row" not in identity or "column" not in identity:
        raise ValueError(f"{path}: its {HCS_KEY} attribute has no row and column.")
    row, column, index = int(identity["row"]), int(identity["column"]), int(identity.get("field_index", 0))
    short = (named["stem"] if named else "") or stem
    fmt = identity.get("plate_format")
    return FieldStore(path=path, plate=str(identity.get("plate") or short), stem=short, row=row, column=column,
                      index=index, plate_format=tuple(int(v) for v in fmt) if fmt else None,
                      zarr_format=int(group.metadata.zarr_format), ngff_version=_infer_ngff_version(group),
                      identity=identity, image=read_field(str(path), row, column, index, group))


# ---------------------------------------------------------------------------
# label images: inside the image (``<image>/labels/<name>``) or in their own store
# ---------------------------------------------------------------------------

def _ome_of(group: zarr.Group) -> Dict[str, Any]:
    from .ngff import _get_group_ome_attrs

    return _get_group_ome_attrs(group)


def first_image(group: zarr.Group) -> Optional[zarr.Group]:
    """The first image of a plate (its first well's first field), of a well, or the image itself."""
    ome = _ome_of(group)
    try:
        if "plate" in ome:
            group = group[str(ome["plate"]["wells"][0]["path"])]
            ome = _ome_of(group)
        if "well" in ome:
            return group[str(ome["well"]["images"][0]["path"])]
    except (KeyError, IndexError):
        return None
    return group if "multiscales" in ome else None


def is_label_store(path: str | Path) -> bool:
    """Whether the store at ``path`` (local or remote) holds label images (an image, or the fields of a
    well or plate)."""
    from .ngff import _infer_data_type_from_group
    from .remote import is_remote, remote_store

    try:
        image = first_image(zarr.open_group(remote_store(str(path)) if is_remote(path) else str(path), mode="r"))
    except Exception:  # not a Zarr group: not labels (and refused later as an image)
        return False
    return image is not None and _infer_data_type_from_group(image) == "label"


def nested_label_names(image: zarr.Group) -> List[str]:
    """Names of the label images inside an image (``<image>/labels/<name>``): those its ``labels``
    metadata names, in that order, then any other group the store lists, sorted (a store's listing
    order depends on its filesystem; a store that cannot list shows the named ones only)."""
    from .remote import group_names

    if "labels" not in image:
        return []
    group = image["labels"]
    named = [n for n in (_ome_of(group).get("labels") or []) if isinstance(n, str) and n in group]
    return named + sorted(n for n in group_names(group) if n not in named)


def match_label_stores(images: Sequence[Path], labels: Sequence[Path]) -> Tuple[Dict[Path, Dict[str, Path]], List[Path]]:
    """Each label store matched to its image, by name: ``<image>_<suffix>.ome.zarr`` holds labels of
    ``<image>.ome.zarr`` (the longest image name that fits); ``({image: {suffix: label store}}, unmatched)``."""
    by_stem = {store_stem(p): p for p in images}
    matched: Dict[Path, Dict[str, Path]] = {p: {} for p in images}
    unmatched: List[Path] = []
    for label in labels:
        stem, cut = store_stem(label), None
        i = len(stem)
        while cut is None and (i := stem.rfind("_", 0, i)) > 0:
            if stem[:i] in by_stem and stem[i + 1:]:
                cut = i
        if cut is None:
            unmatched.append(label)
        else:
            matched[by_stem[stem[:cut]]][stem[cut + 1:]] = label
    return matched, unmatched


def collect_stores(paths: Iterable[str | Path]) -> Tuple[List[Path], Dict[Path, Dict[str, Path]]]:
    """The image stores among ``paths``, and the label stores of each by suffix.

    Each path is a store, or a folder whose ``*.zarr`` / ``*.ome.zarr`` entries are taken (not
    recursively). Label stores are those whose (first) image is label data; each belongs to the image
    it is named after (see :func:`match_label_stores`). A store given on its own also brings the
    label stores next to it. Label stores that match no image are left out, with a warning.
    """
    from .output_path import has_zarr_name, is_zarr_store

    paths = [Path(p) for p in paths]
    given: List[Path] = []
    alone: List[Path] = []
    for p in paths:
        if is_zarr_store(p):
            given.append(p)
            alone.append(p)
        elif p.is_dir():
            given += sorted(c for c in p.iterdir() if c.is_dir() and has_zarr_name(c) and is_zarr_store(c))
        else:
            raise FileNotFoundError(f"{p} is neither an OME-Zarr store nor a folder of them.")
    if not given:
        raise FileNotFoundError(f"No OME-Zarr store in {', '.join(str(p) for p in paths)}.")
    images = [p for p in given if not is_label_store(p)]
    labels = [p for p in given if p not in images]
    prefixes = tuple(f"{store_stem(p)}_" for p in alone if p in images)
    for parent in sorted({p.parent for p in alone}) if prefixes else ():
        for c in sorted(parent.iterdir()):
            if (c not in given and store_stem(c).startswith(prefixes) and has_zarr_name(c) and is_zarr_store(c)
                    and is_label_store(c)):
                labels.append(c)
    matched, unmatched = match_label_stores(images, labels)
    if unmatched:
        logger.warning("Label store(s) %s match no image (<image>_<suffix>.ome.zarr): left out.",
                       ", ".join(p.name for p in unmatched))
    return images, matched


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
    refuse_duplicate_fields(fields)
    zarr_format = fields[0].zarr_format
    other = [p.name for f in fields for p in f.labels.values()
             if zarr.open_group(str(p), mode="r").metadata.zarr_format != zarr_format]
    if other:
        raise ValueError(f"Label store(s) {', '.join(other)} are not Zarr v{zarr_format} like the fields: one plate "
                         "holds one version. Convert them first (zarrsmith convert -zf).")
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


def _nest_label(image: zarr.Group, name: str, ngff_version: str) -> None:
    """Register ``<image>/labels/<name>`` (copied there from its own store) in the image's ``labels``, with
    its ``image-label`` pointing back to the image (``source: ../../``)."""
    from .ngff import _register_label_on_labels_group

    _register_label_on_labels_group(image, name, ngff_version)
    label = image["labels"][name]
    attrs = label.attrs.asdict()
    holder = dict(attrs["ome"]) if isinstance(attrs.get("ome"), dict) else attrs
    entry = dict(holder.get("image-label") or {"version": ngff_version})
    entry["source"] = {"image": "../../"}
    if isinstance(attrs.get("ome"), dict):
        holder["image-label"] = entry
        label.attrs["ome"] = holder
    else:
        label.attrs["image-label"] = entry


def _record(path: Path, layout: str, sources: Sequence[Path], move: bool, labels: Optional[str]) -> None:
    from .provenance import append_step, data_reference, now, software

    what = "plate" if layout == "plate" else "well"
    append_step(path, {
        "name": f"Arrange {'labels' if labels else 'fields'} into an OME-Zarr {what}",
        "category": "Layout",
        "software": software("zarrsmith.utils.hcs.arrange_fields"),
        "parameters": {"layout": layout, "move": bool(move), "fields": len(sources),
                       **({"labels": labels} if labels else {})},
        "inputs": [data_reference(p, "labels" if labels else "field") for p in sources],
        "ended": now(),
    })


def arrange_fields(inputs: Iterable[str | Path], output: str | Path, layout: str = "plate", *,
                   labels: str = "separate", move: bool = False, overwrite: bool = False,
                   name: Optional[str] = None) -> List[Path]:
    """Arrange field images fused by ZarrSmith into an OME-Zarr plate, or one OME-Zarr well per store.

    Parameters
    ----------
    inputs
        Field images, or folders of them (see :func:`collect_stores`). Each says where it sits on
        its plate (see :func:`read_field_store`). They must come from one plate and share one
        OME-Zarr version. Label stores named after a field (``expt_A1_field0_labels.ome.zarr``)
        go with it; labels inside a field (``<field>/labels/``) are copied with it.
    output
        ``layout="plate"``: the plate store (``expt.ome.zarr``). ``layout="well"``: the folder the
        well stores are written to, as ``<name>_<row><column>.ome.zarr`` (``expt_A01.ome.zarr``).
    layout
        ``"plate"`` or ``"well"`` (see the module docstring).
    labels
        Where label stores go. ``"separate"``: into parallel stores of the same layout, one per
        suffix (``expt_labels.ome.zarr/A/01/0``, or ``expt_A01_labels.ome.zarr/0``).
        ``"nested"``: inside their field (``expt.ome.zarr/A/01/0/labels/labels``), as other tools
        expect. Either way the label stores themselves are left as they are (unless ``move``).
    move
        Move the field images (and label stores) instead of copying them: instant on one
        filesystem, but they are then gone from where they were. ``.transforms.json`` files stay.
    overwrite
        Replace outputs that exist.
    name
        Name of the plate, in its metadata and the well store names. Default: in the metadata, the
        plate the fields record (Opera: the Harmony export folder); for the well stores, the name
        the fields were fused under (``expt_A1_field0.ome.zarr`` -> ``expt_A01.ome.zarr``).

    Returns the stores written: the plate (then its label plates), or the well stores (then their
    label stores).
    """
    from .output_path import output_refusal

    if layout not in LAYOUTS:
        raise ValueError(f"layout must be one of {', '.join(LAYOUTS)}, not {layout!r}.")
    if labels not in LABEL_MODES:
        raise ValueError(f"labels must be one of {', '.join(LABEL_MODES)}, not {labels!r}.")
    images, separate = collect_stores(inputs)
    fields = [read_field_store(p) for p in images]
    for f in fields:
        f.labels = separate.get(f.path, {})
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
    if labels == "nested":
        for f in fields:
            clash = sorted(set(f.labels) & set(nested_label_names(f.image._group)))
            if clash:
                raise ValueError(f"{f.path.name} already holds labels named {', '.join(clash)}: they cannot be nested "
                                 "next to them. Use --labels separate.")

    def well_folder(row: int, column: int) -> str:
        return f"{row_name(row)}/{column_name(column, shape[1])}"

    output = Path(output)
    out_stem = store_stem(output)
    out_suffix = output.name[len(out_stem):] or ".ome.zarr"

    def members(w, suffix):
        return [f for f in by_well[w] if suffix is None or suffix in f.labels]

    def targets(suffix):
        wells = [w for w in by_well if members(w, suffix)]
        tail = "" if suffix is None else f"_{suffix}"
        if layout == "plate":
            return [(output.with_name(f"{out_stem}{tail}{out_suffix}"), suffix, wells)] if wells else []
        return [(output / f"{stem}_{well_folder(*w).replace('/', '')}{tail}.ome.zarr", suffix, [w]) for w in wells]

    plan = targets(None)
    if labels == "separate":
        for suffix in sorted({s for f in fields for s in f.labels}):
            plan += targets(suffix)
    sources = [f.path for f in fields] + [p for f in fields for p in f.labels.values()]
    for target, _, _ in plan:
        refusal = output_refusal(target, overwrite=overwrite, sources=sources, hint="pass --overwrite")
        if refusal is not None:
            raise FileExistsError(refusal)

    written: List[Path] = []
    moved: List[Tuple[Path, Path]] = []

    def place(src: Path, dst: Path) -> None:
        _place(src, dst, move)
        if move:
            moved.append((src, dst))

    try:
        for target, suffix, wells in plan:
            if target.exists():
                shutil.rmtree(target)
            root = zarr.open_group(str(target), mode="w", zarr_format=zarr_format)
            written.append(target)
            record = {"plate": plate, **({"labels": suffix} if suffix else {})}
            placed: List[Path] = []
            for w in wells:
                folder = well_folder(*w) if layout == "plate" else ""
                if folder:
                    root.require_group(folder.split("/")[0])
                group = root.require_group(folder) if folder else root
                for f in members(w, suffix):
                    dst = target / folder / str(f.index)
                    src = f.path if suffix is None else f.labels[suffix]
                    place(src, dst)
                    placed.append(src)
                    if suffix is None and labels == "nested" and f.labels:
                        image = zarr.open_group(str(dst), mode="r+")
                        for label_name, label_src in sorted(f.labels.items()):
                            place(label_src, dst / "labels" / label_name)
                            placed.append(label_src)
                            _nest_label(image, label_name, version)
                write_well_metadata(group, [str(f.index) for f in members(w, suffix)], version)
                group.attrs[HCS_KEY] = {**record, "well": well_name(*w), "row": w[0], "column": w[1],
                                        "plate_format": list(shape)}
            if layout == "plate":
                write_plate_metadata(root, shape, wells, max(len(members(w, suffix)) for w in wells),
                                     plate if suffix is None else f"{plate} {suffix}", version)
                root.attrs[HCS_KEY] = {**record, "plate_format": list(shape)}
            _record(target, layout, placed, move, suffix)
    except BaseException:
        for src, dst in reversed(moved):  # put moved stores back before removing the partial outputs
            if dst.exists() and not src.exists():
                shutil.move(str(dst), str(src))
        for target in written:
            shutil.rmtree(target, ignore_errors=True)
        raise
    n_labels = sum(len(f.labels) for f in fields)
    logger.info("%s %d field(s) of %d well(s)%s into %s.", "Moved" if move else "Copied", len(fields), len(by_well),
                f" and {n_labels} label store(s) ({labels})" if n_labels else "",
                written[0] if layout == "plate" else f"{len(written)} well stores in {output}")
    return written
