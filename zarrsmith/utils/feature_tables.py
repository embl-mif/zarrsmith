"""Features tables (one row per object): reading them, and assembling several into one.

A table from several images has the columns ``image_path`` and ``labels_path``: the intensity and labels
OME-Zarr of the image of every row, relative to the folder of the table (or absolute). Tables of one image
each (e.g. from ``zarrsmith measure``) are put together into such a table by :func:`assemble_tables`, which
finds the OME-Zarr of every table beside it (:func:`match_images`).
"""
from __future__ import annotations

import glob
from pathlib import Path

import pandas as pd

from .output_path import is_zarr_store, store_stem

#: Suffixes of a features table.
TABLE_SUFFIXES = (".csv", ".tsv", ".txt")
#: Columns of a table from several images: the intensity and labels OME-Zarr of every row,
#: relative to the folder of the table (or absolute).
IMAGE_PATH, LABELS_PATH = "image_path", "labels_path"
PATH_COLUMNS = (IMAGE_PATH, LABELS_PATH)
#: Column of an assembled table: the table every row comes from.
SOURCE_TABLE = "source_table"
#: Characters that make a path a glob pattern.
GLOB_CHARS = set("*?[")


def read_table(path, **kwargs):
    """CSV / TSV, the separator guessed from the header."""
    with open(path, newline="") as f:
        header = f.readline()
    return pd.read_csv(path, sep=max([",", ";", "\t"], key=header.count), **kwargs)


def has_path_columns(columns):
    """True for a table from several images (it has the image_path and labels_path columns)."""
    return all(c in columns for c in PATH_COLUMNS)


def path_text(value):
    """A path of the table as text: '' when empty, '\\' read as '/' (a table written on Windows)."""
    return "" if pd.isna(value) else str(value).strip().strip('"').replace("\\", "/")


def resolve_path(value, folder):
    """A path of the table, relative to ``folder`` (the folder of the table) unless absolute; None if empty."""
    text = path_text(value)
    if not text:
        return None
    path = Path(text).expanduser()
    return path if path.is_absolute() else Path(folder) / path


def is_labels_name(name) -> bool:
    """Whether a store is a label image, by its name (it has "label" in it)."""
    return "label" in Path(str(name).rstrip("/\\")).name.lower()


def expand_tables(patterns, skip_suffix=None):
    """The tables named by ``patterns`` (files, or glob patterns: ``**`` is any depth), each once, in order.
    Tables whose name ends in ``<skip_suffix>.csv`` (outputs of an earlier run) are left out."""
    files = []
    for pattern in patterns:
        pattern = str(pattern)
        files += [Path(p) for p in sorted(glob.glob(pattern, recursive=True))] if GLOB_CHARS & set(pattern) \
            else [Path(pattern)]
    seen, tables = set(), []
    for path in files:
        key = path.resolve()
        if key in seen or (skip_suffix and path.name.lower().endswith(f"{skip_suffix}.csv".lower())):
            continue
        seen.add(key)
        tables.append(path)
    return tables


def _starts_with(name, prefix):
    """Whether ``name`` is ``prefix``, or starts with it followed by a separator (B3_F1_x: B3_F1, not B3_F)."""
    name, prefix = name.lower(), prefix.lower()
    return name == prefix or (name.startswith(prefix) and not name[len(prefix)].isalnum())


def stores_beside(folder):
    """The OME-Zarr stores of ``folder``: (intensity images, label images), the labels by their name."""
    stores = sorted(p for p in Path(folder).iterdir() if p.name.lower().endswith(".zarr") and is_zarr_store(p))
    return [p for p in stores if not is_labels_name(p)], [p for p in stores if is_labels_name(p)]


def _named_after(name, stores):
    """The store whose name ``name`` starts with (the longest such name), else None."""
    found = [s for s in stores if _starts_with(name, store_stem(s))]
    return max(found, key=lambda s: len(store_stem(s)), default=None)


def _labels_of(image, table_name, images, labels):
    """The label image of ``image`` among ``labels``: named after the image (``<image>_labels``, ...; with
    several, the one the table is named after), or the only one beside the only image. None: the labels are
    inside the image (``<image>/labels/``), or can't be told."""
    own = [s for s in labels if _starts_with(store_stem(s), store_stem(image))]
    if len(own) > 1:
        own = [s for s in own if _starts_with(table_name, store_stem(s))]
    if len(own) == 1:
        return own[0]
    if not own and len(labels) == 1 and len(images) == 1 and not (image / "labels").is_dir():
        return labels[0]
    return None


def match_images(table_paths):
    """``{table: (intensity OME-Zarr or None, labels OME-Zarr or None)}`` for tables of one image each, found
    beside them: the image the table is named after (``B3_F1.ome.zarr`` for ``B3_F1_features.csv``), or the
    only image of a folder holding only this table; its labels by :func:`_labels_of` (None: inside it)."""
    folders = {}
    for path in map(Path, table_paths):
        folders.setdefault(path.parent, []).append(path)
    matches = {}
    for folder, tables in folders.items():
        images, labels = stores_beside(folder) if folder.is_dir() else ([], [])
        for table in tables:
            image = _named_after(table.stem, images)
            if image is None and len(images) == 1 and len(tables) == 1:
                image = images[0]
            matches[table] = (image, None if image is None else _labels_of(image, table.stem, images, labels))
    return matches


def _absolute(value, folder):
    path = resolve_path(value, folder)
    return "" if path is None else path.as_posix()


def assemble_tables(table_paths, notes=None):
    """One table from several, as one table from several images: the rows of every table, in order, with
    the ``image_path`` and ``labels_path`` of their image (absolute; ``labels_path`` empty: the labels inside
    the image) and their ``source_table``. A table with these columns keeps them; for the others the images
    are found beside them (:func:`match_images`). What was found is appended to ``notes``."""
    notes = [] if notes is None else notes
    tables = {Path(p): read_table(p) for p in table_paths}
    matches = match_images([p for p, t in tables.items() if not has_path_columns(t.columns)])
    frames = []
    for path, table in tables.items():
        table = table.copy()
        if has_path_columns(table.columns):
            for column in PATH_COLUMNS:
                table[column] = [_absolute(v, path.parent) for v in table[column]]
        else:
            image, labels = matches[path]
            if image is None:  # listed with the image it would be, not found
                notes.append(f"{path.name}: no OME-Zarr named after it beside it")
                image = path.parent / f"{path.stem}.ome.zarr"
            else:
                notes.append(f"{path.name}: {image.name}, " + (f"labels {labels.name}" if labels else
                                                               "the labels inside it"))
            table[IMAGE_PATH] = image.as_posix()
            table[LABELS_PATH] = "" if labels is None else labels.as_posix()
        table[SOURCE_TABLE] = path.as_posix()
        frames.append(table)
    return pd.concat(frames, ignore_index=True, sort=False)
