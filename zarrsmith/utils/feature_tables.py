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

from .output_path import store_stem

#: Guessed label column of a table.
LABEL_COLUMNS = ("label", "label_id", "labels", "id", "object_id", "cell_id")
#: Columns with the time point of an object.
TIME_COLUMNS = ("frame", "t", "timepoint", "time")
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


def is_number_column(values) -> bool:
    """Whether a column of a table holds numbers (not categories or booleans)."""
    types = pd.api.types
    return (types.is_numeric_dtype(values) and not types.is_bool_dtype(values)
            and not isinstance(values.dtype, pd.CategoricalDtype))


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


def match_images(table_paths):
    """``{table: (intensity OME-Zarr or None, labels OME-Zarr or None)}`` for tables of one image each, found
    beside them (:func:`zarrsmith.utils.hcs.collect_stores`: label stores by their metadata, each belonging to
    the image it is named after). A table's image is the one it is named after (``B3_F1.ome.zarr`` for
    ``B3_F1_features.csv``: the longest such name), or the only image of a folder holding only this table.
    Its labels: the only label store of the image, or of several the one the table is named after; None:
    the labels inside the image."""
    from .hcs import collect_stores

    folders = {}
    for path in map(Path, table_paths):
        folders.setdefault(path.parent, []).append(path)
    matches = {}
    for folder, tables in folders.items():
        try:
            images, labels = collect_stores([folder])
        except FileNotFoundError:  # no folder, or no store in it
            images, labels = [], {}
        for table in tables:
            named = [s for s in images if _starts_with(table.stem, store_stem(s))]
            image = max(named, key=lambda s: len(store_stem(s)), default=None)
            if image is None and len(images) == 1 and len(tables) == 1:
                image = images[0]
            own = list(labels.get(image, {}).values())
            if len(own) > 1:
                own = [s for s in own if _starts_with(table.stem, store_stem(s))]
            matches[table] = (image, own[0] if len(own) == 1 else None)
    return matches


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
            for column in PATH_COLUMNS:  # absolute, as those found
                table[column] = ["" if (p := resolve_path(v, path.parent)) is None else p.as_posix()
                                 for v in table[column]]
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
