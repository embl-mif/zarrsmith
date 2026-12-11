"""PCA + UMAP of the objects of a features table: ``zarrsmith embed`` and the Embed section of the Objects Explorer.

1. **Features**, chosen by name; by default (:func:`is_default_feature`) the shape (area, solidity, extent,
   bg_area, and for 2D tables perimeter, eccentricity, axis lengths, form factor) and per channel the mean,
   std, cv, p25, p75, sbr and snr intensity, plus the derived ``bgsub_mean_intensity_<channel>`` (mean -
   bg_median). Positions, ids, paths and the outputs of an earlier run are never features.
2. **Objects left out**: a non-finite feature, area below ``min_area``, area above its ``max_area_quantile``,
   fewer than ``min_z_slices`` (3D tables with ``bbox-*`` columns).
3. **Scaling**: signed log1p of the skewed features (:func:`is_log_feature`), robust scaling (median / IQR),
   clipped to +/- ``clip``.
4. **PCA** (the components explaining ``pca_variance``, or ``pca_components``, or none), then **UMAP** on
   its scores.
5. **The columns added**: ``umap_included`` (True for the objects embedded), ``PC1..PCk`` and
   ``UMAP1..UMAPn`` (NaN for the objects left out).

Needs scikit-learn and umap-learn, imported when an embedding is made (they come with ``zarrsmith[napari]``).
"""
from __future__ import annotations

import fnmatch
import json
import re
import time
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

import numpy as np
import pandas as pd

#: Shape features embedded by default, and those of them (and other sizes) taken as log.
SHAPE_FEATURES = ("area", "solidity", "extent", "bg_area", "perimeter", "eccentricity", "major_axis_length",
                  "minor_axis_length", "form_factor")
LOG_SHAPE = frozenset({"area", "bg_area", "volume", "perimeter", "major_axis_length", "minor_axis_length"})
#: Per channel ``<statistic>_intensity_<channel>``: embedded by default, and taken as log.
DEFAULT_INTENSITY = re.compile(r"^(mean|std|cv|p25|p75|sbr|snr)_intensity_")
LOG_INTENSITY = re.compile(r"^(mean|std|p25|p75|median|min|max|bg_median)_intensity_")
#: Derived feature: ``bgsub_mean_intensity_<channel>`` = ``mean_intensity_<ch>`` - ``bg_median_intensity_<ch>``.
BGSUB = "bgsub_"
#: Columns added: the objects embedded, the PCA scores and the UMAP coordinates.
INCLUDED, PC, UMAP = "umap_included", "PC", "UMAP"
OUTPUT_COLUMN = re.compile(rf"^({INCLUDED}|{PC}\d+|{UMAP}\d+)$")
#: Columns that are never features: ids, positions, time, paths, the filter's kept and earlier outputs.
NOT_FEATURES = re.compile(
    r"^(index|index \(table\)|label|label_id|labels|id|object_id|cell_id|original_label|dataset_id|frame|t|"
    r"timepoint|time|image_index|image_path|labels_path|source_table|kept)$|centroid|^bbox|"
    rf"^({INCLUDED}|{PC}\d+|{UMAP}\d+)$", re.IGNORECASE)


@dataclass
class EmbedSettings:
    """What leaves objects out and how they are embedded: the options of ``zarrsmith embed``, same names."""

    min_area: float = 100.0
    max_area_quantile: float = 0.995
    min_z_slices: int = 3
    clip: float = 10.0
    pca: bool = True
    pca_variance: float = 0.99
    pca_components: int | None = None  # instead of pca_variance
    n_neighbors: int = 15
    min_dist: float = 0.01
    spread: float = 2.0
    n_components: int = 2
    metric: str = "euclidean"
    n_epochs: int | None = None
    learning_rate: float = 1.0
    init: str = "spectral"
    densmap: bool = False
    random_state: int | None = None
    n_jobs: int = -1
    low_memory: bool = True

    @classmethod
    def from_options(cls, options):
        """The settings from an object with them as attributes (the parsed command line)."""
        return cls(**{f.name: getattr(options, f.name) for f in fields(cls)})

    def command_options(self):
        """The options of ``zarrsmith embed`` that differ from the defaults, as a list of words."""
        default, words = EmbedSettings(), []
        for f in fields(self):
            value = getattr(self, f.name)
            if value == getattr(default, f.name) or (f.name == "pca_variance" and not self.pca):
                continue
            if isinstance(value, bool):
                words.append(f"--{f.name}" if value else f"--no_{f.name}")
            elif value is not None:
                words += [f"--{f.name}", f"{value:g}" if isinstance(value, float) else str(value)]
        return words


# ---------------------------------------------------------------------------
# features
# ---------------------------------------------------------------------------

def is_number_column(values) -> bool:
    """Whether a column of a table holds numbers (not categories or booleans)."""
    types = pd.api.types
    return (types.is_numeric_dtype(values) and not types.is_bool_dtype(values)
            and not isinstance(values.dtype, pd.CategoricalDtype))


def derived_features(columns):
    """``{bgsub_mean_intensity_<channel>: (mean column, bg_median column)}`` of the channels that have both."""
    columns = set(map(str, columns))
    out = {}
    for column in sorted(columns):
        if column.startswith("mean_intensity_"):
            channel = column[len("mean_intensity_"):]
            if f"bg_median_intensity_{channel}" in columns:
                out[f"{BGSUB}{column}"] = (column, f"bg_median_intensity_{channel}")
    return out


def candidate_features(table, skip=()):
    """The features that can be embedded, in the order of the table: its numeric columns that are not ids,
    positions, paths or outputs (:data:`NOT_FEATURES`) or in ``skip``, each derived one after its mean."""
    derived = {mean: name for name, (mean, _) in derived_features(table.columns).items()}
    out = []
    for column in table.columns:
        if column in skip or NOT_FEATURES.search(str(column)) or not is_number_column(table[column]):
            continue
        out.append(column)
        if column in derived:
            out.append(derived[column])
    return out


def is_default_feature(name) -> bool:
    name = str(name)
    return name in SHAPE_FEATURES or name.startswith(BGSUB) or bool(DEFAULT_INTENSITY.match(name))


def is_log_feature(name) -> bool:
    """Whether a feature is taken as log by default: sizes and intensities (skewed), and the derived ones."""
    name = str(name)
    return name in LOG_SHAPE or name.startswith(BGSUB) or bool(LOG_INTENSITY.match(name))


def matching(names, patterns):
    """The ``names`` that match any of ``patterns`` (names or glob patterns, e.g. ``*_ch1_*``), in order.
    A ValueError names the patterns that match none."""
    unmatched = [p for p in patterns if not fnmatch.filter(names, p)]
    if unmatched:
        raise ValueError(f"no feature matches {', '.join(unmatched)} (features: {', '.join(names)})")
    return [n for n in names if any(fnmatch.fnmatchcase(n, p) for p in patterns)]


def choose_features(table, features=None, exclude=(), log=(), no_log=(), skip=()):
    """``(features, log features)`` of ``table`` from the options of ``zarrsmith embed``: ``features`` (default:
    :func:`is_default_feature`) without ``exclude``, log by :func:`is_log_feature`, plus ``log``, without
    ``no_log`` (all names or glob patterns of features of the table, chosen or not)."""
    candidates = candidate_features(table, skip)
    chosen = matching(candidates, features) if features else [c for c in candidates if is_default_feature(c)]
    if exclude:
        dropped = set(matching(candidates, exclude))
        chosen = [c for c in chosen if c not in dropped]
    logged = {c for c in chosen if is_log_feature(c)} | set(matching(candidates, log) if log else ())
    logged -= set(matching(candidates, no_log) if no_log else ())
    return chosen, [c for c in chosen if c in logged]


def feature_options(candidates, features, log):
    """The ``--features`` / ``--log`` / ``--no_log`` options of ``zarrsmith embed`` choosing ``features`` (and
    taking ``log`` of them) among ``candidates``: none for the defaults."""
    words = []
    if list(features) != [c for c in candidates if is_default_feature(c)]:
        words += ["--features", *features]
    log = set(log)
    for option, names in (("--log", [f for f in features if f in log and not is_log_feature(f)]),
                          ("--no_log", [f for f in features if f not in log and is_log_feature(f)])):
        if names:
            words += [option, *names]
    return words


def feature_matrix(table, features):
    """The ``features`` of every row of ``table`` as floats (the derived ones computed)."""
    derived = derived_features(table.columns)
    columns = {}
    for name in features:
        if name in derived:
            mean, background = derived[name]
            columns[name] = table[mean].to_numpy(float) - table[background].to_numpy(float)
        else:
            columns[name] = pd.to_numeric(table[name], errors="coerce").to_numpy(float)
    return pd.DataFrame(columns, index=table.index)


# ---------------------------------------------------------------------------
# objects, scaling, PCA and UMAP
# ---------------------------------------------------------------------------

def left_out(table, values, settings):
    """``(kept, {reason: number of objects})``: the rows of ``table`` to embed (``values``: their features),
    and how many each reason leaves out (an object can have several)."""
    reasons = {"non-finite feature": ~np.isfinite(values.to_numpy(float)).all(axis=1)}
    if "area" in table.columns:
        area = pd.to_numeric(table["area"], errors="coerce").to_numpy(float)
        if settings.min_area > 0:
            reasons[f"area < {settings.min_area:g}"] = area < settings.min_area
        if settings.max_area_quantile < 1 and np.isfinite(area).any():
            q = np.nanquantile(area, settings.max_area_quantile)
            reasons[f"area > {q:g} (quantile {settings.max_area_quantile:g})"] = area > q
    if settings.min_z_slices > 0 and sum(str(c).startswith("bbox-") for c in table.columns) == 6:
        z = (table["bbox-3"] - table["bbox-0"]).to_numpy(float)  # 3D: bbox-0 the z start, bbox-3 the z stop
        reasons[f"z-slices < {settings.min_z_slices}"] = z < settings.min_z_slices
    out = np.zeros(len(table), bool)
    for mask in reasons.values():
        out |= mask
    return ~out, {reason: int(mask.sum()) for reason, mask in reasons.items()}


def scaled(values, log, clip):
    """The features (a DataFrame) for PCA: signed log1p of those in ``log``, robust scaling (median / IQR),
    clipped to +/- ``clip`` (0: not clipped)."""
    from sklearn.preprocessing import RobustScaler

    array = values.to_numpy(float, copy=True)
    logged = [i for i, name in enumerate(values.columns) if name in set(log)]
    array[:, logged] = np.sign(array[:, logged]) * np.log1p(np.abs(array[:, logged]))
    array = RobustScaler().fit_transform(array)
    return np.clip(array, -clip, clip) if clip > 0 else array


def principal_components(array, settings):
    """``(scores, explained variance)`` of the PCA of ``array``."""
    from sklearn.decomposition import PCA

    if settings.pca_components:
        n = min(settings.pca_components, *array.shape)
    else:
        n = settings.pca_variance if settings.pca_variance < 1 else None
    pca = PCA(n_components=n, svd_solver="full").fit(array)
    return pca.transform(array), float(pca.explained_variance_ratio_.sum())


def umap_coordinates(array, settings):
    """The UMAP embedding of ``array``. A ``random_state`` makes it reproducible, on one thread."""
    try:
        import umap
    except ImportError as error:
        raise ImportError("umap-learn is not installed; it is needed to embed. Install it with: "
                          "pip install umap-learn (it comes with zarrsmith[napari])") from error
    reducer = umap.UMAP(
        n_neighbors=settings.n_neighbors, min_dist=settings.min_dist, spread=settings.spread,
        n_components=settings.n_components, metric=settings.metric, n_epochs=settings.n_epochs,
        learning_rate=settings.learning_rate, init=settings.init, densmap=settings.densmap,
        random_state=settings.random_state, n_jobs=1 if settings.random_state is not None else settings.n_jobs,
        low_memory=settings.low_memory)
    return reducer.fit_transform(array)


@dataclass
class Embedding:
    """An embedding of the rows of a table: the columns to add (one value per row) and what was done."""

    columns: dict
    features: list
    log: list
    objects: int  # the rows that could be embedded
    embedded: int
    left_out: dict
    pca_components: int = 0
    pca_variance: float | None = None
    seconds: dict = field(default_factory=dict)

    def summary(self):
        """What was done, in a few lines."""
        reasons = ", ".join(f"{n} {reason}" for reason, n in self.left_out.items() if n)
        lines = [f"Embedded {self.embedded} of {self.objects} objects" + (f" (left out: {reasons})." if reasons
                                                                          else "."),
                 f"{len(self.features)} features ({len(self.log)} as log)."]
        if self.pca_components:
            lines.append(f"PCA: {self.pca_components} components, {self.pca_variance:.1%} of the variance.")
        lines.append("Time: " + ", ".join(f"{step} {s:.1f} s" for step, s in self.seconds.items()) + ".")
        return " ".join(lines)

    def record(self, settings, tables=()):
        """What was done, with the settings and the versions, for the JSON file written beside the table."""
        from importlib.metadata import PackageNotFoundError, version

        versions = {}
        for package in ("zarrsmith", "umap-learn", "scikit-learn"):
            try:
                versions[package] = version(package)
            except PackageNotFoundError:
                versions[package] = None
        return {"tables": [str(t) for t in tables], "features": self.features, "log": self.log,
                "settings": asdict(settings), "objects": self.objects, "embedded": self.embedded,
                "left_out": self.left_out, "pca_components": self.pca_components,
                "pca_variance": self.pca_variance, "versions": versions}


def embed(table, features, log=None, settings=None, among=None, progress=None):
    """PCA + UMAP of the rows of ``table`` (those of the mask ``among``, default all) with these ``features``
    (``log``: those taken as log, default :func:`is_log_feature`), see the module. ``progress``: called with
    a message at every step. Returns an :class:`Embedding`."""
    settings = settings or EmbedSettings()
    features = list(features)
    if not features:
        raise ValueError("choose at least one feature to embed")
    log = [f for f in features if is_log_feature(f)] if log is None else [f for f in features if f in set(log)]
    say = progress or (lambda message: None)
    among = np.ones(len(table), bool) if among is None else np.asarray(among, bool)
    rows = table[among]
    seconds, start = {}, time.perf_counter()
    values = feature_matrix(rows, features)
    kept, reasons = left_out(rows, values, settings)
    embedded = int(kept.sum())
    if embedded <= settings.n_neighbors:
        raise ValueError(f"only {embedded} of {len(rows)} objects left to embed: more than n_neighbors "
                         f"({settings.n_neighbors}) are needed")
    array = scaled(values[kept], log, settings.clip)
    seconds["scaling"] = time.perf_counter() - start
    scores, variance = None, None
    if settings.pca:
        say(f"PCA of {embedded} objects, {len(features)} features ...")
        start = time.perf_counter()
        scores, variance = principal_components(array, settings)
        seconds["PCA"] = time.perf_counter() - start
    say(f"UMAP of {embedded} objects ...")
    start = time.perf_counter()
    coordinates = umap_coordinates(array if scores is None else scores, settings)
    seconds["UMAP"] = time.perf_counter() - start

    where = np.flatnonzero(among)[kept]
    included = np.zeros(len(table), bool)
    included[where] = True
    columns = {INCLUDED: included}
    for prefix, values in ((PC, scores), (UMAP, coordinates)):
        for i in range(0 if values is None else values.shape[1]):
            column = np.full(len(table), np.nan)
            column[where] = values[:, i]
            columns[f"{prefix}{i + 1}"] = column
    return Embedding(columns, features, log, len(rows), embedded, reasons,
                     0 if scores is None else scores.shape[1], variance, seconds)


# ---------------------------------------------------------------------------
# output
# ---------------------------------------------------------------------------

def with_columns(table, columns):
    """``table`` with the ``columns`` of an embedding, after its own (those of an earlier one replaced)."""
    stale = [c for c in table.columns if OUTPUT_COLUMN.match(str(c)) or c in columns]
    return pd.concat([table.drop(columns=stale), pd.DataFrame(columns, index=table.index)], axis=1)


def output_path(table_path, suffix="_umap", folder=None):
    """``<table name><suffix>.csv``, beside the table or in ``folder``."""
    table_path = Path(table_path)
    return Path(folder or table_path.parent) / f"{table_path.stem}{suffix}.csv"


def combined_output_path(table_paths, suffix="_umap"):
    """``combined<suffix>.csv`` in the folder that holds all the tables (else the folder of the first one)."""
    import os

    folders = [str(Path(p).parent) for p in table_paths]
    try:
        folder = os.path.commonpath(folders)
    except ValueError:  # on different drives
        folder = folders[0]
    return Path(folder) / f"combined{suffix}.csv"


def settings_path(csv_path):
    """The JSON file of what was done, beside the CSV: ``<name>.json``."""
    return Path(csv_path).with_suffix(".json")


def write_table(table, path, record=None):
    """Write ``table`` to ``path`` (through a temporary file, so a failed write leaves no half table), and
    ``record`` (:meth:`Embedding.record`) to :func:`settings_path`."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    table.to_csv(temporary, index=False)
    temporary.replace(path)
    if record is not None:
        settings_path(path).write_text(json.dumps(record, indent=2, default=str))
    return path
