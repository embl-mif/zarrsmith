"""napari widget to inspect raw mosaic tiles and fuse them into an OME-Zarr image."""

import re
import warnings
import sys
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
from magicgui import magicgui
from napari import current_viewer
from napari.qt.threading import thread_worker
from qtpy.QtWidgets import QLabel, QPushButton, QVBoxLayout, QWidget

from zarrsmith import mosaic_manager as mos
from zarrsmith.mosaic_manager.fusion import ALL_TIMEPOINTS
from zarrsmith.mosaic_manager.tile import series_keys
from zarrsmith.utils.remote import is_remote, remote_name
from ._batch_csv import append_batch_csv, same_path, split_zarr_name
from ._layout import (compact_row, compose_dock, enable_drag_and_drop, make_button_holder, make_collapsible_toggle,
                      make_log_pane, make_section, make_title)
from ._log import EmittingStream, make_log_appender
from ._output_check import confirm_batch_output, output_allowed
from ._zarr_options import (  # noqa: F401  (re-exported: part of this module's helpers)
    DEFAULT_CHUNK_MB, FUSION_SHARD_MB, NGFF_FORMATS, PYRAMID_METHODS, auto_channel_names,
    channel_error, channel_option_problems, channel_warning_text, chunk_shard_layout,
    follow_auto_value, layout_summary, parse_channel_colors, parse_channel_names,
)

#: Mosaic readers offered in the widget.
MOSAIC_READERS = mos.MOSAIC_READERS
#: The reader the widget starts on: micro-reader reads every format, with the details of
#: the microscopes zarrsmith knows (Zeiss, Harmony, Luxendo); OME-Zarr stores need ``zarr``.
DEFAULT_MOSAIC_READER = "micro-reader"

#: Label used in the widgets for tiles without a group.
NO_GROUP = "(none)"

_PROJECTIONS = {"none (3D)": None, "max": "max", "sum": "sum"}

#: Which tiles the fusion reads; the others are left blank (see ``skipped_tile_ids``).
TILE_MODES = {"all tiles": None, "visible layers only": "visible", "selected layers only": "selected"}

#: Name of the Shapes layer with one rectangle per stack position, clicked to pick tiles.
TILE_MAP = "tile map"

#: Face and edge colours (RGBA) of picked and unpicked rectangles on the tile map.
_MAP_COLORS = {True: ((0.2, 0.9, 0.3, 0.15), (0.2, 0.9, 0.3, 1.0)),
               False: ((0.5, 0.5, 0.5, 0.0), (0.5, 0.5, 0.5, 0.6))}

#: A press that moves more than this (canvas pixels) is a pan, not a click on the tile map.
_CLICK_TOLERANCE = 4

#: Camera registration models offered (see :mod:`zarrsmith.mosaic_manager.registration`).
REGISTER_MODELS = ("rigid", "translation")
#: Registration channel that registers every channel on its own images.
REGISTER_ALL = "all"

#: Columns of the CSV read by ``zarrsmith fuse --batch``.
MOSAIC_BATCH_COLUMNS = [
    "input", "microscope", "output",
    "downsample", "projection", "blend", "channels", "groups", "cameras", "fields", "tiles", "skip_tiles",
    "timepoints", "reference_timepoint", "midline_axis", "out_dtype", "read_workers", "overwrite", "flatfield",
    "transforms", "transforms_only", "register_cameras", "register_model", "register_channel",
    "chunk_size", "max_size(MB)", "scene_index", "zarr_format", "downscale_factor", "method", "subset",
    "channel_colors", "channel_names", "num_levels", "shards", "shard_target_mb", "shard_exclude_axes",
    "drop_singleton", "num_workers",
]

#: Axes that shards never merge: the fusion writes one channel of one timepoint at a time.
_ALWAYS_UNMERGED = ("t", "c")

# ---------------------------------------------------------------------------
# helpers (no Qt, unit tested)
# ---------------------------------------------------------------------------

def group_labels(mosaic) -> list[str]:
    """Group names of a mosaic as shown in the widget."""
    return [NO_GROUP if g is None else str(g) for g in mosaic.groups]


def camera_labels(mosaic) -> list[str]:
    """Camera names of a mosaic as shown in the widget (empty with fewer than two cameras)."""
    cameras = [c for c in mosaic.cameras if c is not None]
    return [str(c) for c in cameras] if len(cameras) > 1 else []


def select_tiles(mosaic, channels: Sequence[str], groups: Sequence[str], fields: Optional[Sequence[str]] = None,
                 cameras: Optional[Sequence[str]] = None):
    """Tiles whose channel is in ``channels``, group label in ``groups``, field in
    ``fields`` and camera in ``cameras`` (``None``: any field, any camera)."""
    channels, groups = set(channels), set(groups)
    fields = None if fields is None else set(fields)
    cameras = None if cameras is None or not camera_labels(mosaic) else set(cameras)
    return [
        t for t in mosaic.tiles
        if t.channel in channels and (NO_GROUP if t.group is None else str(t.group)) in groups
        and (fields is None or t.field in fields)
        and (cameras is None or str(t.camera) in cameras)
    ]


def transforms_choice(path) -> Optional[Path]:
    """The transforms file chosen in the widget, or ``None`` when the field holds no ``.json`` file."""
    if path is None or str(path) in ("", "."):
        return None
    path = Path(path)
    return path if path.suffix.lower() == ".json" and path.is_file() else None


def field_summary(mosaic) -> str:
    """One line per field: its name and stack positions (empty for a single field)."""
    if len(mosaic.fields) < 2:
        return ""
    lines = []
    for f in mosaic.fields:
        stacks = sorted({stack_id(mosaic, t) for t in mosaic.field_tiles(f)})
        lines.append(f"  {f}: {len(stacks)} stack position(s): {' '.join(stacks)}")
    return "\n".join(lines)


def default_output(input_path: Path, projection: Optional[str], ds: Sequence[int],
                   field: Optional[str] = None) -> Path:
    """``<folder>/<name>_MIP_ds8-8.ome.zarr`` (projection) or ``<name>_3D_ds4-8-8.ome.zarr``,
    with ``_<field>`` before the suffix when one ``field`` of several is fused. Outputs are local:
    the output of a remote input (``s3://...``) goes to the home folder."""
    if projection is None:
        kind = "3D_ds" + "-".join(str(v) for v in ds)
    else:
        kind = ("MIP" if projection == "max" else "SIP") + "_ds" + "-".join(str(v) for v in ds[1:])
    tag = f"_{field}" if field else ""
    if is_remote(input_path):
        name = split_zarr_name(remote_name(input_path))[1]  # tiles/ -> tiles, tile.ome.zarr -> tile
        return Path.home() / f"{name}_{kind}{tag}.ome.zarr"
    input_path = Path(input_path)
    if is_czi(input_path):  # next to the file
        name = input_path.name
        for suffix in sorted(mos.MICRO_READER_SUFFIXES + (".czi",), key=len, reverse=True):
            if name.lower().endswith(suffix):
                name = name[: -len(suffix)]
                break
        return input_path.parent / f"{name}_{kind}{tag}.ome.zarr"
    return input_path / f"{input_path.name}_{kind}{tag}.ome.zarr"


def is_czi(path: Path) -> bool:
    """An acquisition that is one file: Zeiss ``.czi``, and the files of other formats
    micro-reader reads (``.lif``, ``.nd2``, ...); the others are folders."""
    return Path(path).name.lower().endswith((".czi",) + tuple(mos.MICRO_READER_SUFFIXES))


def folder_of(path: Path) -> Path:
    """Dropped on the acquisition field: a file stands for its folder, except an acquisition
    that is one file (see :func:`is_czi`)."""
    path = Path(path)
    return path.parent if path.is_file() and not is_czi(path) else path


def output_for_drop(path: Path, current: Path) -> Path:
    """Dropped on the output field: a ``.zarr`` is used as is, a plain folder
    receives the current output name (``fused.ome.zarr`` if there is none)."""
    path = Path(path)
    if path.suffix == ".zarr":
        return path
    folder = path if path.is_dir() else path.parent
    name = Path(current).name if Path(current).suffix == ".zarr" else "fused.ome.zarr"
    return folder / name


#: Output dtypes offered by the fusion widget ("auto": the tiles' dtype, float32 for blend=sum).
OUT_DTYPES = ("auto", "uint8", "uint16", "uint32", "int32", "float32")
#: The fuse_tiles arguments that are also planning arguments (the plan shown is the one fused).
_PLAN_KEYS = ("channels", "projection", "blend", "ds", "skip", "crop", "out_dtype")


def crop_from_text(text: Optional[str]) -> Optional[dict]:
    """The fusion crop of a widget text such as ``"z=0:100;y=200:900"`` (output voxels, after the
    read downsampling; the ``--subset`` z/y/x of ``zarrsmith fuse``): ``{"z": slice(0, 100), ...}``,
    or ``None`` for an empty text. ``ValueError`` for anything else."""
    import re

    crop = {}
    for part in re.split(r"[;,\s]+", str(text or "").strip()):
        if not part:
            continue
        match = re.fullmatch(r"([zyxZYX])=(\d*):(\d*)", part)
        if match is None:
            raise ValueError(f"Crop {part!r}: use axis=start:stop with z, y or x, e.g. z=0:100;y=200:900.")
        axis, start, stop = match.groups()
        crop[axis.lower()] = slice(int(start) if start else None, int(stop) if stop else None)
    return crop or None


def fuse_kwargs(
    *,
    channels: Sequence[str],
    projection: str,
    blend: str,
    ds_z: int,
    ds_y: int,
    ds_x: int,
    levels: int,
    workers: int,
    overwrite: bool,
    downscale_factor: Optional[Sequence[int]] = None,
    pyramid_method: Optional[str] = None,
    channel_names: Optional[Sequence[str]] = None,
    channel_colors: Optional[Sequence[str]] = None,
    write_options: Optional[dict] = None,
    crop: Optional[dict] = None,
    out_dtype: Optional[str] = None,
) -> dict:
    """Map the fusion widget values onto :func:`~zarrsmith.mosaic_manager.fuse_tiles` arguments.

    ``downscale_factor`` is the pyramid ``(z, y, x)`` factor, ``pyramid_method`` a
    :data:`PYRAMID_METHODS` value (``"auto"``: the default of the data type),
    ``channel_names``/``channel_colors`` the output channels (``None`` or empty: the tile
    names and the default palette) and ``write_options`` those of :func:`write_options`.
    ``crop`` is a :func:`crop_from_text` and ``out_dtype`` an :data:`OUT_DTYPES` value (``"auto"``:
    not passed).
    Options left at ``None`` are not passed, so ``fuse_tiles`` uses its defaults.
    """
    kwargs = {
        "channels": list(channels),
        "projection": _PROJECTIONS[projection],
        "blend": blend,
        "ds": (int(ds_z), int(ds_y), int(ds_x)),
        "levels": int(levels),
        "workers": int(workers),
        "overwrite": bool(overwrite),
    }
    if downscale_factor is not None:
        kwargs["downscale_factor"] = tuple(int(v) for v in downscale_factor)
    if pyramid_method is not None and pyramid_method != "auto":
        kwargs["pyramid_method"] = pyramid_method
    if channel_names:
        kwargs["channel_names"] = list(channel_names)
    if channel_colors:
        kwargs["channel_colors"] = list(channel_colors)
    if crop:
        kwargs["crop"] = crop
    if out_dtype not in (None, "", "auto"):
        kwargs["out_dtype"] = out_dtype
    kwargs.update(write_options or {})
    return kwargs


def zarr_layout(plan, *, chunk_auto: bool = True, chunk_mb: float = DEFAULT_CHUNK_MB,
                chunk_zyx: Sequence[int] = (32, 256, 256), zarr_format: int = 3, shards: str = "auto",
                shard_mb: float = FUSION_SHARD_MB, shard_exclude_axes: Sequence[str] = (), workers: int = 0,
                cores: Optional[int] = None, free_mb: Optional[float] = None) -> dict:
    """Level-0 chunks, shards and fusion workers of the output of ``plan`` (a
    :class:`~zarrsmith.mosaic_manager.fusion.FusionPlan`), with the same functions as
    ``zarrsmith fuse`` and :func:`~zarrsmith.mosaic_manager.fuse_tiles`.

    Returns ``chunks`` (auto: :func:`auto_chunks` of ``chunk_mb`` and the plan's voxel size;
    else ``chunk_zyx``), ``shards`` (the shard shape that ``shards="auto"`` writes for level 0,
    ``None`` without shards: ``shards="none"`` or zarr v2), ``exclude`` (axes shards never
    merge: always ``t`` and ``c``, plus ``shard_exclude_axes``), ``block_bytes`` and
    ``n_blocks`` (size and number of the write blocks), ``workers``
    (:func:`~zarrsmith.mosaic_manager.fusion.fusion_workers` of ``workers``, 0: automatic)
    and ``auto_workers``.
    """
    from zarrsmith.mosaic_manager.fusion import fusion_workers

    layout = chunk_shard_layout(plan.axes, plan.shape, plan.dtype, chunk_auto=chunk_auto, chunk_mb=chunk_mb,
                                chunk_zyx=chunk_zyx, zarr_format=zarr_format, shards=shards, shard_mb=shard_mb,
                                shard_exclude_axes=_ALWAYS_UNMERGED + tuple(shard_exclude_axes),
                                voxel_size=plan.voxel_size)
    block = layout["shards"] or layout["chunks"]
    with warnings.catch_warnings():  # the estimate shows the number; fuse_tiles warns when it fuses
        warnings.simplefilter("ignore")
        layout["workers"] = fusion_workers(plan, block, int(workers), cores=cores, free_mb=free_mb)
    layout["auto_workers"] = int(workers) <= 0
    return layout


def write_options(layout: dict, *, zarr_format: int = 3, shard_mb: float = FUSION_SHARD_MB,
                  drop_singleton: bool = True, num_workers: int = 0) -> dict:
    """OME-Zarr ``**write_options`` of :func:`~zarrsmith.mosaic_manager.fuse_tiles` for a
    :func:`zarr_layout`: its chunks; ``shards="auto"`` with ``shard_mb`` (every pyramid
    level gets its own shards) or no shards; ``num_workers`` threads to build the pyramid
    (0: automatic, from the cores and the shard size that fits in memory)."""
    zarr_format = int(zarr_format)
    options = {
        "chunks": tuple(int(c) for c in layout["chunks"]),
        "zarr_format": zarr_format,
        "ngff_version": "0.5" if zarr_format == 3 else "0.4",
        "drop_singleton": bool(drop_singleton),
        "shards": "auto" if layout["shards"] is not None else None,
    }
    if layout["shards"] is not None:
        options["shard_target_mb"] = float(shard_mb)
        options["shard_exclude_axes"] = tuple(layout["exclude"])
    if int(num_workers) > 0:
        options["num_workers"] = int(num_workers)
    return options


def register_options(*, register_cameras: bool, register_model: str, register_channel: Optional[str],
                     reference_timepoint=None) -> Optional[dict]:
    """:meth:`~zarrsmith.mosaic_manager.MosaicManager.register_cameras` options from the widget
    values, or ``None`` when the cameras are not registered. ``register_channel`` is the
    reference channel (``"all"``: every channel registered on its own; ``None``: the first);
    ``reference_timepoint`` the fusion's (the registration is measured there, or at every
    timepoint for ``"all"``)."""
    if not register_cameras:
        return None
    options = {"model": register_model or "rigid", "reference_channel": register_channel or None}
    if reference_timepoint is not None:
        options["reference_timepoint"] = reference_timepoint
    return options


def run_fusion(mosaic, tiles, out, kwargs: dict, register: Optional[dict] = None,
               transforms_only: bool = False, plan_kwargs: Optional[dict] = None):
    """The background part of *Fuse to OME-Zarr*: register the camera views of ``tiles`` in
    place (``register``: options of :meth:`MosaicManager.register_cameras
    <zarrsmith.mosaic_manager.MosaicManager.register_cameras>`, ``None``: no registration),
    then fuse them (``kwargs`` of :func:`~zarrsmith.mosaic_manager.fuse_tiles`) or, with
    ``transforms_only``, only write their transforms next to ``out`` (``plan_kwargs`` of
    :func:`~zarrsmith.mosaic_manager.plan_fusion`).

    Returns ``(result, registrations)``: the fused ``ZarrManager`` (or the transforms path)
    and the camera registrations measured (empty without ``register``).
    """
    registrations = mosaic.register_cameras(tiles, **register) if register else {}
    if transforms_only:
        plan = mos.plan_fusion(tiles, **(plan_kwargs or {}))
        path = mos.write_transforms(mos.default_transforms_path(out),
                                    mos.transforms_document(plan, tile_id=mosaic.tile_id, source=str(mosaic.path)))
        return path, registrations
    kwargs = {"provenance": {"entry_point": "napari: Mosaic Fusion"}, **kwargs}
    return mos.fuse_tiles(tiles, out, **kwargs), registrations


def tile_layers(layers, mosaic_path) -> list:
    """The napari layers that show a tile of the mosaic loaded from ``mosaic_path``."""
    return [
        layer for layer in layers
        if (getattr(layer, "metadata", None) or {}).get("mosaic_path") == str(mosaic_path)
        and "mosaic_tile_id" in layer.metadata
    ]


def skipped_tile_ids(layers, selection, mosaic_path, mode: Optional[str], all_channels: bool = False) -> list[str]:
    """Ids of the tiles to leave blank, from the tile layers shown in napari.

    ``mode="visible"`` skips the tiles whose layer is hidden (eye icon off),
    ``mode="selected"`` the tiles whose layer is not selected in the layer list,
    ``None`` none. Tiles without a layer (e.g. a channel that is not shown) are
    fused normally. With ``all_channels`` the same stack position is skipped in
    every channel (the ids are then stack names, e.g. ``"1-x00-y00"``).
    """
    if mode is None:
        return []
    ids = []
    for layer in tile_layers(layers, mosaic_path):
        keep = layer.visible if mode == "visible" else layer in selection
        if not keep:
            ids.append(layer.metadata["mosaic_tile_id"])
    if all_channels:
        ids = list(dict.fromkeys(i.split("/", 1)[1] for i in ids))
    return ids


def stack_id(mosaic, tile) -> str:
    """Stack position of a tile, shared by all its channels and cameras (the ``<stack>`` of its tile id)."""
    return mosaic.tile_id(tile).split("/")[1]


def tile_footprints(mosaic) -> dict:
    """``{stack id: [[y0, x0], [y1, x1]]}``: the y/x rectangle covered by every stack
    position (all its channels and sides), in sample coordinates, where it is first seen."""
    out = {}
    for t in mosaic.positions:
        key = stack_id(mosaic, t)
        lo, hi = np.array(t.extent[0][1:]), np.array(t.extent[1][1:])
        if key in out:
            lo, hi = np.minimum(out[key][0], lo), np.maximum(out[key][1], hi)
        out[key] = np.array([lo, hi])
    return out


def stack_fields(mosaic) -> dict:
    """``{stack id: field}`` of every stack position."""
    return {stack_id(mosaic, t): t.field for t in mosaic.tiles}


def add_tile_map(viewer, mosaic):
    """Add the tile map of ``mosaic`` to ``viewer`` (replacing any earlier one), all tiles picked.

    One rectangle per stack position, labelled with its stack id. The layer cannot
    be edited (napari would let you move or delete rectangles); :func:`toggle_tile_at`
    picks or unpicks a tile.
    """
    from zarrsmith.utils.visualize import units_for_axes

    for layer in [layer for layer in viewer.layers if layer.metadata.get("mosaic_tile_map")]:
        viewer.layers.remove(layer)
    footprints = tile_footprints(mosaic)
    fields = stack_fields(mosaic)
    size = np.median([np.min(r[1] - r[0]) for r in footprints.values()])
    # the same units as the tile layers, or napari ignores units for every layer
    units = units_for_axes({"axes": "zyx", "units": (mosaic.tiles[0].units,) * 3}, "yx")
    layer = viewer.add_shapes(
        list(footprints.values()),
        shape_type="rectangle",
        name=TILE_MAP,
        features={"stack": list(footprints), "field": [str(fields[k]) for k in footprints],
                  "picked": [True] * len(footprints)},
        text={"string": "{stack}\n{field}" if len(mosaic.fields) > 1 else "{stack}", "size": 8, "color": "white"},
        edge_width=max(size / 100, 1e-6),
        metadata={"mosaic_tile_map": True, "mosaic_path": str(mosaic.path)},
        **({} if units is None else {"units": units}),
    )
    layer.editable = False
    # napari makes shapes editable again when the display switches between 2D and 3D
    layer.events.editable.connect(lambda _: setattr(layer, "editable", False) if layer.editable else None)
    refresh_tile_map(layer)
    return layer


def find_tile_map(layers, mosaic_path):
    """The tile map layer of the mosaic loaded from ``mosaic_path``, or ``None``."""
    for layer in layers:
        md = getattr(layer, "metadata", None) or {}
        if md.get("mosaic_tile_map") and md.get("mosaic_path") == str(mosaic_path):
            return layer
    return None


def refresh_tile_map(layer, picked: Optional[Sequence[bool]] = None) -> None:
    """Colour the rectangles of a tile map by their ``picked`` feature, or by ``picked``
    if given (a preview that leaves the feature unchanged)."""
    picked = list(layer.features["picked"]) if picked is None else list(picked)
    layer.face_color = np.array([_MAP_COLORS[bool(p)][0] for p in picked])
    layer.edge_color = np.array([_MAP_COLORS[bool(p)][1] for p in picked])


def tile_at(layer, position) -> Optional[int]:
    """Index of the tile-map rectangle under ``position`` (world coordinates), or ``None``."""
    index, _ = layer.get_value(position, world=True) or (None, None)
    return index


def _box(corner, opposite):
    """``(lo, hi)`` y/x corners of the box between two world positions."""
    corner, opposite = np.asarray(corner)[-2:], np.asarray(opposite)[-2:]
    return np.minimum(corner, opposite), np.maximum(corner, opposite)


def tiles_in_box(layer, corner, opposite) -> list[int]:
    """Indices of the tile-map rectangles that lie, even partially, in the y/x box
    between two world positions."""
    lo, hi = _box(corner, opposite)
    rect_lo = np.array([np.min(r, axis=0) for r in layer.data])
    rect_hi = np.array([np.max(r, axis=0) for r in layer.data])
    return np.flatnonzero(np.all((rect_lo <= hi) & (rect_hi >= lo), axis=1)).tolist()


def show_drag_box(viewer, tile_map, corner=None, opposite=None) -> None:
    """Draw the box between two world positions over ``tile_map``, or remove it (no positions).

    The box is a temporary shapes layer (``"tile map box"``) that only exists while
    dragging. Adding it would select it, so the layer selection is restored at once
    (it decides which tiles are fused in *selected layers only* mode).
    """
    box_layer = next((layer for layer in viewer.layers if layer.metadata.get("mosaic_drag_box")), None)
    if corner is None:
        if box_layer is not None:
            viewer.layers.remove(box_layer)
        return
    rect = np.array(_box(corner, opposite))
    if box_layer is not None:
        box_layer.data = [rect]
        return
    selection, active = set(viewer.layers.selection), viewer.layers.selection.active
    viewer.add_shapes(
        [rect],
        shape_type="rectangle",
        name=f"{TILE_MAP} box",
        edge_color="white",
        face_color=[1.0, 1.0, 1.0, 0.1],
        edge_width=2 * float(np.max(tile_map.edge_width)),
        units=tile_map.units,
        metadata={"mosaic_drag_box": True},
    )
    viewer.layers.selection.clear()
    viewer.layers.selection.update(selection)
    viewer.layers.selection.active = active


def boxed_picks(layer, indices: Sequence[int], picked: bool) -> list[bool]:
    """The ``picked`` feature of a tile map with ``indices`` set to ``picked``."""
    out = [bool(p) for p in layer.features["picked"]]
    for i in indices:
        out[i] = picked
    return out


def set_picked(layer, indices: Sequence[int], picked: bool) -> None:
    """Pick (or unpick) the tile-map rectangles ``indices``."""
    features = layer.features.copy()
    features["picked"] = boxed_picks(layer, indices, picked)
    layer.features = features
    refresh_tile_map(layer)


def toggle_tile_at(layer, position) -> Optional[str]:
    """Pick or unpick the tile under ``position`` (world coordinates) on a tile map.

    Returns the stack id of the toggled tile, or ``None`` if no tile is there.
    """
    index = tile_at(layer, position)
    if index is None:
        return None
    set_picked(layer, [index], not bool(layer.features["picked"][index]))
    return str(layer.features["stack"][index])


def picked_stack_ids(layer) -> Optional[list[str]]:
    """Stack ids picked on a tile map; ``None`` (every tile) without a map."""
    if layer is None:
        return None
    return [str(s) for s, p in zip(layer.features["stack"], layer.features["picked"]) if p]


def picked_tiles(mosaic, tiles, picked: Optional[Sequence[str]]):
    """The ``tiles`` whose stack position is in ``picked`` (all of them if ``picked`` is ``None``)."""
    if picked is None:
        return list(tiles)
    picked = set(picked)
    return [t for t in tiles if stack_id(mosaic, t) in picked]


def _join_names(names) -> str:
    """Space separated names for a batch CSV cell, read back by ``fuse --batch`` with ``shlex.split``.

    A name with spaces or quotes is put in double quotes ("Alexa 488"): Excel keeps them, while it
    drops a leading single quote when it saves a CSV.
    """
    def quote(name):
        name = str(name)
        if not re.search(r"[\s'\"\\]", name):
            return name
        return '"' + name.replace("\\", "\\\\").replace('"', '\\"') + '"'
    return " ".join(quote(n) for n in names)


def batch_row(*, input_path, microscope: str, output, values: dict, all_groups: Sequence[str],
              skip_ids: Sequence[str], picked: Optional[Sequence[str]] = None,
              all_stacks: Sequence[str] = (), all_fields: Sequence[str] = (),
              flatfield: Optional[bool] = None, all_timepoints: Sequence[int] = (),
              all_cameras: Sequence[str] = ()) -> dict:
    """One ``zarrsmith fuse --batch`` CSV row from the fusion widget ``values``.

    ``picked`` are the stack ids picked on the tile map (``None``: all); the ``tiles``
    column stays empty (every tile) when they cover ``all_stacks``. The ``fields``
    column stays empty when ``values["fields"]`` is missing or the mosaic has a single
    field (``all_fields``); otherwise it names the fields, since an empty cell means
    the first field. ``flatfield`` is the reader's flat-field option (``None``: the
    reader has none, and the column stays empty). The ``timepoints`` column stays empty
    (every timepoint) when ``values["timepoints"]`` is missing or covers ``all_timepoints``;
    likewise ``cameras`` with ``all_cameras``. ``transforms`` (a file, or ``None``) and
    ``transforms_only`` are the transforms options. ``register_cameras``, ``register_model``
    and ``register_channel`` give the camera registration columns (empty when the cameras
    are not registered; the timepoints follow the ``reference_timepoint`` column).

    The OME-Zarr columns come from the additional parameters, each left empty (the
    ``zarrsmith fuse`` default) when its value is missing: ``pyramid_z/y/x``
    (``downscale_factor``), ``pyramid_method`` (``method``, empty for ``"auto"``), ``ngff``
    (``zarr_format``), ``drop_singleton``, ``num_workers`` (empty for 0, automatic),
    ``channel_names``/``channel_colors`` (lists), ``crop`` (``subset``, the crop text),
    ``out_dtype`` (empty for ``"auto"``), and ``layout``, a :func:`zarr_layout`
    with ``shard_mb``: its chunks (``chunk_size``, in output axis order) and shards.
    """
    groups = list(values["groups"])
    fields = list(values.get("fields") or ())
    timepoints = list(values.get("timepoints") or ())
    cameras = list(values.get("cameras") or ())
    reference = values.get("reference_timepoint")
    transforms = transforms_choice(values.get("transforms"))
    register = register_options(register_cameras=bool(values.get("register_cameras")),
                                register_model=values.get("register_model") or "rigid",
                                register_channel=values.get("register_channel"))
    layout = values.get("layout")
    pyramid = [values.get(f"pyramid_{ax}") for ax in "zyx"]
    method = values.get("pyramid_method")
    num_workers = int(values.get("num_workers") or 0)
    zarr_columns = {
        "downscale_factor": " ".join(str(int(v)) for v in pyramid) if None not in pyramid else "",
        "method": "" if method in (None, "auto") else method,
        "zarr_format": str(NGFF_FORMATS[values["ngff"]]) if values.get("ngff") else "",
        "drop_singleton": "" if values.get("drop_singleton") is None else str(bool(values["drop_singleton"])).lower(),
        "num_workers": str(num_workers) if num_workers > 0 else "",
        "channel_names": _join_names(values.get("channel_names") or ()),
        "channel_colors": " ".join(values.get("channel_colors") or ()),
        "subset": str(values.get("crop") or "").strip(),
        "out_dtype": "" if values.get("out_dtype") in (None, "", "auto") else str(values["out_dtype"]),
    }
    if layout is not None:
        sharded = layout["shards"] is not None
        zarr_columns.update({
            "chunk_size": " ".join(str(int(c)) for c in layout["chunks"]),
            "shards": "auto" if sharded else "none",
            "shard_target_mb": str(values.get("shard_mb", FUSION_SHARD_MB)) if sharded else "",
            "shard_exclude_axes": " ".join(layout["exclude"]) if sharded else "",
        })
    return {
        **zarr_columns,
        "input": str(input_path) if is_remote(input_path) else str(Path(input_path)),
        "microscope": microscope,
        "output": str(Path(output)),
        "downsample": f"{values['ds_z']} {values['ds_y']} {values['ds_x']}",
        "projection": _PROJECTIONS[values["projection"]] or "none",
        "blend": values["blend"],
        "channels": _join_names(values["channels"]),
        # every group selected = the default (all); "(none)" is how the CLI sees a missing group
        "groups": "" if set(groups) == set(all_groups) else _join_names("None" if g == NO_GROUP else g for g in groups),
        "fields": "" if not fields or (len(all_fields) == 1 and set(fields) >= set(all_fields)) else _join_names(fields),
        "tiles": "" if picked is None or set(picked) >= set(all_stacks) else _join_names(picked),
        "skip_tiles": _join_names(skip_ids),
        "timepoints": "" if not timepoints or set(timepoints) >= set(all_timepoints) else " ".join(str(t) for t in timepoints),
        "reference_timepoint": "" if reference is None else str(reference),
        "num_levels": str(values["levels"]),
        "read_workers": str(values["workers"]),
        "overwrite": str(bool(values["overwrite"])).lower(),
        "flatfield": "" if flatfield is None else str(bool(flatfield)).lower(),
        "cameras": "" if not cameras or set(cameras) >= set(all_cameras) else _join_names(cameras),
        "transforms": "" if transforms is None else str(transforms),
        "transforms_only": "true" if values.get("transforms_only") else "",
        "register_cameras": "true" if register else "",
        "register_model": register["model"] if register else "",
        "register_channel": (register["reference_channel"] or "") if register else "",
    }


def shown_contrast_limits(layers, mosaic) -> dict:
    """``{channel: (low, high)}`` of the tile layers of ``mosaic`` shown in napari
    (their contrast is linked per channel), to keep it when tiles are shown again."""
    return {mosaic.tiles[layer.metadata["mosaic_tile"]].channel: tuple(float(v) for v in layer.contrast_limits)
            for layer in tile_layers(layers, mosaic.path)}


def show_first_timepoint(viewer, axes: str) -> None:
    """Put the time slider of ``viewer`` on the first timepoint, for a dataset with ``axes``
    just added (napari starts the first layer of a viewer in the middle of every axis)."""
    if "t" in axes:
        viewer.dims.set_current_step(viewer.dims.ndim - len(axes.replace("c", "")), 0)


@thread_worker
def _scan_worker(reader, path, options=None):
    """Scan the acquisition folder in the background (opens every tile's metadata)."""
    return reader(path, **(options or {}))


@thread_worker
def _fuse_worker(mosaic, tiles, out, kwargs, register=None, transforms_only=False, plan_kwargs=None):
    """Run :func:`run_fusion` in the background (registration, then fusion or transforms)."""
    return run_fusion(mosaic, tiles, out, kwargs, register=register, transforms_only=transforms_only,
                      plan_kwargs=plan_kwargs)


# ---------------------------------------------------------------------------
# widget
# ---------------------------------------------------------------------------

def mosaic_widget():
    """Create the ZarrSmith mosaic widget: load raw tiles, show them, fuse them."""
    viewer = current_viewer()
    state = {"mosaic": None, "auto_output": None, "streams": None}

    # ----- console redirection, only while one of our tasks runs -----
    log_section, log_widget = make_log_pane()
    stream = EmittingStream()
    stream.text_written.connect(make_log_appender(log_widget))

    def _capture():
        if state["streams"] is None:
            state["streams"] = (sys.stdout, sys.stderr)
            sys.stdout = sys.stderr = stream

    def _release():
        if state["streams"] is not None:
            sys.stdout, sys.stderr = state["streams"]
            state["streams"] = None

    def _busy(busy: bool):
        state["busy"] = busy
        load_widget.enabled = not busy
        has_mosaic = state["mosaic"] is not None
        show_widget.enabled = has_mosaic and not busy
        fuse_widget.enabled = has_mosaic and not busy
        batch_widget.enabled = has_mosaic and not busy
        if "fields_holder" in ui:
            ui["fields_holder"].setEnabled(has_mosaic and not busy)
        ui["fuse_holder"].setEnabled(has_mosaic and not busy)

    # ----- tile map: click a rectangle to pick or unpick that stack position -----
    def _tile_map():
        if viewer is None or state["mosaic"] is None:
            return None
        return find_tile_map(viewer.layers, state["mosaic"].path)

    def _picked() -> Optional[list]:
        return picked_stack_ids(_tile_map())

    def _clear_layers():
        """Remove every layer except the tile map."""
        keep = _tile_map()
        for layer in [layer for layer in viewer.layers if layer is not keep]:
            viewer.layers.remove(layer)

    def _on_map_mouse(_viewer, event):
        """Click: toggle a tile. Shift (pick) or Ctrl (unpick) + drag: every tile touched by
        the box, drawn while dragging.

        A plain drag pans and Alt + drag zooms, as usual in napari.
        """
        layer = _tile_map()
        active = viewer.layers.selection.active
        modifiers = list(event.modifiers)  # vispy keys, equal to their names
        target = (None if not modifiers else True if modifiers == ["Shift"]
                  else False if modifiers == ["Control"] else "other")  # e.g. Alt + drag zooms
        if (layer is None or not layer.visible or viewer.dims.ndisplay != 2 or event.button != 1
                or target == "other"
                or str(getattr(active, "mode", "pan_zoom")) != "pan_zoom"):  # e.g. painting labels
            return
        press, start = np.asarray(event.pos), np.asarray(event.position)
        moved = False
        yield
        while event.type == "mouse_move":
            moved = moved or np.linalg.norm(np.asarray(event.pos) - press) > _CLICK_TOLERANCE
            if moved and target is not None:  # draw the box and preview the picks
                show_drag_box(viewer, layer, start, event.position)
                refresh_tile_map(layer, boxed_picks(layer, tiles_in_box(layer, start, event.position), target))
            yield
        if target is None:  # plain click toggles; a plain drag was a pan
            if not moved and toggle_tile_at(layer, start) is not None:
                _update_plan()
            return
        show_drag_box(viewer, layer)
        if moved:
            indices = tiles_in_box(layer, start, event.position)
        else:
            index = tile_at(layer, start)
            indices = [] if index is None else [index]
        set_picked(layer, indices, target)
        _update_plan()

    if viewer is not None:
        viewer.mouse_drag_callbacks.append(_on_map_mouse)

    # ----- 1. loading -----
    @magicgui(
        call_button="Load tiles",
        microscope={"choices": [DEFAULT_MOSAIC_READER] + [k for k in MOSAIC_READERS if k != DEFAULT_MOSAIC_READER],
                    "label": "Reader",
                    "tooltip": "micro-reader: every microscope acquisition (Luxendo, Opera, Zeiss, .lif, .nd2, ...), "
                               "with the layout of its microscope found from the path; zarr: a folder of "
                               "OME-Zarr stores."},
        input_path={"widget_type": "FileEdit", "mode": "d", "label": "Acquisition",
                    "tooltip": "Acquisition folder (Luxendo, Opera), .czi file (Zeiss), folder of "
                               "OME-Zarr stores (zarr), or a file of another format micro-reader reads "
                               "(.lif, .nd2, ...), placed at their stage positions."},
        flatfield={"label": "Flat-field correction (Opera)",
                   "tooltip": "Correct the tiles with the flat-field profiles stored by Harmony, "
                              "as in the images stitched by Harmony."},
    )
    def load_widget(microscope=DEFAULT_MOSAIC_READER, input_path: Path = Path(), flatfield: bool = True):
        # a remote address stays text: the FileEdit's Path turns s3://bucket into s3:/bucket
        typed = load_widget.input_path.line_edit.value.strip()
        if is_remote(typed):
            if microscope != "zarr":
                print(f"{typed} is a remote address: only folders of OME-Zarr stores (microscope 'zarr') "
                      "are read remotely. Read raw acquisitions from a local or mounted folder.")
                return
            input_path = typed
        elif not input_path or not (Path(input_path).is_dir() or (
                Path(input_path).is_file() and (is_czi(input_path) or microscope == "micro-reader"))):
            print("Select the acquisition folder or file first.")
            return
        else:
            input_path = Path(input_path)
        _capture()
        print(f"Scanning {input_path} ...")
        reader = MOSAIC_READERS[microscope]
        options = mos.reader_options(reader, flatfield=flatfield)
        worker = _scan_worker(reader, input_path, options)
        _busy(True)

        @worker.returned.connect
        def _done(mosaic):
            state["mosaic"] = mosaic
            state["flatfield"] = options.get("flatfield") if microscope == "micro-reader" else None
            _populate(mosaic, input_path)
            _busy(False)
            _release()

        @worker.errored.connect
        def _failed(err):
            print(f"Loading failed: {err}")
            if isinstance(err, mos.WrongReaderError):
                load_widget.microscope.value = err.detected
                print(f"Reader set to {err.detected}: click Load tiles again.")
            _busy(False)
            _release()

        worker.start()

    def _populate(mosaic, input_path: Path):
        fuse_widget.overwrite.value = False  # asked for one output, not for the next one
        channels, groups, fields = mosaic.channels, group_labels(mosaic), mosaic.fields
        timepoints = mosaic.timepoints
        fuse_widget.timepoints.choices = timepoints
        fuse_widget.timepoints.value = timepoints
        fuse_widget.reference_timepoint.choices = list(timepoints) + [ALL_TIMEPOINTS]
        fuse_widget.reference_timepoint.value = timepoints[0]
        fuse_widget.timepoints.visible = fuse_widget.reference_timepoint.visible = len(timepoints) > 1
        cameras = camera_labels(mosaic)
        state["transforms"] = None  # new tiles, at their stage positions
        state["registered"] = False
        fuse_widget.register_channel.choices = [REGISTER_ALL] + [c for c in channels if c != REGISTER_ALL]
        fuse_widget.register_channel.value = channels[0]
        for name in ("register_cameras", "register_model", "register_channel"):
            getattr(fuse_widget, name).visible = bool(cameras)
        _register_enabled()
        for w in (show_widget, fuse_widget):
            w.cameras.choices = cameras
            w.cameras.value = cameras
            w.cameras.visible = bool(cameras)
            w.channels.choices = channels
            w.groups.choices = groups
            w.groups.value = groups
            w.fields.choices = fields
            w.fields.value = fields[:1]  # tiles of separate fields are not fused together
        show_widget.channels.value = channels[:1]  # one channel keeps napari responsive
        fuse_widget.channels.value = channels
        _follow_channel_names(reset=True)  # this mosaic's channel names, not the previous one's
        labels = all(mos.fusion.tile_data_type(t) == "label" for t in mosaic.tiles)
        # smooth between tiles and between groups; label ids are copied, never blended
        fuse_widget.blend.value = "none" if labels else "sigmoid"
        lo, hi = mosaic.bounding_box()
        print(f"{len(mosaic.tiles)} tiles, channels {channels}, groups {groups}, fields {fields}")
        if labels:
            print("Label tiles: they are fused into a label image, without blending (blend none).")
        if cameras:
            print(f"{len(cameras)} cameras {cameras}: fused into one image, blended along z (the right view "
                  "mirrored back); pick cameras to fuse only some of them. Tick 'Register cameras' to align "
                  "the views on the images first (the stage positions alone leave a jump at the handover).")
        if len(timepoints) > 1:
            print(f"{len(timepoints)} timepoints: {timepoints}. Shown tiles have a time slider, starting on "
                  f"timepoint {timepoints[0]}; every timepoint is fused with the geometry of the reference timepoint.")
        if len(fields) > 1:
            print(f"{len(fields)} separate fields (groups of touching tiles); {fields[0]} is selected, "
                  "fields are fused one at a time:\n" + field_summary(mosaic))
        print("Extent (z, y, x): " + ", ".join(f"{a:.0f}..{b:.0f}" for a, b in zip(lo, hi))
              + f" {mosaic.tiles[0].units}")
        state["input_path"] = input_path
        state["microscope"] = load_widget.microscope.value
        if viewer is not None:
            tile_map = add_tile_map(viewer, mosaic)
            viewer.reset_view()
            print(f"Tile map: {len(tile_map.data)} stack positions, all picked. In the 2D view, click a tile "
                  "to pick or unpick it for showing and fusing; Shift + drag picks, Ctrl + drag unpicks "
                  "every tile touched by a box.")
        _update_output(force=True)
        _update_plan()

    # ----- 2. preview -----
    @magicgui(
        call_button="Show tiles in napari",
        channels={"widget_type": "Select", "choices": [], "allow_multiple": True},
        groups={"widget_type": "Select", "choices": [], "allow_multiple": True},
        cameras={"widget_type": "Select", "choices": [], "allow_multiple": True,
                 "tooltip": "Cameras (opposing views of a MuVi SPIM)."},
        fields={"widget_type": "Select", "choices": [], "allow_multiple": True,
                "tooltip": "Fields: groups of touching tiles (field0, field1, ... by position)."},
        clear_layers={"label": "Remove existing layers", "widget_type": "CheckBox", "value": True,
                      "tooltip": "Remove the layers shown before (the tile map stays)."},
    )
    def show_widget(channels=(), groups=(), cameras=(), fields=(), clear_layers=True):
        mosaic = state["mosaic"]
        _capture()
        try:
            _sync_transforms()
        except (OSError, ValueError, KeyError) as e:
            print(f"Cannot use the transforms file: {e}")
            _release()
            return
        tiles = picked_tiles(mosaic, select_tiles(mosaic, channels, groups, fields, cameras), _picked())
        if not tiles:
            print("No picked tile matches the selected channels, groups, cameras and fields.")
            _release()
            return
        try:
            limits = shown_contrast_limits(viewer.layers, mosaic)  # keep the contrast set by hand
            if clear_layers:
                _clear_layers()
            mosaic.visualize(tiles=tiles, viewer=viewer, contrast_limits=limits)
            for layer in tile_layers(viewer.layers, mosaic.path):  # hiding a tile updates the size estimate
                layer.events.visible.connect(_update_plan)
            tile_map = _tile_map()
            if tile_map is not None:  # on top, so its outlines stay visible and clickable
                tile_map.visible = True
                viewer.layers.move(viewer.layers.index(tile_map), len(viewer.layers))
            viewer.reset_view()
            new = [c for c in dict.fromkeys(t.channel for t in tiles) if c not in limits]
            hint = f"; {', '.join(new)} start(s) at the full data range: set the contrast of one tile" if new else ""
            timepoints = sorted({t.timepoint for t in tiles})
            what = (f"{len(tiles)} tiles" if len(timepoints) < 2 else
                    f"{len(set(series_keys(tiles)))} tile positions over {len(timepoints)} timepoints "
                    f"(from timepoint {timepoints[0]}, scroll with the T slider)")
            print(f"Showing {what} as separate layers (contrast linked per channel{hint}).")
        except Exception as e:
            print(f"Showing tiles failed: {e}")
        finally:
            _release()

    # ----- 3. fusion -----
    @magicgui(
        call_button="Fuse to OME-Zarr",
        channels={"widget_type": "Select", "choices": [], "allow_multiple": True},
        groups={"widget_type": "Select", "choices": [], "allow_multiple": True},
        cameras={"widget_type": "Select", "choices": [], "allow_multiple": True,
                 "tooltip": "Cameras to fuse. The opposing views of a MuVi SPIM are blended along z, each "
                            "camera on the side it images sharply."},
        register_cameras={"label": "Register cameras", "widget_type": "CheckBox", "value": False,
                          "tooltip": "Align the camera views on the images before fusing (about a minute per "
                                     "stack): the transform between the right and the left view is measured "
                                     "around the z centre of the stack, where the fusion hands over from one "
                                     "camera to the other, and applied to the right view. Replaces the "
                                     "positions of a transforms file for the fused tiles; the transforms "
                                     "written with the output record the registration (reuse them as "
                                     "'Transforms' to skip measuring again)."},
        register_model={"label": "Registration model", "choices": list(REGISTER_MODELS), "value": "rigid",
                        "tooltip": "rigid: translation and rotation (the right view is resampled on the left "
                                   "grid). translation: the right view is only moved."},
        register_channel={"label": "Registration channel", "widget_type": "ComboBox", "choices": [REGISTER_ALL],
                          "tooltip": "Reference channel: the transform is measured on it (e.g. a nuclear "
                                     "stain) and applied to every channel. 'all': every channel is "
                                     "registered on its own images. Timepoints follow the reference "
                                     "timepoint ('all': every timepoint registered)."},
        fields={"widget_type": "Select", "choices": [], "allow_multiple": True,
                "tooltip": "Field to fuse: fields are groups of touching tiles. Fields are fused one at a "
                           "time; tiles from several fields are not fused."},
        timepoints={"widget_type": "Select", "choices": [], "allow_multiple": True,
                    "tooltip": "Timepoints to fuse. More than one gives an output with a t axis."},
        reference_timepoint={"label": "Reference timepoint", "widget_type": "ComboBox", "choices": [],
                             "tooltip": "Timepoint whose tiles set the geometry (output size, tile positions, "
                                        "transitions): every timepoint is fused with it. 'all' places every "
                                        "timepoint at its own stage positions instead."},
        tiles_to_fuse={"label": "Tiles to fuse", "choices": list(TILE_MODES), "value": "all tiles",
                       "tooltip": "Tiles whose layer is hidden (or not selected) are not read and stay blank; "
                                  "the output keeps its full size. Tiles that are not shown are fused."},
        skip_all_channels={"label": "Blank in all channels", "widget_type": "CheckBox", "value": False,
                           "tooltip": "Leave a skipped tile's position blank in every channel."},
        projection={"choices": list(_PROJECTIONS), "value": "none (3D)"},
        blend={"choices": list(mos.fusion.BLENDS), "value": "sigmoid"},
        ds_z={"label": "Downsample Z", "min": 1, "max": 256, "value": 1,
              "tooltip": "Downsampling of the tiles while they are read (each output voxel is the mean of a block)."},
        ds_y={"label": "Downsample Y", "min": 1, "max": 256, "value": 1},
        ds_x={"label": "Downsample X", "min": 1, "max": 256, "value": 1},
        crop={"label": "Crop (z/y/x)", "widget_type": "LineEdit", "value": "",
              "tooltip": "Part of the fused output to write, in output voxels (after the downsampling), e.g. "
                         "z=0:100;y=200:900. Empty: all of it."},
        out_dtype={"label": "Output dtype", "choices": list(OUT_DTYPES), "value": "auto",
                   "tooltip": "auto: the tiles' dtype (float32 for blend sum). Labels need an integer dtype."},
        levels={"label": "Resolution levels", "min": 1, "max": 10, "value": 3,
                "tooltip": "Number of pyramid levels of the output. Filled in as zarrsmith fuse chooses: "
                           "until no axis of the coarsest level is above 2048 voxels."},
        pyramid_method={"label": "Method", "choices": list(PYRAMID_METHODS), "value": "auto",
                        "tooltip": "Downsampling of the pyramid levels. auto: mean for intensity images, "
                                   "nearest for labels (mean is refused for labels)."},
        pyramid_z={"label": "Pyramid Z", "min": 1, "max": 16, "value": 2,
                   "tooltip": "Factor between two pyramid levels (z is ignored for projections)."},
        pyramid_y={"label": "Pyramid Y", "min": 1, "max": 16, "value": 2},
        pyramid_x={"label": "Pyramid X", "min": 1, "max": 16, "value": 2},
        ngff={"label": "NGFF", "choices": list(NGFF_FORMATS), "value": "0.5 (zarr v3)",
              "tooltip": "OME-Zarr version: 0.5 (zarr v3, with shards) or 0.4 (zarr v2, no shards)."},
        drop_singleton={"label": "Drop singleton axes", "widget_type": "CheckBox", "value": True,
                        "tooltip": "Leave t, c and z axes of size 1 out of the output."},
        chunk_auto={"label": "auto", "widget_type": "CheckBox", "value": True,
                    "tooltip": "Choose the chunk shape from the output: about the given size (uncompressed), "
                               "1 along t and c, about cubic in micrometers, at most 32 z planes. "
                               "Untick to type it."},
        chunk_mb={"label": "Chunk MB", "widget_type": "FloatSpinBox", "min": 0.25, "max": 1024, "step": 0.25,
                  "value": DEFAULT_CHUNK_MB, "tooltip": "Target uncompressed size of a chunk (auto chunks)."},
        chunk_z={"label": "Chunk Z", "min": 1, "max": 2**16, "value": 32,
                 "tooltip": "Chunk shape (ignored along z for projections); filled in when auto is ticked."},
        chunk_y={"label": "Chunk Y", "min": 1, "max": 2**16, "value": 256},
        chunk_x={"label": "Chunk X", "min": 1, "max": 2**16, "value": 256},
        shards={"label": "Sharding", "choices": ["auto", "none"], "value": "auto",
                "tooltip": "auto: group whole chunks into shard files of at most the given size (zarr v3 only; "
                           "every pyramid level gets its own). none: one file per chunk."},
        shard_mb={"label": "Shard MB", "min": 1, "max": 100000, "value": FUSION_SHARD_MB,
                  "tooltip": "Target uncompressed size of a shard. A fusion worker holds one shard at a time."},
        shard_exclude_axes={"label": "Never merge", "widget_type": "Select", "choices": ["z", "y", "x"],
                            "allow_multiple": True, "value": [],
                            "tooltip": "Axes along which shards never group chunks (t and c never are: "
                                       "the fusion writes one channel of one timepoint at a time)."},
        workers={"label": "Fusion workers (0 = auto)", "min": 0, "max": 128, "value": 0,
                 "tooltip": "Regions (shards) fused in parallel. 0: half of the cores (at most 16), as many "
                            "as fit in half of the free RAM, one shard each."},
        num_workers={"label": "Write threads (0 = auto)", "min": 0, "max": 256, "value": 0,
                     "tooltip": "Threads building the pyramid levels. 0: half of the cores (at most 8), "
                                "reduced so the shards being written fit in half of the free RAM."},
        channel_names={"label": "Channel names", "widget_type": "LineEdit", "value": "",
                       "tooltip": "Names of the output channels, separated by spaces, one per fused channel. "
                                  "Filled in with the selected tile channels (spaces replaced by "
                                  "underscores) until you type names of your own."},
        channel_colors={"label": "Channel colors", "widget_type": "LineEdit", "value": "",
                        "tooltip": "Colours of the output channels (hex codes such as FF00FF or names such as "
                                   "magenta), separated by spaces, one per fused channel. Empty: the default palette."},
        overwrite={"label": "Overwrite output", "widget_type": "CheckBox", "value": False},
        transforms_file={"widget_type": "FileEdit", "mode": "r", "label": "Transforms (optional)",
                         "filter": "*.json",
                         "tooltip": "A .transforms.json written by an earlier fusion (possibly edited): the tiles "
                                    "are placed with its positions instead of the stage positions. Leave empty "
                                    "for the stage positions."},
        transforms_only={"label": "Only write transforms", "widget_type": "CheckBox", "value": False,
                         "tooltip": "Write <output>.transforms.json (the position of every tile) and stop. "
                                    "Every fusion writes this file before fusing."},
        open_result={"label": "Open result when done", "widget_type": "CheckBox", "value": True},
        output_path={"widget_type": "FileEdit", "mode": "d", "label": "Output .ome.zarr"},
    )
    def fuse_widget(
        channels=(),
        groups=(),
        cameras=(),
        register_cameras=False,
        register_model="rigid",
        register_channel=REGISTER_ALL,
        fields=(),
        timepoints=(),
        reference_timepoint=None,
        tiles_to_fuse="all tiles",
        skip_all_channels=False,
        projection="none (3D)",
        blend="sigmoid",
        ds_z=1,
        ds_y=1,
        ds_x=1,
        crop="",
        out_dtype="auto",
        levels=3,
        pyramid_method="auto",
        pyramid_z=2,
        pyramid_y=2,
        pyramid_x=2,
        ngff="0.5 (zarr v3)",
        drop_singleton=True,
        chunk_auto=True,
        chunk_mb=DEFAULT_CHUNK_MB,
        chunk_z=32,
        chunk_y=256,
        chunk_x=256,
        shards="auto",
        shard_mb=FUSION_SHARD_MB,
        shard_exclude_axes=(),
        workers=0,
        num_workers=0,
        channel_names="",
        channel_colors="",
        overwrite=False,
        transforms_file: Path = Path(),
        transforms_only=False,
        open_result=True,
        output_path: Path = Path(),
    ):
        mosaic = state["mosaic"]
        try:
            _sync_transforms()
        except (OSError, ValueError, KeyError) as e:
            print(f"Cannot use the transforms file: {e}")
            return
        tiles = picked_tiles(mosaic, select_tiles(mosaic, channels, groups, fields, cameras), _picked())
        try:
            crop_value = crop_from_text(crop)
        except ValueError as e:
            print(f"Cannot fuse: {e}")
            return
        kwargs = fuse_kwargs(channels=channels, projection=projection, blend=blend, ds_z=ds_z,
                             ds_y=ds_y, ds_x=ds_x, levels=levels,
                             workers=workers, overwrite=overwrite, crop=crop_value, out_dtype=out_dtype)
        skip = _skipped_tiles()
        kwargs["skip"] = skip
        kwargs.update(_time_options())
        kwargs.update(tile_id=mosaic.tile_id, source=str(mosaic.path))
        try:
            plan = mos.plan_fusion(tiles, **{k: kwargs[k] for k in _PLAN_KEYS if k in kwargs},
                                   **_time_options())
        except ValueError as e:
            print(f"Cannot fuse: {e}")
            return
        if plan.error:
            _capture()
            print(f"ERROR: {plan.error}")
            _release()
            return
        try:
            zarr_kwargs, layout = _zarr_kwargs(plan)
            kwargs.update(zarr_kwargs)
            kwargs["workers"] = layout["workers"]
        except ValueError as e:
            if not transforms_only:  # only the transforms are written: the zarr options do not matter
                _capture()
                print(f"Cannot fuse: {e}")
                _release()
                return
        out = Path(output_path)
        _capture()
        register = register_options(register_cameras=register_cameras and _register_shown(),
                                    register_model=register_model, register_channel=register_channel,
                                    reference_timepoint=_time_options().get("reference_timepoint"))
        if register and len({t.camera for t in tiles}) < 2:
            print("Register cameras: the fused tiles come from one camera, nothing to register.")
            register = None
        if transforms_only and not register:
            try:
                path = mos.write_transforms(mos.default_transforms_path(out),
                                            mos.transforms_document(plan, tile_id=mosaic.tile_id,
                                                                    source=str(mosaic.path)))
                print(f"Transforms of {len(plan.tiles)} tiles written to {path} (nothing fused).")
            except OSError as e:
                print(f"Could not write the transforms: {e}")
            finally:
                _release()
            return
        if not transforms_only and not output_allowed(out, overwrite=overwrite, sources=[state["input_path"]]):
            _release()
            return

        if register:
            if state.get("transforms") is not None:
                print("Register cameras: the fused tiles start from their stage positions (the transforms "
                      "file is not used for them).")
            ch = register["reference_channel"]
            on = "every channel on its own" if ch == REGISTER_ALL else (ch or mosaic.channels[0])
            print(f"Registering the camera views ({register['model']}, on {on}) at the camera handover; "
                  "this takes about a minute per stack and channel measured...")
        if transforms_only:
            print(f"Writing the transforms of {len(plan.tiles)} tiles (nothing fused).")
        else:
            print(f"Fusing {len(plan.tiles)} tiles into {out}: {plan.summary()}")
            print(f"OME-Zarr {fuse_widget.ngff.value}: {layout_summary(plan.axes, plan.dtype, layout)}")
        plan_kwargs = {k: kwargs[k] for k in _PLAN_KEYS if k in kwargs}
        plan_kwargs.update(_time_options())
        # all the tiles, not plan.tiles: skipped tiles and the reference timepoint set the geometry
        worker = _fuse_worker(mosaic, tiles, out, kwargs, register=register, transforms_only=transforms_only,
                              plan_kwargs=plan_kwargs)
        if register:
            state["registered"] = True  # the tiles move in place: put them back before the next use
        _busy(True)

        @worker.returned.connect
        def _done(result):
            zm, registrations = result
            for reg in registrations.values():
                print(f"Camera registration: {reg.summary()}")
            _busy(False)
            if transforms_only:
                print(f"Transforms of {len(plan.tiles)} tiles written to {zm} (nothing fused).")
                _release()
                return
            print(f"Fusion completed: {out}")
            _release()
            if open_result:
                _clear_layers()
                # the result opens at its stage position (its NGFF translation), on the tile map,
                # with the display windows of the fusion (visualize applies the stored ones)
                zm.visualize(viewer=viewer)
                show_first_timepoint(viewer, "".join(zm.metadata["axes"]))

        @worker.errored.connect
        def _failed(err):
            print(f"Fusion failed: {err}")
            _busy(False)
            _release()

        worker.start()

    plan_label = QLabel("Load a mosaic to see the output size.")
    plan_label.setWordWrap(True)
    plan_label.setStyleSheet("QLabel { color: #aaaaaa; }")
    plan_warning = QLabel()  # why the plan cannot be fused, in the color of channel_warning
    plan_warning.setWordWrap(True)
    plan_warning.setStyleSheet("QLabel { color: #e8a33d; }")
    plan_warning.setVisible(False)

    def _current_plan():
        mosaic = state["mosaic"]
        if mosaic is None:
            return None
        v = {name: getattr(fuse_widget, name).value for name in
             ("channels", "projection", "blend", "ds_z", "ds_y", "ds_x")}
        _sync_transforms()
        tiles = picked_tiles(mosaic, select_tiles(mosaic, v["channels"], fuse_widget.groups.value,
                                                  fuse_widget.fields.value, fuse_widget.cameras.value), _picked())
        return mos.plan_fusion(
            tiles,
            ds=(v["ds_z"], v["ds_y"], v["ds_x"]),
            projection=_PROJECTIONS[v["projection"]],
            blend=v["blend"],
            channels=list(v["channels"]),
            skip=_skipped_tiles(),
            crop=crop_from_text(fuse_widget.crop.value),
            out_dtype=None if fuse_widget.out_dtype.value == "auto" else fuse_widget.out_dtype.value,
            **_time_options(),
        )

    def _sync_transforms() -> None:
        """Place the tiles with the chosen transforms file, or back at their stage positions
        when it is cleared (only when the choice changed)."""
        mosaic = state["mosaic"]
        choice = transforms_choice(fuse_widget.transforms_file.value)
        # a camera registration (done for one fusion) is undone too: the next fusion measures again;
        # never while a fusion runs (it uses the tiles), e.g. the size estimate refreshed by napari events
        if mosaic is None or state.get("busy") or (choice == state.get("transforms") and not state.get("registered")):
            return
        mosaic.reset_transforms()
        state["transforms"] = None
        state["registered"] = False
        if choice is not None:
            doc = mosaic.apply_transforms(choice)
            state["transforms"] = choice
            print(f"Tiles placed with {choice.name} ({doc.get('method')}, {len(doc['tiles'])} tile(s)).")

    def _zarr_format() -> int:
        return NGFF_FORMATS[fuse_widget.ngff.value]

    def _zarr_layout(plan) -> dict:
        """Chunks, shards and fusion workers of the output of ``plan`` (see :func:`zarr_layout`)."""
        w = fuse_widget
        return zarr_layout(plan, chunk_auto=w.chunk_auto.value,
                           chunk_mb=w.chunk_mb.value, chunk_zyx=(w.chunk_z.value, w.chunk_y.value, w.chunk_x.value),
                           zarr_format=_zarr_format(), shards=w.shards.value, shard_mb=w.shard_mb.value,
                           shard_exclude_axes=tuple(w.shard_exclude_axes.value), workers=w.workers.value)

    def _channel_options(plan) -> tuple:
        """The typed channel names and colours, checked against the fused channels (``ValueError``)."""
        error = channel_error(channel_option_problems(fuse_widget.channel_names.value,
                                                      fuse_widget.channel_colors.value, plan.channels))
        if error:
            raise ValueError(error)
        return (parse_channel_names(fuse_widget.channel_names.value),
                parse_channel_colors(fuse_widget.channel_colors.value))

    def _follow_channel_names(*_, reset=False):
        """Fill in the names of the selected channels (spaces -> underscores) until the user types
        names of their own; ``reset`` (a new mosaic) replaces whatever is there."""
        if reset:
            fuse_widget.channel_names.value = ""
        follow_auto_value(fuse_widget.channel_names, auto_channel_names(fuse_widget.channels.value),
                          state, "auto_channel_names")

    def _check_channel_options(*_):
        """Warn, while typing, about channel names or colours that the fusion would refuse."""
        problems = channel_option_problems(fuse_widget.channel_names.value, fuse_widget.channel_colors.value,
                                           list(fuse_widget.channels.value))
        text = channel_warning_text(problems)
        channel_warning.setText(text)
        channel_warning.setVisible(bool(text))
        for name, messages in problems.items():
            getattr(fuse_widget, name).native.setStyleSheet(
                "QLineEdit { border: 1px solid #e8a33d; }" if messages else "")
        return problems

    channel_warning = QLabel()
    channel_warning.setWordWrap(True)
    channel_warning.setStyleSheet("QLabel { color: #e8a33d; }")
    channel_warning.setVisible(False)

    def _zarr_kwargs(plan) -> tuple:
        """``(fuse_tiles options from the additional parameters, zarr layout)``; ``ValueError``
        for channel names or colours that cannot be used, or a pyramid method refused for the data."""
        from zarrsmith.utils.downsampling import resolve_downsampling_method

        w = fuse_widget
        names, colors = _channel_options(plan)
        method = None if w.pyramid_method.value == "auto" else w.pyramid_method.value
        resolve_downsampling_method(method, plan.data_type)  # e.g. mean for labels: refused before fusing
        layout = _zarr_layout(plan)
        options = write_options(layout, zarr_format=_zarr_format(), shard_mb=w.shard_mb.value,
                                drop_singleton=w.drop_singleton.value, num_workers=w.num_workers.value)
        kwargs = {"downscale_factor": (w.pyramid_z.value, w.pyramid_y.value, w.pyramid_x.value), **options}
        if method is not None:
            kwargs["pyramid_method"] = method
        if names:
            kwargs["channel_names"] = names
        if colors:
            kwargs["channel_colors"] = colors
        return kwargs, layout

    def _show_chunks(plan, layout) -> None:
        """Fill in the chunk shape chosen automatically, and lock what does not apply."""
        w = fuse_widget
        auto = bool(w.chunk_auto.value)
        flat = "z" not in plan.axes
        if auto:
            state["syncing_chunks"] = True
            try:
                sizes = dict(zip(plan.axes, layout["chunks"]))
                for ax in "yx" if flat else "zyx":
                    getattr(w, f"chunk_{ax}").value = sizes[ax]
            finally:
                state["syncing_chunks"] = False
        w.chunk_mb.enabled = auto
        w.chunk_y.enabled = w.chunk_x.enabled = not auto
        w.chunk_z.enabled = not auto and not flat
        w.pyramid_z.enabled = not flat

    def _show_levels(plan) -> None:
        """Fill in the number of pyramid levels zarrsmith fuse would choose, unless the user typed one
        (the field then no longer holds the value filled in last)."""
        from zarrsmith.mosaic_manager.fusion import default_fusion_levels

        w = fuse_widget
        if state.get("auto_levels") not in (None, w.levels.value):
            return
        levels = min(w.levels.max, default_fusion_levels(plan, (w.pyramid_z.value, w.pyramid_y.value,
                                                                 w.pyramid_x.value)))
        state["syncing_chunks"] = True  # filled in here: no new plan
        try:
            w.levels.value = levels
        finally:
            state["syncing_chunks"] = False
        state["auto_levels"] = levels

    def _sharding_enabled(*_):
        """Shards are a zarr v3 (NGFF 0.5) feature."""
        w = fuse_widget
        v3 = _zarr_format() == 3
        w.shards.enabled = v3
        w.shard_mb.enabled = w.shard_exclude_axes.enabled = v3 and w.shards.value == "auto"

    def _time_options() -> dict:
        """Timepoint options of the fusion (none for a mosaic with a single timepoint)."""
        if len(state["mosaic"].timepoints) < 2:
            return {}
        return {"timepoints": list(fuse_widget.timepoints.value),
                "reference_timepoint": fuse_widget.reference_timepoint.value}

    def _skip_ids() -> list:
        mode = TILE_MODES[fuse_widget.tiles_to_fuse.value]
        if viewer is None or mode is None or state["mosaic"] is None:
            return []
        return skipped_tile_ids(viewer.layers, viewer.layers.selection, state["mosaic"].path, mode,
                                fuse_widget.skip_all_channels.value)

    def _skipped_tiles() -> list:
        ids = _skip_ids()
        return state["mosaic"].tiles_by_ids(ids) if ids else []

    def _update_plan(*_):
        if state.get("syncing_chunks"):  # the chunk shape being filled in by this function
            return
        try:
            plan = _current_plan()
        except (ValueError, KeyError, OSError) as e:
            plan_label.setText(f"Output: {e}")
            plan_warning.setVisible(False)
            return
        # Tiles from separate fields: shown in the warning color, like badly formatted channel options.
        plan_warning.setText(f"ERROR: {plan.error}" if plan is not None and plan.error else "")
        plan_warning.setVisible(bool(plan_warning.text()))
        if plan is not None:
            note = ""
            if _register_shown() and fuse_widget.register_cameras.value and len(fuse_widget.cameras.value) > 1:
                note = (f"; camera views registered on the images first ({fuse_widget.register_model.value}, "
                        "about a minute per stack)")
            text = f"Output: {plan.summary(with_error=False)}{note}"
            if not plan.error:
                try:
                    layout = _zarr_layout(plan)
                    _show_chunks(plan, layout)
                    _show_levels(plan)
                    text += f"\nZarr: {layout_summary(plan.axes, plan.dtype, layout)}"
                except (ValueError, KeyError) as e:  # the estimate must never break the widget
                    text += f"\nZarr: cannot estimate ({e})"
            plan_label.setText(text)

    def _register_shown() -> bool:
        """The registration options are offered (the mosaic has several cameras)."""
        return not fuse_widget.register_cameras.native.isHidden()

    def _register_enabled(*_):
        on = bool(fuse_widget.register_cameras.value)
        fuse_widget.register_model.enabled = fuse_widget.register_channel.enabled = on

    def _update_output(*_, force=False):
        if "input_path" not in state:
            return
        chosen = list(fuse_widget.fields.value)
        several = state["mosaic"] is not None and len(state["mosaic"].fields) > 1
        new = default_output(state["input_path"], _PROJECTIONS[fuse_widget.projection.value],
                             (fuse_widget.ds_z.value, fuse_widget.ds_y.value, fuse_widget.ds_x.value),
                             chosen[0] if several and len(chosen) == 1 else None)
        # Follow the parameters until the user types a path of their own.
        if force or Path(fuse_widget.output_path.value) == state["auto_output"]:
            fuse_widget.output_path.value = new
            state["auto_output"] = new

    for name in ("channels", "groups", "cameras", "fields", "timepoints", "reference_timepoint", "tiles_to_fuse",
                 "skip_all_channels", "projection", "blend", "ds_z", "ds_y", "ds_x", "crop", "out_dtype",
                 "transforms_file",
                 "register_cameras", "register_model", "ngff", "chunk_auto", "chunk_mb", "chunk_z", "chunk_y",
                 "chunk_x", "shards", "shard_mb", "shard_exclude_axes", "workers"):
        getattr(fuse_widget, name).changed.connect(_update_plan)
    fuse_widget.register_cameras.changed.connect(_register_enabled)
    fuse_widget.ngff.changed.connect(_sharding_enabled)
    fuse_widget.shards.changed.connect(_sharding_enabled)
    fuse_widget.channels.changed.connect(_follow_channel_names)
    for name in ("channel_names", "channel_colors", "channels"):
        getattr(fuse_widget, name).changed.connect(_check_channel_options)
    if viewer is not None:
        viewer.layers.selection.events.changed.connect(_update_plan)
        viewer.layers.events.removed.connect(_update_plan)

    # ----- 4. batch CSV export (run later with zarrsmith fuse --batch) -----
    @magicgui(
        call_button="Append to batch CSV",
        # Save dialog: browse to a folder and type a new name (or pick an existing CSV).
        batch_csv_path={"widget_type": "FileEdit", "mode": "w", "label": "Batch CSV",
                        "filter": "CSV files (*.csv)", "nullable": True,
                        "tooltip": "CSV file the fusion is appended to (created if missing)."},
    )
    def batch_widget(batch_csv_path: Optional[Path] = None):
        _append_row(batch_csv_path)

    def _append_row(batch_csv_path, output=None) -> bool:
        """Append the fusion set in the widget to the batch CSV (to ``output`` if given)."""
        if not batch_csv_path or Path(batch_csv_path).is_dir():
            _capture()
            print("ERROR: choose a batch CSV file first (Choose file...). The row is not appended.")
            _release()
            return False
        mosaic = state["mosaic"]
        values = {name: getattr(fuse_widget, name).value for name in
                  ("channels", "groups", "cameras", "fields", "projection", "blend", "ds_z", "ds_y", "ds_x",
                   "crop", "out_dtype", "levels", "workers", "overwrite", "transforms_only", "pyramid_method",
                   "pyramid_z",
                   "pyramid_y", "pyramid_x", "ngff", "drop_singleton", "shard_mb", "num_workers")}
        values["transforms"] = fuse_widget.transforms_file.value
        if _register_shown():  # only for a mosaic with several cameras
            values.update({name: getattr(fuse_widget, name).value
                           for name in ("register_cameras", "register_model", "register_channel")})
        values.update(_time_options())
        try:
            plan = _current_plan()
        except (ValueError, KeyError, OSError):
            plan = None  # e.g. no tile picked: zarrsmith fuse reports it when the row runs
        if plan is not None and plan.error:
            _capture()
            print(f"ERROR: {plan.error} The row is not appended.")
            _release()
            return
        if plan is not None:
            try:
                _, layout = _zarr_kwargs(plan)
                values["channel_names"], values["channel_colors"] = _channel_options(plan)
            except ValueError as e:
                _capture()
                print(f"ERROR: {e} The row is not appended.")
                _release()
                return
            # the chunks the fusion would use now; the workers stay as typed (0: zarrsmith fuse
            # chooses them with the same rule, on the machine that runs the batch)
            values["layout"] = layout
        skip_ids = _skip_ids()
        row = batch_row(input_path=state["input_path"], microscope=state["microscope"],
                        output=output or fuse_widget.output_path.value, values=values,
                        all_groups=group_labels(mosaic), skip_ids=skip_ids, picked=_picked(),
                        all_stacks={stack_id(mosaic, t) for t in mosaic.tiles}, all_fields=mosaic.fields,
                        flatfield=state.get("flatfield"), all_timepoints=mosaic.timepoints,
                        all_cameras=camera_labels(mosaic))
        _capture()  # print into this widget's log, not wherever sys.stdout points
        try:
            # An output the CSV already writes to: ask, and add it as _1, _2... on Yes.
            if not confirm_batch_output(batch_csv_path, row):
                return False
            if not output_allowed(row["output"], overwrite=values["overwrite"], sources=[state["input_path"]]):
                return False
            path = append_batch_csv(batch_csv_path, row, MOSAIC_BATCH_COLUMNS)
            only = f", {len(row['tiles'].split())} picked stack position(s)" if row["tiles"] else ""
            blank = f", {len(skip_ids)} tile id(s) left blank" if skip_ids else ""
            print(f"Appended {Path(row['output']).name} to {path}{only}{blank}. Run it with:\n"
                  f"  zarrsmith fuse --batch \"{path}\"")
            return True
        except OSError as e:
            print(f"Could not write the batch CSV: {e}")
            return False
        finally:
            _release()

    def _append_each_field(*_):
        """One batch row per selected field (fields are fused one at a time), each with its
        own output: the automatic name of that field, or the typed path with ``_<field>``."""
        chosen = list(fuse_widget.fields.value)
        if state["mosaic"] is None or not chosen:
            _capture()
            print("ERROR: select the fields to append under Fields.")
            _release()
            return
        csv = batch_widget.batch_csv_path.value
        typed = fuse_widget.output_path.value
        own_path = state["auto_output"] is None or not same_path(typed, state["auto_output"])
        appended = 0
        try:
            for field in chosen:
                fuse_widget.fields.value = (field,)  # the plan and the automatic name follow
                output = None
                if own_path:
                    parent, stem, suffix = split_zarr_name(typed)
                    output = parent / f"{stem}_{field}{suffix or '.zarr'}"
                appended += bool(_append_row(csv, output=output))
        finally:
            fuse_widget.fields.value = tuple(chosen)
        _capture()
        print(f"Appended {appended} of {len(chosen)} field(s) to the batch CSV.")
        _release()
    for name in ("projection", "ds_z", "ds_y", "ds_x", "fields"):
        getattr(fuse_widget, name).changed.connect(_update_output)

    enable_drag_and_drop(load_widget.input_path, folder_of)
    enable_drag_and_drop(fuse_widget.output_path,
                         lambda p: output_for_drop(p, fuse_widget.output_path.value))

    # ----- layout -----
    ui = {}
    for w in (show_widget, fuse_widget):
        w.channels.native.setMaximumHeight(64)
        w.groups.native.setMaximumHeight(48)
        w.cameras.native.setMaximumHeight(48)
        w.cameras.visible = False  # until a mosaic with several cameras is loaded
        w.fields.native.setMaximumHeight(48)
        w.native.layout().setSpacing(2)
        w.native.layout().setContentsMargins(0, 0, 0, 0)

    for name in ("register_cameras", "register_model", "register_channel"):
        getattr(fuse_widget, name).visible = False  # until a mosaic with several cameras is loaded
    _register_enabled()
    fuse_widget.timepoints.native.setMaximumHeight(48)
    fuse_widget.timepoints.visible = fuse_widget.reference_timepoint.visible = False  # until a timelapse is loaded

    # ----- additional parameters: collapsed rows of related controls, under the blend -----
    fw = fuse_widget
    advanced_rows = [
        compact_row(fw, "Downsample", ("Z", "ds_z"), ("Y", "ds_y"), ("X", "ds_x")),
        compact_row(fw, "Pyramid", ("Levels", "levels"), ("Method", "pyramid_method")),
        compact_row(fw, "Pyramid factor", ("Z", "pyramid_z"), ("Y", "pyramid_y"), ("X", "pyramid_x")),
        compact_row(fw, "Format", ("NGFF", "ngff"), (None, "drop_singleton")),
        compact_row(fw, "Chunks", (None, "chunk_auto"), ("MB", "chunk_mb")),
        compact_row(fw, "Chunk shape", ("Z", "chunk_z"), ("Y", "chunk_y"), ("X", "chunk_x")),
        compact_row(fw, "Sharding", (None, "shards"), ("MB", "shard_mb")),
        compact_row(fw, "Never merge", (None, "shard_exclude_axes")),
        compact_row(fw, "Threads", ("Fusion", "workers"), ("Write", "num_workers")),
        compact_row(fw, "Ch. names", (None, "channel_names")),
        compact_row(fw, "Ch. colors", (None, "channel_colors")),
    ]
    fw.shard_exclude_axes.native.setMaximumHeight(56)
    fw.channel_names.native.setPlaceholderText("tile channel names, e.g. GFP Alexa_488")
    fw.channel_colors.native.setPlaceholderText("default palette, e.g. magenta 00FF00")
    advanced_button = make_collapsible_toggle("Additional parameters", advanced_rows)
    fuse_layout = fw.native.layout()
    index = fuse_layout.indexOf(fw.blend.native.parent()) + 1
    for offset, row_widget in enumerate([advanced_button] + advanced_rows):
        fuse_layout.insertWidget(index + offset, row_widget)
    for row_widget in advanced_rows:
        row_widget.setVisible(False)
    _sharding_enabled()

    fuse_button = fuse_widget._call_button.native
    fuse_widget.native.layout().removeWidget(fuse_button)
    ui["fuse_holder"] = make_button_holder(fuse_button)

    container = QWidget()
    layout = QVBoxLayout(container)
    layout.setSpacing(6)
    layout.setContentsMargins(4, 4, 4, 4)
    layout.addWidget(make_section(make_title("Mosaic loading:"), load_widget.native))
    layout.addWidget(make_section(make_title("Show tiles:"), show_widget.native))
    layout.addWidget(make_section(make_title("Fuse to OME-Zarr:"), fuse_widget.native, plan_label, plan_warning,
                                  channel_warning, ui["fuse_holder"]))
    batch_widget.native.layout().setContentsMargins(0, 0, 0, 0)
    fields_button = QPushButton("Append each selected field")
    fields_button.setToolTip("One row per field selected under Fields, each with its own output, "
                             "instead of clicking Append once per field.")
    fields_button.clicked.connect(_append_each_field)
    ui["fields_holder"] = make_button_holder(fields_button)
    layout.addWidget(make_section(make_title("Batch CSV export:"), batch_widget.native, ui["fields_holder"]))
    layout.addStretch(1)

    _busy(False)
    dock = compose_dock(container, bottom=log_section)
    # exposed for tests
    dock.load_widget, dock.show_widget, dock.fuse_widget = load_widget, show_widget, fuse_widget
    dock.batch_widget = batch_widget
    dock.append_each_field = _append_each_field
    dock.plan_label, dock.state, dock.populate = plan_label, state, _populate
    dock.advanced_button, dock.advanced_rows = advanced_button, advanced_rows
    dock.channel_warning = channel_warning
    dock.plan_warning = plan_warning
    return dock
