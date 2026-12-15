from __future__ import annotations

import json
import os
import shlex
import sys
import warnings
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import pandas as pd

import zarrsmith.microscope_manager as mm
from zarrsmith.utils.axes import UNRECORDED_SCALE_KEY, metadata_axes, metadata_axis_size
from zarrsmith.utils.chunks import (default_chunk_size, default_num_levels, layout_summary, level0_layout,
                                    output_summary_line)
from zarrsmith.utils.downsampling import normalize_spatial_factor
from zarrsmith.utils.labels import resolve_channel
from zarrsmith.utils.ngff import DEFAULT_COMPRESSOR, DEFAULT_SHARD_TARGET_MB
from zarrsmith.utils.output_path import has_content, output_refusal
from zarrsmith.utils.provenance import parameters_of, records
from zarrsmith.utils.remote import is_remote
from zarrsmith.cli.__arguments import (
    _parse_arguments,
    parse_bool,
    parse_color,
    parse_downscale_factor,
    parse_write_regions,
    parse_shard_exclude_axes_spec,
    parse_shards_spec,
    parse_subset_spec,
)


def _dataset_size_mb(metadata):
    dtype = np.dtype(metadata.get("dtype", "uint16"))
    nbytes = dtype.itemsize
    for size in metadata["size"][0]:
        nbytes *= int(size)
    return nbytes / 1024 / 1024


def _check_chunk_size(chunk_size, metadata):
    """Return ``chunk_size`` as a tuple, or raise if it does not have one value per dataset axis."""
    axes = metadata_axes(metadata)
    chunk_size = tuple(int(c) for c in chunk_size)
    if len(chunk_size) != len(axes):
        raise ValueError(
            f"chunk_size={chunk_size} has {len(chunk_size)} values, but the dataset has "
            f"{len(axes)} axes ({axes}, shape {tuple(metadata['size'][0])}). "
            f"Provide one chunk size per axis, in {axes.upper()} order."
        )
    return chunk_size


def _present(value):
    return not (
        pd.isna(value)
        or (isinstance(value, str) and value.strip() == "")
        or value == "-1"
    )


def _normalize_shards(value):
    """Normalize a `shards` CLI/CSV/kwarg value into ``None``, ``"auto"`` or a tuple."""
    if value is None:
        return None
    if isinstance(value, str):
        return parse_shards_spec(value)
    if isinstance(value, (list, tuple)):
        return parse_shards_spec(value)
    raise TypeError(
        f"shards must be 'auto', a shard shape, or None; got {value!r}."
    )


def _compression_kwargs(compressor, compressor_level) -> Dict[str, Any]:
    """``to_zarr`` options from a `compressor` CLI/CSV/kwarg value; ``"none"`` or ``None`` is uncompressed."""
    if isinstance(compressor, str):
        compressor = compressor.strip().lower()
    kwargs: Dict[str, Any] = {"compressor": None if compressor == "none" else compressor}
    if compressor_level is not None:
        kwargs["compressor_level"] = int(compressor_level)
    return kwargs


def _normalize_shard_exclude_axes(value):
    """Normalize a `shard_exclude_axes` CLI/CSV/kwarg value into ``None`` or a tuple."""
    if value is None:
        return None
    if isinstance(value, (str, list, tuple)):
        return parse_shard_exclude_axes_spec(value)
    raise TypeError(
        f"shard_exclude_axes must be a sequence of axis names, 'none', or None; got {value!r}."
    )


def _normalize_subset(value):
    """Normalize a subset specification from the CLI or a batch CSV."""
    if value is None:
        return None
    if isinstance(value, dict):
        return {str(k).upper(): v for k, v in value.items()}
    if isinstance(value, str):
        parsed = parse_subset_spec(value)
        return None if parsed is None else parsed
    raise TypeError(
        "subset must be either a dict of axis selections or a compact subset string"
    )

def _channel_indices(selection, names: List[str]):
    """A ``--subset c=`` selection with channel names replaced by their indices in ``names``
    (as the napari converter selects channels by name); other selections are returned as they are."""
    if isinstance(selection, str):
        selection = [selection]
    if not isinstance(selection, list) or not any(isinstance(v, str) for v in selection):
        return selection
    indices = []
    for value in selection:
        if isinstance(value, str):
            if value not in names:
                raise ValueError(f"--subset c: no channel named {value!r}; the channels are {list(names)}.")
            indices.append(list(names).index(value))
        else:
            indices.append(int(value))
    return indices


#: How the refusals of the CLI say to allow overwriting.
_OVERWRITE_HINT = "pass --overwrite (or fill the overwrite column of a --batch CSV)"


def _refuse_output(zarr_path, *, overwrite, input_path=None) -> None:
    """Stop before any work is done if ``zarr_path`` must not be written to."""
    refusal = output_refusal(zarr_path, overwrite=bool(overwrite), sources=[input_path], hint=_OVERWRITE_HINT)
    if refusal is not None:
        raise FileExistsError(refusal)


def _report_output_path(zarr_path, *, overwrite, input_path=None) -> None:
    """For a dry run: say whether the real run would be refused at ``zarr_path``, instead of stopping."""
    refusal = output_refusal(zarr_path, overwrite=bool(overwrite), sources=[input_path], hint=_OVERWRITE_HINT)
    if refusal is not None:
        print(f"NOTE (dry run): the real run would stop here: {refusal}")


def _print_dry_run(zarr_path, output_line: str, layout_line: str, num_levels, extra: str = "") -> None:
    """The recap of ``--dry_run``: the lines the napari widgets show; nothing is written."""
    n = int(num_levels)
    print(f"\n--->Dry run: nothing written to {zarr_path}")
    print(f"Output: {output_line}{extra}")
    print(f"Zarr: {layout_line}, {n} pyramid level{'s' if n != 1 else ''}")


def _warn_rows_skipped(skipped: List[str]) -> None:
    """Recap the rows of a batch that were not run because of what is at their output."""
    if skipped:
        print(f"WARNING: {len(skipped)} row(s) skipped, nothing was written for them: {', '.join(skipped)}",
              file=sys.stderr)


def _resolve_zarr_manager(input_path: str, microscope: Optional[str] = None):
    """Resolve a manager class from an explicit microscope name or by inspecting the path."""
    names = ", ".join(f'"{key}"' for key in mm.READERS)
    if _present(microscope):
        key = str(microscope).strip().lower()
        if key not in mm.READERS:
            raise TypeError(f'Microscope {microscope} not recognized. Should be one of {names}.')
        return mm.READERS[key], key
    found = mm.detect_reader(input_path)
    if found is None:
        raise TypeError(
            'Could not auto-detect the microscope from the input path. '
            f'Pass --microscope explicitly with one of {names}.'
        )
    return found

@records("Convert to OME-Zarr", "Conversion")
def zarr_convert(
    input_path, 
    zarr_path, 
    microscope: Optional[str] = None, 
    max_size : Optional[float] = None,
    chunk_size : Optional[List[int]] = None,
    scene_index : Optional[int] = None,
    channel_names : Optional[List[str]] = None,
    channel_colors : Optional[List[str]] = None,
    zarr_format : Optional[int] = 3,
    downscale_factor: Optional[int] = 2,
    num_levels: Optional[int] = None,
    method: Optional[str] = None,
    subset: Optional[dict] = None,
    shards: Optional[Any] = "auto",
    shard_target_mb: Optional[float] = None,
    shard_exclude_axes: Optional[Any] = None,
    compressor: Optional[str] = DEFAULT_COMPRESSOR,
    compressor_level: Optional[int] = None,
    drop_singleton: Optional[bool] = True,
    num_workers: Optional[int] = None,
    overwrite: Optional[bool] = False,
    dry_run: bool = False,
):
    """Helper function for CLI to convert a dataset to zarr given some parameters.

    Parameters
    ----------
        input_path : str
            Input path for the data to be converted.
        zarr_path : str
            Output .zarr path.
        microscope : str
            Microscope used to acquire input data.
            One of \"luxendo\", \"opera\", \"viventis\", \"zeiss\", \"evident\", \"zarrv04\", \"zarr\".
        max_size : Optional[float]
            Max chunk size in MB. \n
            Default: None (about 4 MB, about cubic in micrometers, at most 32 z planes,
            see zarrsmith.utils.chunks.default_chunk_size)
        chunk_size : Optional[List[int]]
            Chunk size in TCZYX format, or whatever axes are present in the dataset.
            Default: None
        scene_index : Optional[int]
            Scene index for .czi and .vsi files. \n
            Default: None (the first scene)
        channel_names : Optional[List[str]]
            Name of channels.\n
            Example: \"-cn bf gfp rfp\"\n
            Default: None
        channel_colors : Optional[List[str]]
            Colors of channels (hex or matplotlib color name)\n
            Example: \"-cc 0000FF cyan 00ff00\")\n
            Default: None
        zarr_format : Optional[int]
            Output zarr format. Zarr v2 maps to NGFF 0.4 and Zarr v3 maps to NGFF 0.5.\n
            Default: 3
        downscale_factor : Optional[int]
            Pyramid downsampling factor.\n
            Example: \"-df 1 2 2\")\n
            Default: 2
        num_levels : Optional[int]
            Number of pyramid levels.\n
            Example: \"-nl 3\")\n
            Default: None
        method : Optional[str]
            Downsampling method of the pyramid levels: "mean", "nearest" or "mode".\n
            Example: \"-me nearest\"\n
            Default: None (mean for intensity data, nearest for labels)
        subset : Optional[dict]
            Axis subset to apply before chunk selection and pyramid generation.\n
            Example: "--subset y=10:100:2;x=20:80"\n
            Default: None
        shards : Optional[str | List[int]]
            Zarr v3 sharding for the output.

            "auto" sizes shards automatically; a shape (matching the dataset's
            axes) requests that shard shape explicitly; "none" disables sharding.
            With zarr_format=2 sharding is set to none with a warning.

            Example: \"-sh auto\", \"-sh 1 1 8 2160 4096\" or \"-sh none\"

            Default: "auto"
        shard_target_mb : Optional[float]
            Target uncompressed shard size in MB, used when shards="auto".\n
            Default: 1024 (zarrsmith's own default; unset here means "let zarrsmith choose")
        shard_exclude_axes : Optional[List[str]]
            Axes that shards="auto" never merges chunks along.\n
            Example: \"-sea t c\" (default) or \"-sea none\" to allow every axis to merge.\n
            Default: None (falls back to zarrsmith's own default of t, c)
        compressor : Optional[str]
            Codec of the output: "blosc" (Blosc with zstd and byte shuffle), "gzip"
            (zarr_format 2 only), or "none" or None for uncompressed chunks.\n
            Example: \"-cp none\"

            Default: "blosc"
        compressor_level : Optional[int]
            Compression level, 0 to 9.\n
            Default: None (falls back to zarrsmith's own default of 1)
        drop_singleton : Optional[bool]
            Remove singleton t/c/z axes from the output dataset.\n
            Example: \"-ds false\" to keep them.\n
            Default: True
        num_workers : Optional[int]
            Number of threads used to write the zarr in parallel.

            Example: \"-nw 4\"

            Default: None (half of the available cores, capped at 8)
        overwrite : Optional[bool]
            Replace ``zarr_path`` if it is an existing Zarr store. Otherwise an existing
            non-empty output raises ``FileExistsError``, before anything is read.

            Default: False
        dry_run : bool
            Print the output, its chunks, shards and pyramid levels (as the napari
            widget shows them) and return without writing anything.

            Default: False
    """
    if dry_run:
        _report_output_path(zarr_path, overwrite=overwrite, input_path=input_path)
    else:
        _refuse_output(zarr_path, overwrite=overwrite, input_path=input_path)

    manager, resolved_microscope = _resolve_zarr_manager(input_path, microscope)
    print(f'\n--->Using manager: {manager.__name__} ({resolved_microscope})')

    downscale_factor = _int_triplet(downscale_factor, default=(2, 2, 2))
    
    # --- Figure out chunks dimensions ---
    if resolved_microscope.lower() in ("zeiss", "evident"):
        dataset = manager(path=input_path, scene_index=0 if scene_index is None else scene_index)
    else:
        dataset = manager(path=input_path)
        
    # --- Show metadata summary ---
    print("\n--->Input dataset")
    for i in dataset.metadata:
        print(f"{i.upper()}: {dataset.metadata[i]}")
    print("CHUNK SIZE:", dataset.chunks)
    print("DATASET SIZE (MB):", _dataset_size_mb(dataset.metadata))

    subset_kwargs = _normalize_subset(subset)
    if subset_kwargs and "C" in subset_kwargs:
        subset_kwargs["C"] = _channel_indices(subset_kwargs["C"], list(dataset.metadata.get("channel_names") or []))
    if subset_kwargs:
        print(f"\n--->Applying subset: {subset_kwargs}")
        dataset.subset_dataset(**subset_kwargs, rebuild_pyramid=False)
        print("\n--->Dataset after subsetting")
        for i in dataset.metadata:
            print(f"{i.upper()}: {dataset.metadata[i]}")
        print("DATASET SIZE (MB):", _dataset_size_mb(dataset.metadata))
        
    # --- Select chunk size ---
    print("\n--->Select chunks.")
    if chunk_size is not None:
        chunk_size = _check_chunk_size(chunk_size, dataset.metadata)
        print(f"\tUsing user-provided chunk size: {chunk_size} ({metadata_axes(dataset.metadata)})")
        size_mb = _dataset_size_mb(dataset.metadata) * np.prod(chunk_size) / np.prod(dataset.metadata["size"][0])
        n_chunks = {ax: int(np.ceil(size / chunk)) for ax, size, chunk in zip(metadata_axes(dataset.metadata), dataset.metadata["size"][0], chunk_size)}
    else:
        chunk_size, size_mb, n_chunks = default_chunk_size(dataset.metadata, max_size)
        print(f"\tUsing max_size={max_size if max_size is not None else 'default'} MB to select chunk size.")

    print(f"Chunk size: {chunk_size}, {size_mb} MB.")
    print(f"N chunks: {n_chunks}.")

    dataset.data = [
        arr.rechunk(chunk_size) if arr.ndim == len(chunk_size) else arr
        for arr in dataset.data
    ]
    dataset.metadata["chunksize"] = [tuple(arr.chunksize) for arr in dataset.data]
    if hasattr(dataset, "chunks"):
        dataset.chunks = chunk_size

    # --- Build pyramid ---
    print("\n--->Selected pyramidal layers, lower layer should have dims<2048")
    if num_levels is None:
        num_levels = default_num_levels(dataset.metadata, downscale_factor)
    print(f"Number of levels: {num_levels}.")
    print(f"Downsampling method: {method or 'default (mean for intensity, nearest for labels)'}.")

    dataset.build_pyramid(
        num_levels=num_levels, 
        downscale_factor=downscale_factor,
        method=method,
    )

    # --- Modify metadata according to optional parameters ---
    
    # Metadata format:
    # metadata = {
    #         # "size": [(size_t, size_c, size_z, size_y, size_x)], # can't change
    #         # "scales": scales, # can't change
    #         # "units": units, # can't change
    #         # "time_increment": time_increment, # can't change
    #         # "time_increment_unit": time_unit, # can't change
    #         "channel_names": channel_names,
    #         "channel_colors": channel_colors,
    #         # "dtype": pixels.attrib.get("Type", "uint16"), # can't change
    #         # "axes": "tczyx" # can't change
    #     }

    print("\n--->Updating metadata to selected channel_names and channel_colors")
    metadata = {}
    if channel_names:
        if "c" not in metadata_axes(dataset.metadata):
            raise TypeError("channel_names were provided, but the dataset has no channel axis.")
        n_ch = metadata_axis_size(dataset.metadata, "c")
        if len(channel_names)!=n_ch:
            raise TypeError(f"Length of channel_names={channel_names} does not match dataset channels of length={n_ch}.")
        metadata["channel_names"] = channel_names
        if channel_colors:
            if len(channel_colors)!=n_ch:
                raise TypeError(f"Length of channel_colors={channel_colors} does not match dataset channels of length={n_ch}.")
            metadata["channel_colors"] = channel_colors
    dataset.update_metadata(metadata)

    print("\n--->Updating metadata to selected zarr_format and downscale_factor")
    ngff_version = '0.4' if int(zarr_format) == 2 else '0.5'

    # --- Resolve sharding options ---
    shards = _normalize_shards(shards)
    shard_exclude_axes = _normalize_shard_exclude_axes(shard_exclude_axes)
    drop_singleton = True if drop_singleton is None else parse_bool(drop_singleton)
    to_zarr_kwargs = {
        "zarr_format": int(zarr_format),
        "ngff_version": ngff_version,
        "drop_singleton": drop_singleton,
        "shards": shards,
        "overwrite": bool(overwrite),
        **_compression_kwargs(compressor, compressor_level),
    }
    if num_workers is not None:
        to_zarr_kwargs["num_workers"] = int(num_workers)
    if shards is not None:
        if shard_target_mb is not None:
            to_zarr_kwargs["shard_target_mb"] = float(shard_target_mb)
        if shard_exclude_axes is not None:
            to_zarr_kwargs["shard_exclude_axes"] = shard_exclude_axes

    # --- Show metadata summary ---
    print("\n--->Input dataset after adjustments")
    for i in dataset.metadata:
        print(f"{i.upper()}: {dataset.metadata[i]}")
    print(f"CHUNK SIZE: {dataset.chunks} , {size_mb} MB.")
    print(f"N CHUNKS: {n_chunks}.")
    print(f"PYRAMID LEVELS: {num_levels}.")
    print(f"ZARR FORMAT: {zarr_format}, NGFF VERSION: {ngff_version}.")
    print(f"COMPRESSOR: {to_zarr_kwargs['compressor']}, LEVEL: {to_zarr_kwargs.get('compressor_level', '(zarrsmith default: 1)')}.")
    print(f"DROP_SINGLETON: {drop_singleton}.")
    print(f"NUM_WORKERS: {num_workers if num_workers is not None else '(zarrsmith default)'}.")
    print(f"SHARDS: {shards}.")
    if shards is not None:
        print(f"SHARD_TARGET_MB: {to_zarr_kwargs.get('shard_target_mb', f'(zarrsmith default: {DEFAULT_SHARD_TARGET_MB:g})')}.")
        print(f"SHARD_EXCLUDE_AXES: {shard_exclude_axes if shard_exclude_axes is not None else '(zarrsmith default: t, c)'}.")

    if dry_run:
        md = dataset.metadata
        axes = metadata_axes(md)
        layout = level0_layout(axes, md["size"][0], md["dtype"], chunk_size, zarr_format=int(zarr_format),
                               shards=shards, shard_mb=to_zarr_kwargs.get("shard_target_mb"),
                               shard_exclude_axes=shard_exclude_axes)
        line = output_summary_line(axes, dict(zip(axes, md["size"][0])), md["dtype"], md["scales"][0],
                                   md.get("units") or (), drop_singleton=drop_singleton)
        _print_dry_run(zarr_path, line, layout_summary(axes, md["dtype"], layout), num_levels)
        return

    # --- Write to OME-Zarr format ---
    print("\n--->Writing to zarr")
    dataset.to_zarr(zarr_path, **to_zarr_kwargs)

    # --- Show metadata summary for updated dataset ---
    dataset = mm.ZarrManager(path=zarr_path)

def _batch_row_kwargs(v, columns) -> Dict[str, Any]:
    """``zarr_convert`` options of one batch CSV row (shared by ``convert --batch`` and ``fuse --batch``)."""
    kwargs: Dict[str, Any] = {}

    # Prioritize chunk_size over max_size if both are present
    if "chunk_size" in columns and _present(v.get("chunk_size")):
        kwargs["chunk_size"] = parse_downscale_factor(v["chunk_size"])
    elif "max_size(MB)" in columns and _present(v.get("max_size(MB)")):
        kwargs["max_size"] = float(v["max_size(MB)"])

    if "scene_index" in columns and _present(v.get("scene_index")):
        kwargs["scene_index"] = int(v["scene_index"])

    if "channel_names" in columns and _present(v.get("channel_names")):
        kwargs["channel_names"] = [c.strip() for c in str(v["channel_names"]).split(" ")]

    if "channel_colors" in columns and _present(v.get("channel_colors")):
        kwargs["channel_colors"] = [parse_color(c.strip()) for c in str(v["channel_colors"]).split(" ")]

    if "zarr_format" in columns and _present(v.get("zarr_format")):
        kwargs["zarr_format"] = int(v["zarr_format"])

    if "downscale_factor" in columns and _present(v.get("downscale_factor")):
        kwargs["downscale_factor"] = parse_downscale_factor(v["downscale_factor"])

    if "num_levels" in columns and _present(v.get("num_levels")):
        kwargs["num_levels"] = int(v["num_levels"])

    if "method" in columns and _present(v.get("method")):
        kwargs["method"] = str(v["method"]).strip().lower()

    for key in ("subset", "shards", "shard_exclude_axes"):
        if key in columns and _present(v.get(key)):
            kwargs[key] = v[key]

    if "shard_target_mb" in columns and _present(v.get("shard_target_mb")):
        kwargs["shard_target_mb"] = float(v["shard_target_mb"])

    if "compressor" in columns and _present(v.get("compressor")):
        kwargs["compressor"] = v["compressor"]

    if "compressor_level" in columns and _present(v.get("compressor_level")):
        kwargs["compressor_level"] = int(v["compressor_level"])

    if "drop_singleton" in columns and _present(v.get("drop_singleton")):
        kwargs["drop_singleton"] = parse_bool(v["drop_singleton"])

    if "num_workers" in columns and _present(v.get("num_workers")):
        kwargs["num_workers"] = int(v["num_workers"])

    if "overwrite" in columns and _present(v.get("overwrite")):
        kwargs["overwrite"] = parse_bool(v["overwrite"])

    return kwargs


#: Parsed arguments that are not options of the conversion functions.
_NOT_CONVERSION_OPTIONS = {"runmode", "mode", "command", "renamed_to", "batch", "input_file"}


def _options(args, *, drop_unset: bool = True) -> Dict[str, Any]:
    """The parsed options to pass on to a command's function: not the command line's own
    (command, mode, batch, ...), and with ``drop_unset`` not those left unset or empty, so the
    function's defaults apply."""
    return {
        k: v
        for k, v in vars(args).items()
        if k not in _NOT_CONVERSION_OPTIONS
        and not (drop_unset and (v is None or (isinstance(v, str) and v.strip() == "")))
    }


def _write_options(args) -> Dict[str, Any]:
    """:func:`_options` for convert and fuse: an explicit chunk size wins over ``max_size``."""
    kwargs = _options(args)
    if "chunk_size" in kwargs:
        kwargs.pop("max_size", None)
    return kwargs


def convert_batch(args):
    """Runmode to convert batch of imaged to zarr

    Args:
        args (args): parsed arguments
    """
    csv_path = getattr(args, "input_file", args)  # parsed arguments or a path
    print(f"Converting batch.\nRunning through: zarrsmith convert --batch {csv_path}")

    database = pd.read_csv(csv_path)
    print(database)
    skipped = []

    for i, v in database.iterrows():
        print("-" * 20)

        input_f = v["input"]
        output = v["output"]
        microscope = v["microscope"]

        conv_kwargs = {
            "input_path": input_f,
            "zarr_path": output,
            "microscope": microscope,
            **_batch_row_kwargs(v, database.columns),
            "dry_run": bool(getattr(args, "dry_run", False)),
        }

        # An output in the way only stops its own row: the others still run.
        try:
            zarr_convert(**conv_kwargs)
        except FileExistsError as error:
            print(f"WARNING: row skipped: {error}", file=sys.stderr)
            skipped.append(str(output))
    _warn_rows_skipped(skipped)

def convert_single(args):
    """Runmode to convert a single image to zarr

    Args:
        args (args): parsed arguments
    """
    cli = (
        f'zarrsmith convert --input_path {args.input_path} --zarr_path {args.zarr_path} '
        f'--microscope {args.microscope} --max_size {args.max_size} '
        f'--scene_index {args.scene_index} --channel_names {args.channel_names} '
        f'--channel_colors {args.channel_colors} --zarr_format {args.zarr_format} '
        f'--num_levels {args.num_levels} --downscale_factor {args.downscale_factor} '
        f'--method {args.method} '
        f'--chunk_size {args.chunk_size} --subset {args.subset} '
        f'--shards {args.shards} --shard_target_mb {args.shard_target_mb} '
        f'--shard_exclude_axes {args.shard_exclude_axes} '
        f'--compressor {args.compressor} --compressor_level {args.compressor_level} '
        f'--drop_singleton {args.drop_singleton} --num_workers {args.num_workers}'
        f'{" --overwrite" if args.overwrite else ""}'
    )
    print(f'Converting single file.\nRunning through: {cli}')
    conv_kwargs = _write_options(args)

    # Convert 2 zarr
    zarr_convert(**conv_kwargs)


# ---------------------------------------------------------------------------
# Mosaics: fuse / fuse --batch
# ---------------------------------------------------------------------------

def _mosaic_manager_name_map() -> Dict[str, Any]:
    from zarrsmith.mosaic_manager import MOSAIC_READERS

    return dict(MOSAIC_READERS)


def _resolve_mosaic_manager(input_path: str, microscope: Optional[str] = None):
    """Mosaic reader class from an explicit microscope name or by inspecting the folder.

    An explicit microscope that does not match a recognised folder is refused when
    the reader is created (:class:`~zarrsmith.mosaic_manager.WrongReaderError`)."""
    from zarrsmith.mosaic_manager import detect_microscope

    readers = _mosaic_manager_name_map()
    if _present(microscope):
        key = str(microscope).strip().lower()
        if key not in readers:
            raise TypeError(f'Mosaic microscope {microscope} not recognized. Should be one of {sorted(readers)}.')
        return readers[key], key
    key = detect_microscope(input_path)
    if key is not None:
        return readers[key], key
    raise TypeError(
        'Could not auto-detect the mosaic type from the input path. '
        f'Pass --microscope explicitly with one of {sorted(readers)}.'
    )


def _int_triplet(value, default=(1, 1, 1)) -> Tuple[int, int, int]:
    """``None`` -> default, ``n`` -> ``(n, n, n)``, ``(y, x)`` -> ``(1, y, x)``, ``(z, y, x)`` as is; positive integers only."""
    if value is None:
        return tuple(default)
    if isinstance(value, str):
        value = parse_downscale_factor(value)
    if not isinstance(value, (int, np.integer)):
        value = tuple(value)
        if len(value) == 1:
            value = value[0]
        elif len(value) == 2:
            value = (1, *value)
    return normalize_spatial_factor(value, name="factor", allow_float=False)


def _subset_to_crop(subset, channel_names: List[str]):
    """Split a convert-style subset into a fusion crop (z/y/x) and a channel selection (c)."""
    subset = _normalize_subset(subset) or {}
    if "T" in subset:
        raise ValueError("Choose the timepoints of a mosaic with --timepoints: remove t from --subset.")
    channels = list(channel_names)
    if "C" in subset:
        sel = _channel_indices(subset["C"], channels)
        if isinstance(sel, slice):
            channels = channels[sel]
        elif isinstance(sel, list):
            channels = [channels[i] for i in sel]
        else:
            channels = [channels[int(sel)]]
    crop = {}
    for axis in "ZYX":
        if axis in subset:
            sel = subset[axis]
            if isinstance(sel, list):
                raise ValueError(f"--subset {axis.lower()}: use a range such as 10:200 (index lists are not supported for mosaics).")
            crop[axis.lower()] = sel
    return crop or None, channels


def mosaic_convert(
    input_path,
    zarr_path,
    microscope: Optional[str] = None,
    max_size: Optional[float] = None,
    chunk_size: Optional[List[int]] = None,
    scene_index: Optional[int] = None,
    channel_names: Optional[List[str]] = None,
    channel_colors: Optional[List[str]] = None,
    zarr_format: Optional[int] = 3,
    downscale_factor: Optional[Any] = 2,
    num_levels: Optional[int] = None,
    method: Optional[str] = None,
    subset: Optional[Any] = None,
    shards: Optional[Any] = "auto",
    shard_target_mb: Optional[float] = None,
    shard_exclude_axes: Optional[Any] = None,
    compressor: Optional[str] = DEFAULT_COMPRESSOR,
    compressor_level: Optional[int] = None,
    drop_singleton: Optional[bool] = True,
    num_workers: Optional[int] = None,
    read_downsample: Optional[Any] = None,
    projection: Optional[str] = "none",
    blend: Optional[str] = None,
    sigmoid_steepness: Optional[float] = None,
    channels: Optional[List[str]] = None,
    groups: Optional[List[str]] = None,
    cameras: Optional[List[str]] = None,
    fields: Optional[List[str]] = None,
    tiles: Optional[List[str]] = None,
    skip_tiles: Optional[List[str]] = None,
    timepoints: Optional[List[int]] = None,
    reference_timepoint: Union[int, str, None] = None,
    midline_axis: Optional[str] = None,
    out_dtype: Optional[str] = None,
    data_type: Optional[str] = None,
    label_offsets: Optional[str] = None,
    label_mapping: Optional[str] = None,
    read_workers: int = 0,
    temp_dir: Optional[str] = None,
    overwrite: bool = False,
    flatfield: bool = True,
    transforms: Optional[str] = None,
    transforms_only: bool = False,
    register_cameras: bool = False,
    register_channel: Optional[str] = None,
    register_model: str = "rigid",
    dry_run: bool = False,
    allocate_only: bool = False,
    write_regions: Optional[Any] = None,
    tile_stores: Optional[List[str]] = None,
    entry_point: str = "zarrsmith fuse",
    provenance_parameters: Optional[Dict[str, Any]] = None,
):
    """Fuse a mosaic into an OME-Zarr image (CLI helper for ``zarrsmith fuse``).

    The ``convert`` options (``max_size`` ... ``num_workers``, ``method``) have the same meaning as in
    :func:`zarr_convert`, applied to the fused output; ``subset`` crops it (z/y/x in
    output voxels) and selects channels (c). ``tiles`` lists the only tiles to fuse
    (ids as for ``skip_tiles``); the output then fits them. ``fields`` keeps only the
    tiles of these fields (connected groups of touching tiles, ``field0``, ``field1``...);
    without ``tiles`` and ``fields`` the first field is fused. Tiles from several fields
    are not fused: an error is printed and ``False`` returned (``True`` once the output
    is saved). ``timepoints`` and ``reference_timepoint`` choose the timepoints to fuse and
    the one whose geometry they all use (``"all"``: each at its own positions). The other options are those of
    :func:`zarrsmith.mosaic_manager.fuse_tiles`: ``read_downsample`` is its ``ds`` and
    ``read_workers`` its ``workers`` (0: automatic, see :func:`~zarrsmith.mosaic_manager.fusion.fusion_workers`). ``flatfield`` is passed to readers that correct
    the tiles (Opera); the others ignore it.

    ``label_offsets`` (CSV ``store,offset``, optionally ``t_min`` and ``tile``) and
    ``label_mapping`` (JSON ``{id: new_id}``, or a list of ``(timepoint or None, JSON)``)
    renumber label tiles as they are read, see :func:`_relabel_tiles`; either implies
    ``data_type="label"``.

    ``input_path`` may be a remote folder of OME-Zarr tile stores (``s3://``, ``gs://``, ``https://``...);
    ``tile_stores`` names its stores when it cannot be listed (object storage over https). Raw
    microscope acquisitions are read locally only.

    Parallel jobs (see :func:`~zarrsmith.mosaic_manager.fuse_tiles`): ``allocate_only`` creates
    the output without fusing; ``write_regions`` (``(K, N)`` or ``"K/N"``) fuses share K of N of
    the level-0 regions of ``timepoints`` into such an output.

    The transforms (where every tile goes) are written to
    :func:`~zarrsmith.mosaic_manager.default_transforms_path` of ``zarr_path`` before
    fusing; with ``transforms_only`` nothing else is done. ``transforms`` is such a file
    to place the tiles with instead of the stage positions (its reference timepoint is
    used unless ``reference_timepoint`` is given). ``register_cameras`` registers the views
    of opposing cameras on the images before fusing (``register_model`` ``"rigid"`` or
    ``"translation"``), measured on the reference channel ``register_channel`` (default: the
    first; ``"all"``: every channel) at the reference timepoint (every timepoint with
    ``reference_timepoint="all"``) and applied to the others, see :meth:`MosaicManager.register_cameras
    <zarrsmith.mosaic_manager.MosaicManager.register_cameras>`.

    ``dry_run`` prints the output, its chunks, shards, pyramid levels and fusion workers (as
    the napari widget shows them) and returns ``True`` without writing anything (camera
    registration, which reads the images, is skipped).
    """
    call = dict(locals())  # the options as given, for the output's provenance
    from zarrsmith.mosaic_manager import (default_transforms_path, fuse_tiles, plan_fusion, reader_options,
                                          transforms_document, write_transforms)
    from zarrsmith.mosaic_manager.fusion import SIGMOID_STEEPNESS, default_fusion_levels

    transforms_only = bool(parse_bool(transforms_only)) if transforms_only is not None else False
    # --label_mapping: one JSON path (also from a batch CSV), or a list of (timepoint or None, path)
    if isinstance(label_mapping, (list, tuple)):
        label_mapping = list(label_mapping) or None
    elif not _present(label_mapping):
        label_mapping = None
    relabel = _present(label_offsets) or label_mapping is not None
    # The reader picks stores by the data type asked for; tiles renumbered as labels may come
    # from stores that do not say they hold labels (e.g. written by another tool), so only an
    # explicit --data_type restricts it.
    reader_data_type = data_type
    if relabel:
        if data_type not in (None, "label"):
            raise ValueError("--label_offsets/--label_mapping renumber label tiles: they need --data_type label.")
        data_type = "label"
    allocate_only = bool(parse_bool(allocate_only)) if allocate_only is not None else False
    if isinstance(write_regions, str):
        write_regions = parse_write_regions(write_regions) if write_regions.strip() else None
    if allocate_only and write_regions is not None:
        raise ValueError("--allocate_only creates the output and --write_regions fuses into it: give one of them.")
    if write_regions is not None:  # fail before reading the tiles (a remote --zarr_path is refused when parsing)
        if not has_content(Path(zarr_path)):
            raise FileNotFoundError(f"--write_regions: {zarr_path} does not exist: make it first with "
                                    "--allocate_only (same input and options).")
    elif dry_run:
        _report_output_path(zarr_path, overwrite=overwrite, input_path=input_path)
    elif not transforms_only:
        _refuse_output(zarr_path, overwrite=overwrite, input_path=input_path)

    reader, resolved = _resolve_mosaic_manager(input_path, microscope)
    if is_remote(input_path) and resolved != "zarr":
        raise ValueError(f"{input_path} is a remote address: only OME-Zarr tile stores are read remotely. Copy "
                         f"the {resolved} acquisition to a local or mounted folder first.")
    print(f"\n--->Using mosaic manager: {reader.__name__} ({resolved})")
    if scene_index is not None and resolved != "zeiss":
        print(f"\tscene_index={scene_index} is ignored for {resolved} mosaics.")
    options = reader_options(reader, flatfield=flatfield, scene_index=scene_index, data_type=reader_data_type)
    if not flatfield and "flatfield" not in options:
        print(f"\t--no_flatfield is ignored for {resolved} mosaics (no flat-field correction).")
    if tile_stores:
        options["stores"] = list(tile_stores)
    mosaic = reader(input_path, **options)
    print(f"{len(mosaic.tiles)} tiles, channels {mosaic.channels}, groups {mosaic.groups}, "
          f"fields {mosaic.fields}")
    if len(mosaic.timepoints) > 1:
        print(f"{len(mosaic.timepoints)} timepoints: {mosaic.timepoints}")
    if len(mosaic.cameras) > 1:
        print(f"{len(mosaic.cameras)} cameras: {mosaic.cameras}")
    if len(mosaic.fields) > 1:
        for f in mosaic.fields:
            stacks = sorted({mosaic.tile_id(t).split("/")[1] for t in mosaic.field_tiles(f)})
            print(f"\t{f}: {len(stacks)} stack position(s): {' '.join(stacks)}")
    if _present(transforms):
        doc = mosaic.apply_transforms(transforms)
        print(f"Tile positions from {transforms} ({doc.get('method')}, {len(doc['tiles'])} tile(s))")
        if reference_timepoint is None and doc.get("reference_timepoint") is not None:
            reference_timepoint = doc["reference_timepoint"]

    use = mosaic.fusion_tiles(list(tiles) if tiles else None, list(fields) if fields else None)
    if tiles:
        print(f"Fusing only {len(use)} tile(s) of {list(tiles)}")
    if fields:
        print(f"Fusing only fields {list(fields)}: {len(use)} tile(s)")
    elif not tiles and len(mosaic.fields) > 1:
        print(f"Fusing the first field, {mosaic.fields[0]} ({len(use)} tiles); choose another with --fields.")
    if groups:
        wanted = {str(g) for g in groups}
        use = [t for t in use if str(t.group) in wanted]
        if not use:
            raise ValueError(f"No tile in groups {sorted(wanted)}; available: {mosaic.groups}.")
    if cameras:
        wanted = {str(c) for c in cameras}
        use = [t for t in use if str(t.camera) in wanted]
        if not use:
            raise ValueError(f"No tile of cameras {sorted(wanted)}; available: {mosaic.cameras}.")
    if relabel:
        _relabel_tiles(use, label_offsets if _present(label_offsets) else None, label_mapping,
                       out_dtype or "uint32", timepoints=timepoints)

    if register_cameras and parse_bool(register_cameras) and dry_run:
        print("--register_cameras: skipped in a dry run (it reads the images); the output may move a little.")
    elif register_cameras and parse_bool(register_cameras):
        if len({t.camera for t in use}) < 2:
            print("--register_cameras: the fused tiles come from one camera, nothing to register.")
        else:
            model = register_model or "rigid"
            print(f"\n--->Registering the camera views ({model}, at the camera handover)")
            results = mosaic.register_cameras(use, reference_channel=register_channel or None,
                                              reference_timepoint=reference_timepoint, model=model)
            for r in results.values():
                print(f"\t{r.summary()}")

    skip = mosaic.tiles_by_ids(list(skip_tiles)) if skip_tiles else None
    if skip:
        print(f"Leaving {len(skip)} tile(s) blank: {[mosaic.tile_id(t) for t in skip]}")

    ds = _int_triplet(read_downsample)
    projection = None if projection in (None, "none", "None", "") else projection
    crop, selected = _subset_to_crop(subset, channels or list(dict.fromkeys(t.channel for t in use)))
    plan = plan_fusion(use, ds=ds, projection=projection, blend=blend, channels=selected,
                       crop=crop, skip=skip, out_dtype=out_dtype, midline_axis=midline_axis,
                       timepoints=timepoints, reference_timepoint=reference_timepoint, data_type=data_type)
    print(f"\n--->Output: {plan.summary()} ({plan.data_type} data, blend {plan.blend})")
    if plan.error:
        print(f"ERROR: {plan.error}")
        return False
    # the plan printed above is the one fused: fuse_tiles does not plan again
    fusion_options = dict(
        plan=plan, workers=int(read_workers),
        sigmoid_steepness=SIGMOID_STEEPNESS if sigmoid_steepness is None else float(sigmoid_steepness),
    )
    if write_regions is not None:
        what = f"timepoint(s) {plan.timepoints}, regions {write_regions[0]}/{write_regions[1]},"
        if dry_run:
            print(f"Dry run: would write level 0 of {what} into {zarr_path}.")
            return True
        print(f"\n--->Fusing level 0 of {what} into {zarr_path}")
        fuse_tiles(use, zarr_path, write_regions=write_regions, **fusion_options)
        print(f"Wrote level 0 of {what} into {zarr_path}. Once every job is done: zarrsmith pyramid -z {zarr_path}")
        return True

    transforms_path = default_transforms_path(zarr_path)
    if transforms_only and not dry_run:
        write_transforms(transforms_path, transforms_document(plan, tile_id=mosaic.tile_id, source=str(input_path)))
        print(f"Transforms written to {transforms_path} (nothing fused: --transforms_only)")
        return True

    plan_md = {"axes": plan.axes, "size": [plan.shape], "dtype": str(plan.dtype), "scales": [plan.scale],
               UNRECORDED_SCALE_KEY: tuple(ax for ax, v in plan.voxel_size.items() if v is None)}
    if chunk_size is not None:
        chunks = tuple(int(c) for c in chunk_size)
        print(f"\tUsing user-provided chunk size: {chunks}")
    else:
        chunks, size_mb, _ = default_chunk_size(plan_md, max_size)
        print(f"\tUsing max_size={max_size if max_size is not None else 'default'} MB: "
              f"chunk size {chunks}, {size_mb:.1f} MB.")

    factor = _int_triplet(downscale_factor, default=(2, 2, 2))
    if num_levels is None:
        num_levels = default_fusion_levels(plan, factor)  # as fuse_tiles and the napari widget

    shards = _normalize_shards(shards)
    shard_exclude_axes = _normalize_shard_exclude_axes(shard_exclude_axes)
    write_kwargs = {
        "zarr_format": int(zarr_format),
        "ngff_version": "0.4" if int(zarr_format) == 2 else "0.5",
        "drop_singleton": True if drop_singleton is None else parse_bool(drop_singleton),
        "shards": shards,
        "chunks": chunks,
        **_compression_kwargs(compressor, compressor_level),
    }
    if num_workers is not None:
        write_kwargs["num_workers"] = int(num_workers)
    if shards is not None:
        if shard_target_mb is not None:
            write_kwargs["shard_target_mb"] = float(shard_target_mb)
        if shard_exclude_axes is not None:
            write_kwargs["shard_exclude_axes"] = shard_exclude_axes

    if dry_run:
        from zarrsmith.mosaic_manager.fusion import FUSION_SHARD_TARGET_MB, fusion_workers

        target = write_kwargs.get("shard_target_mb", FUSION_SHARD_TARGET_MB)
        layout = level0_layout(plan.axes, plan.shape, plan.dtype, chunks, zarr_format=int(zarr_format),
                               shards=shards, shard_mb=target, shard_exclude_axes=shard_exclude_axes)
        with warnings.catch_warnings():  # the number is shown; the real run warns
            warnings.simplefilter("ignore")
            layout["workers"] = fusion_workers(plan, layout["shards"] or layout["chunks"], int(read_workers))
        layout["auto_workers"] = int(read_workers) <= 0
        _print_dry_run(zarr_path, plan.summary(), layout_summary(plan.axes, plan.dtype, layout), num_levels,
                       f" ({plan.data_type} data, blend {plan.blend})")
        return True

    print(f"PYRAMID LEVELS: {num_levels}, DOWNSCALE FACTOR: {factor}, "
          f"METHOD: {method or 'default (mean for intensity, nearest for labels)'}.")
    print(f"WRITE OPTIONS: {write_kwargs}")
    print("\n--->Allocating the output (nothing fused: --allocate_only)" if allocate_only else "\n--->Fusing to zarr")
    fuse_tiles(
        use,
        zarr_path,
        **fusion_options,
        channel_names=channel_names,
        channel_colors=channel_colors,
        levels=int(num_levels),
        downscale_factor=factor,
        pyramid_method=method,
        overwrite=bool(overwrite),
        temp_dir=temp_dir,
        transforms_path=transforms_path,
        tile_id=mosaic.tile_id,
        source=str(input_path),
        allocate_only=allocate_only,
        provenance={"entry_point": entry_point, "parameters": provenance_parameters
                    or parameters_of(call, drop=("entry_point", "provenance_parameters"))},
        **write_kwargs,
    )
    if allocate_only:
        print(f"Allocated {zarr_path} (transforms: {transforms_path}). Fuse into it with --write_regions K/N (same "
              "input and options, plus --timepoints to split the timepoints too), then run zarrsmith pyramid.")
        return True
    print(f"Saved {zarr_path} (transforms: {transforms_path})")
    return True


def _label_mappings(mapping_json) -> Tuple[Optional[Dict[int, int]], Dict[int, Dict[int, int]]]:
    """``(mapping for every timepoint or None, {timepoint: mapping})`` from ``--label_mapping``: one
    JSON path, or a list of ``(timepoint or None, path)`` (see ``parse_label_mapping``)."""
    import json

    specs = [] if mapping_json is None else (
        [(None, mapping_json)] if isinstance(mapping_json, (str, Path)) else list(mapping_json))
    common, per_timepoint = None, {}
    for spec in specs:
        timepoint, path = spec if isinstance(spec, (tuple, list)) else (None, spec)
        with open(path, encoding="utf-8") as handle:
            mapping = {int(k): int(v) for k, v in json.load(handle).items()}
        if timepoint is None:
            if common is not None:
                raise ValueError("Several --label_mapping files for every timepoint: give one, or one per "
                                 "timepoint as T=JSON.")
            common = mapping
        elif int(timepoint) in per_timepoint:
            raise ValueError(f"Several --label_mapping files for timepoint {timepoint}.")
        else:
            per_timepoint[int(timepoint)] = mapping
    return common, per_timepoint


def _relabel_tiles(tiles, offsets_csv: Optional[str], mapping_json=None, dtype: str = "uint32",
                   timepoints: Optional[Sequence[int]] = None) -> None:
    """Renumber label tiles in place as they are read (``zarrsmith fuse-labels --label_offsets/--label_mapping``).

    ``offsets_csv`` has the columns ``store`` (a store name, with or without ``.ome.zarr``)
    and ``offset``: every non-zero id of that store's tiles gets the offset added, so
    tiles numbered separately do not clash. Every tile needs one. Optional columns, for
    time-lapses: ``t_min``, the timepoint of the store's first ``t`` index (its tiles get
    timepoints ``t_min``, ``t_min + 1``, ...), and ``tile``, the position the store holds,
    shared by the stores of one tile at different timepoints so that they are fused as one
    tile over time (its ``stack``).

    ``mapping_json`` (``{"id": new_id}``) is applied afterwards, e.g. the objects a label
    solver merged across tile edges; ids it does not list are kept. It is one JSON path for
    every timepoint, or a list of ``(timepoint or None, path)``: a tile takes the mapping of
    its timepoint, else the one for every timepoint (a fused timepoint, of ``timepoints`` or
    of the tiles, with neither is an error once any per-timepoint mapping is given). Each tile is given only the entries between
    its offset and the next larger one (the ids it can hold), so the workers do not each
    carry the whole mapping. The tiles are marked as label data.
    """
    from zarrsmith.mosaic_manager import RelabeledArray

    offsets: Dict[str, int] = {}
    starts: Dict[str, int] = {}
    positions: Dict[str, str] = {}
    if offsets_csv is not None:
        table = pd.read_csv(offsets_csv, dtype={"store": str, "tile": str})
        missing_cols = {"store", "offset"} - set(table.columns)
        if missing_cols:
            raise ValueError(f"{offsets_csv} needs the columns store and offset; missing {sorted(missing_cols)}.")
        for _, row in table.iterrows():
            name = str(row["store"]).strip()
            name = name[:-len(".ome.zarr")] if name.endswith(".ome.zarr") else name
            offsets[name] = int(row["offset"])
            if "t_min" in table.columns and _present(row["t_min"]):
                starts[name] = int(float(row["t_min"]))
            if "tile" in table.columns and _present(row["tile"]):
                positions[name] = str(row["tile"]).strip()
    common, per_timepoint = _label_mappings(mapping_json)

    def stack_of(tile) -> str:
        name = str(tile.attrs.get("store") or tile.attrs.get("stack") or "")
        return name[:-len(".ome.zarr")] if name.endswith(".ome.zarr") else name

    if offsets:
        unknown = sorted({stack_of(t) for t in tiles} - set(offsets))
        if unknown:
            raise ValueError(f"No offset for the tile store(s) {unknown} in {offsets_csv}.")
    # time-lapses: every tile at its timepoint, and the stores of one tile as one position
    for tile in tiles:
        name = stack_of(tile)
        tile.timepoint = starts.get(name, 0) + int(tile.timepoint)
        if name in positions:
            tile.attrs["stack"] = positions[name]
    if per_timepoint and common is None:
        fused = {t.timepoint for t in tiles} if timepoints is None else {int(tp) for tp in timepoints}
        missing = sorted(fused - set(per_timepoint))
        if missing:
            raise ValueError(f"No --label_mapping for timepoint(s) {missing} (given for {sorted(per_timepoint)}).")

    bounds = sorted(set(offsets.values()))
    sorted_keys = {}
    for tile in tiles:
        mapping = per_timepoint.get(tile.timepoint, common) or {}
        keys = sorted_keys.setdefault(id(mapping), np.array(sorted(mapping), dtype=np.int64))
        offset = offsets.get(stack_of(tile), 0)
        if offsets:
            i = bounds.index(offset)
            upper = bounds[i + 1] if i + 1 < len(bounds) else None
            lo = np.searchsorted(keys, offset, side="right")
            hi = len(keys) if upper is None else np.searchsorted(keys, upper, side="left")
            own = {int(k): mapping[int(k)] for k in keys[lo:hi]}
        else:
            own = mapping
        tile.data = RelabeledArray(tile.data, offset=offset, mapping=own, dtype=dtype)
        tile.attrs["data_type"] = "label"
    n_mapped = len(common or {}) + sum(len(m) for m in per_timepoint.values())
    per = f" ({len(per_timepoint)} timepoint(s) with their own)" if per_timepoint else ""
    print(f"Renumbered {len(tiles)} label tile(s): {len(offsets)} offset(s), {n_mapped} mapped id(s){per}")


def _apply_infer_downscale_factors(kwargs: Dict[str, Any]) -> None:
    """``--infer_downscale_factors IMAGE --start_level K``: the number of levels and the factor of
    IMAGE from level K on, unless --num_levels/--downscale_factor are given (in place)."""
    from zarrsmith.utils.dataset_ops import infer_downscale_factors

    like = kwargs.pop("infer_downscale_factors", None)
    start = int(kwargs.pop("start_level", 0) or 0)
    if like is None:
        return
    levels, factor = infer_downscale_factors(mm.ZarrManager(str(like), mode="r").metadata, start)
    kwargs.setdefault("num_levels", levels)
    kwargs.setdefault("downscale_factor", list(factor))
    print(f"Pyramid like {like} from level {start}: {kwargs['num_levels']} level(s), "
          f"factor {kwargs['downscale_factor']}")


def _fusion_kwargs(args) -> Dict[str, Any]:
    kwargs = _write_options(args)
    _apply_infer_downscale_factors(kwargs)
    return kwargs


def convert_mosaic_single(args):
    """Runmode to fuse one mosaic to zarr."""
    print(f"Fusing mosaic {args.input_path} -> {args.zarr_path}")
    if not mosaic_convert(**_fusion_kwargs(args)):
        raise SystemExit(1)


def fuse_labels_single(args):
    """``zarrsmith fuse-labels``: the label stores of a folder (one per tile), placed at their NGFF
    translation, renumbered by --label_offsets/--label_mapping, fused without blending."""
    print(f"Fusing label tiles {args.input_path} -> {args.zarr_path}")
    kwargs = _fusion_kwargs(args)
    kwargs["microscope"] = "zarr"
    kwargs["entry_point"] = "zarrsmith fuse-labels"
    kwargs["provenance_parameters"] = parameters_of(args)  # the command's own options (e.g. --tiles_csv)
    tiles_csv, step = kwargs.pop("tiles_csv", None), kwargs.pop("label_offset_step", None)
    if tiles_csv is not None:
        kwargs["label_offsets"], names = _offsets_from_tiles_csv(tiles_csv, int(step), args.input_path,
                                                                 args.zarr_path)
        if is_remote(args.input_path):  # read the CSV's stores: a remote folder may not be listable
            kwargs["tile_stores"] = names
    if "label_offsets" not in kwargs and "label_mapping" not in kwargs:
        kwargs["data_type"] = "label"  # ids already agree: read the label stores as they are
    if not mosaic_convert(**kwargs):
        raise SystemExit(1)


def _offsets_from_tiles_csv(tiles_csv, step: int, tiles_dir, zarr_path) -> Tuple[str, List[str]]:
    """``fuse-labels --tiles_csv --label_offset_step``: ``(the offsets CSV, the store names)``. The CSV
    (store, tile_index * step, and for time-lapses t_min and tile) is written next to the output,
    after checking that the CSV and the folder list the same stores; a remote folder that cannot be
    listed (object storage over https) is not checked: its stores are the CSV's. The stores of one
    tile_index are one tile (``tile``) at different timepoints. Parallel jobs given the same
    arguments write the same file: it is replaced whole, never half written."""
    table = pd.read_csv(tiles_csv)
    store_column = "segmented_tile_path" if "segmented_tile_path" in table.columns else "store"
    missing = {"tile_index", store_column} - set(table.columns)
    if missing:
        raise ValueError(f"{tiles_csv} needs the columns tile_index and segmented_tile_path (or store); "
                         f"missing {sorted(missing)}.")
    if step < 1:
        raise ValueError(f"--label_offset_step must be >= 1, got {step}.")
    names = [Path(str(s)).name for s in table[store_column]]
    if len(set(names)) != len(names):
        raise ValueError(f"{tiles_csv} lists a tile store more than once.")
    offsets = {n: int(i) * step for n, i in zip(names, table["tile_index"])}
    from zarrsmith.mosaic_manager.zarr_mosaic_manager import store_name, zarr_stores

    try:
        stores = {store_name(s) for s in zarr_stores(tiles_dir)}
    except ValueError:  # a remote folder that cannot be listed (https): the CSV names the stores
        stores = None
    absent, extra = (sorted(set(offsets) - stores), sorted(stores - set(offsets))) if stores is not None else ([], [])
    if absent or extra:
        raise ValueError(f"The tile stores and {tiles_csv} disagree: missing stores {absent}, "
                         f"stores not in the CSV {extra}.")
    out_table = pd.DataFrame({"store": names, "offset": list(offsets.values())})
    if "t_min" in table.columns:
        out_table["t_min"] = [int(float(v)) if _present(v) else 0 for v in table["t_min"]]
        out_table["tile"] = [f"tile{int(i)}" for i in table["tile_index"]]
    out = Path(str(zarr_path)).with_suffix("").with_suffix("")
    path = out.parent / f"{out.name}.label_offsets.csv"
    partial = path.with_name(f".{path.name}.{os.getpid()}.partial")
    out_table.to_csv(partial, index=False)
    os.replace(partial, path)
    print(f"Offsets of {len(offsets)} tile store(s) (tile_index * {step}): {path}")
    return str(path), names


def _derived_write(manager, args, source_metadata) -> None:
    """Write an image derived from an input (project, threshold, mask, filter-labels): in the
    input's format unless --zarr_format, axes kept as they are."""
    zarr_format = int(args.zarr_format or source_metadata.get("zarr_format") or 3)
    manager.to_zarr(str(args.zarr_path), zarr_format=zarr_format, ngff_version="0.4" if zarr_format == 2 else "0.5",
                    drop_singleton=False, overwrite=bool(args.overwrite))
    print(f"Wrote {args.zarr_path}: axes {manager.metadata['axes']}, {len(manager.data)} level(s)")


@records("Project", "Projection", "zarrsmith project")
def project_single(args):
    """``zarrsmith project``."""
    from zarrsmith.utils.labels import project

    _refuse_output(args.zarr_path, overwrite=args.overwrite, input_path=args.input_path)
    image = mm.ZarrManager(str(args.input_path), mode="r")
    _derived_write(project(image, axis=args.axis, method=args.projection), args, image.metadata)


def threshold_single(args):
    """``zarrsmith threshold``: the whole image (every level, or from --level on), or a region of it."""
    from zarrsmith.utils.labels import resolve_channel, threshold_cutoffs, threshold_to_zarr

    if not args.dry_run:
        _refuse_output(args.zarr_path, overwrite=args.overwrite, input_path=args.input_path)
    image = mm.ZarrManager(str(args.input_path), mode="r")
    names = list(image.metadata.get("channel_names") or [])
    channel = _channel_or_exit("threshold", args.channel, image)
    otsu_level = args.level if args.otsu_level is None else args.otsu_level
    cutoffs = threshold_cutoffs(image, channel, level=args.level, factor=args.factor, otsu_level=otsu_level,
                                threshold=args.threshold)
    how = "given" if args.threshold is not None else f"Otsu at level {otsu_level} x {args.factor:g}"
    name = names[channel] if channel < len(names) else str(channel)
    print(f"Channel {name}, threshold ({how}): {', '.join(f'{c:g}' for c in cutoffs)}"
          + (" (per timepoint)" if len(cutoffs) > 1 else ""))
    roi = args.roi
    if args.dry_run:
        print("Dry run: nothing written.")
        return
    record = threshold_to_zarr(image, channel, args.zarr_path, level=args.level, factor=args.factor,
                               otsu_level=otsu_level, threshold=args.threshold, cutoffs=cutoffs, roi=roi,
                               physical=args.physical, levels=args.levels, dtype=args.dtype,
                               zarr_format=args.zarr_format, overwrite=bool(args.overwrite))
    where = f"region {record['roi']} of level {args.level}" if roi else f"level {args.level}"
    print(f"Wrote {args.zarr_path}: {record['objects']} object(s) at {where}")


def object_mask_single(args):
    """``zarrsmith object-mask``: where the objects are, written as a label image (or only printed)."""
    from zarrsmith.utils.masks import describe, object_mask, object_mask_to_zarr

    if not args.dry_run:
        _refuse_output(args.zarr_path, overwrite=args.overwrite, input_path=args.input_path)
    image = mm.ZarrManager(str(args.input_path), mode="r")
    options = dict(level=args.level, channels=args.channels, sigma=args.sigma, min_contrast=args.min_contrast,
                   outlier_contrast=args.outlier_contrast, margin=args.margin)
    if args.dry_run:
        mask = object_mask(image, **options)
        print(f"Level {mask.level}:\n{describe(mask.record())}\nDry run: nothing written.")
        return
    record = object_mask_to_zarr(image, args.zarr_path, zarr_format=args.zarr_format,
                                 overwrite=bool(args.overwrite), **options)
    print(describe(record))
    print(f"Wrote {args.zarr_path}: the mask of level {record['level']} (and the coarser levels)")


def _channel_or_exit(command: str, spec, image) -> int:
    """The channel index of ``spec`` (an index, a name, or ``None`` for a one-channel image or one without a
    channel axis), or exit with a one-line error instead of a traceback."""
    from zarrsmith.utils.labels import resolve_channel

    names = list(image.metadata.get("channel_names") or [])
    try:
        return resolve_channel(spec, names, metadata_axis_size(image.metadata, "c"))
    except ValueError as error:
        sys.exit(f"zarrsmith {command}: error: {error}")


@records("Mask a channel", "Masking", "zarrsmith mask", inputs=(("input_path", "image"), ("labels", "labels")))
def mask_single(args):
    """``zarrsmith mask``."""
    from zarrsmith.utils.labels import mask_channel

    _refuse_output(args.zarr_path, overwrite=args.overwrite, input_path=args.input_path)
    image = mm.ZarrManager(str(args.input_path), mode="r")
    labels = mm.ZarrManager(str(args.labels), mode="r")
    channel = _channel_or_exit("mask", args.channel, image)
    out = mask_channel(image, labels, channel, suffix=args.suffix, append=not args.masked_only)
    print(f"Masked channel {args.channel if args.channel is not None else channel}: "
          f"{(out.metadata.get('channel_names') or ['?'])[-1]}")
    _derived_write(out, args, image.metadata)


def measure_single(args):
    """``zarrsmith measure``."""
    from zarrsmith.utils.measure import measure_labels

    image = mm.ZarrManager(str(args.input_path), mode="r")
    labels = mm.ZarrManager(str(args.labels), mode="r")
    table = measure_labels(image, labels, channels=args.channels, level=args.level, labels_level=args.labels_level,
                           properties=args.properties, intensity_properties=args.intensity_properties,
                           dataset_id=args.dataset_id)
    table.to_csv(args.output_csv, index=False)
    print(f"Wrote {len(table)} row(s) to {args.output_csv}")


def zip_single(args):
    """``zarrsmith zip``: pack an OME-Zarr into a zipped OME-Zarr (``.ozx``, RFC-9)."""
    from zarrsmith.utils.ozx import write_ozx

    out = write_ozx(args.input_path, args.zarr_path, overwrite=args.overwrite, verify=args.verify)
    print(f"Wrote {out} ({out.stat().st_size / 1e9:.3f} GB, {_checked(args)}) from {args.input_path}")


def _checked(args) -> str:
    return "every byte checked against its CRC" if args.verify else "entries checked"


def plate_single(args):
    """``zarrsmith plate``: arrange fused fields into an OME-Zarr plate, or one OME-Zarr well per store."""
    from zarrsmith.utils.hcs import arrange_fields

    written = arrange_fields(args.input_path, args.zarr_path, args.layout, labels=args.labels, move=args.move,
                             overwrite=args.overwrite, name=args.name)
    print(f"Wrote {len(written)} store(s): " + ", ".join(str(p) for p in written[:5])
          + (" ..." if len(written) > 5 else ""))


def bioimage_archive_zip_single(args):
    """``zarrsmith bioimage-archive-zip``: pack an OME-Zarr into a BioImage Archive ``.ome.zarr.zip``."""
    from zarrsmith.utils.ozx import write_bia_zip

    out = write_bia_zip(args.input_path, args.zarr_path, overwrite=args.overwrite, verify=args.verify)
    print(f"Wrote {out} ({out.stat().st_size / 1e9:.3f} GB, {_checked(args)}); it unzips to "
          f"{out.name[:-len('.zip')]}/")


@records("Filter labels", "Filtering", "zarrsmith filter-labels", inputs=(("labels", "labels"), ("table", "table")),
         outputs=(("output_csv", "kept rows"),), inherit="labels")
def filter_labels_single(args):
    """``zarrsmith filter-labels``."""
    from zarrsmith.utils.labels import filter_labels, parse_limits

    _refuse_output(args.zarr_path, overwrite=args.overwrite, input_path=args.labels)
    limits = parse_limits(args.filters)
    for bound, value in (("min", args.min_area), ("max", args.max_area)):
        if value is not None:
            lo, hi = limits.get("area", (None, None))
            limits["area"] = (value, hi) if bound == "min" else (lo, value)
    table = pd.read_csv(args.table)
    labels = mm.ZarrManager(str(args.labels), mode="r")
    out, kept = filter_labels(labels, table, limits, relabel=not args.keep_ids)
    _derived_write(out, args, labels.metadata)
    kept.to_csv(args.output_csv, index=False)
    print(f"Kept {len(kept)}/{len(table)} label(s); kept rows in {args.output_csv}")


def _embed_refusal(outputs, inputs, overwrite) -> Optional[str]:
    """Why ``zarrsmith embed`` must not write ``outputs``: one is an input table, or exists (without overwrite)."""
    tables = {Path(t).resolve() for t in inputs}
    replaced = [o for o in outputs if Path(o).resolve() in tables]
    if replaced:
        return f"the output {replaced[0]} is an input table: choose another --suffix, --output_dir or -oc"
    existing = [str(o) for o in outputs if Path(o).exists()]
    if existing and not overwrite:
        return f"{', '.join(existing[:3])}{' ...' if len(existing) > 3 else ''} exist(s): give --overwrite"
    return None


def embed_single(args):
    """``zarrsmith embed``: PCA + UMAP of features tables, each on its own or (``--joint``) all in one space."""
    from zarrsmith.utils import embed as em
    from zarrsmith.utils.feature_tables import SOURCE_TABLE, assemble_tables, expand_tables, read_table

    settings = em.EmbedSettings.from_options(args)
    tables = expand_tables(args.input_path, args.suffix)
    missing = [str(t) for t in tables if not t.is_file()]
    if not tables or missing:
        sys.exit(f"zarrsmith embed: {'not found: ' + ', '.join(missing) if missing else 'no input tables'}")
    if args.output_csv and len(tables) > 1 and not args.joint:
        sys.exit("zarrsmith embed: -oc/--output_csv is for one table, or with --joint: use --output_dir")
    choice = {"features": args.features, "exclude": args.exclude or (), "log": args.log_features or (),
              "no_log": args.no_log_features or ()}

    def say(message):
        print(f"  {message}")

    if args.joint:
        notes = []
        table = assemble_tables(tables, notes)
        outputs = ([Path(args.output_csv)] if args.output_csv
                   else [em.output_path(t, args.suffix, args.output_dir) for t in tables])
        refusal = _embed_refusal(outputs, tables, args.overwrite)
        if refusal:
            sys.exit(f"zarrsmith embed: {refusal}")
        features, log = em.choose_features(table, **choice)
        print(f"{len(tables)} tables, {len(table)} objects: one embedding of {len(features)} features")
        embedding = em.embed(table, features, log, settings, progress=say)
        say(embedding.summary())
        record = embedding.record(settings, tables)
        if args.output_csv:
            for note in notes:
                say(note)
            em.write_table(em.with_columns(table, embedding.columns), args.output_csv, record)
            print(f"Wrote {args.output_csv}")
            return
        source = table[SOURCE_TABLE].to_numpy()
        for path, output in zip(tables, outputs):
            rows = source == path.as_posix()
            columns = {name: values[rows] for name, values in embedding.columns.items()}
            em.write_table(em.with_columns(read_table(path), columns), output, record)
            print(f"Wrote {output} ({int(columns[em.INCLUDED].sum())} of {int(rows.sum())} objects embedded)")
        return

    failed = []
    for i, path in enumerate(tables, 1):
        output = Path(args.output_csv) if args.output_csv else em.output_path(path, args.suffix, args.output_dir)
        print(f"[{i}/{len(tables)}] {path}")
        refusal = _embed_refusal([output], tables, args.overwrite)
        if refusal:
            say(f"skipped: {refusal}")
            continue
        try:
            table = read_table(path)
            features, log = em.choose_features(table, **choice)
            embedding = em.embed(table, features, log, settings, progress=say)
            say(embedding.summary())
            em.write_table(em.with_columns(table, embedding.columns), output, embedding.record(settings, [path]))
            say(f"wrote {output}")
        except Exception as error:  # the other tables go on
            say(f"ERROR: {error}")
            failed.append(str(path))
    if failed:
        sys.exit(f"zarrsmith embed: {len(failed)} table(s) failed: {', '.join(failed)}")


def _whole_voxels(value, name: str):
    """Voxel lengths for plan_tiles must be whole: 512.0 is fine, 512.5 is refused."""
    if value is None:
        return None
    if isinstance(value, dict):
        return {ax: _whole_voxels(v, f"{name} {ax}") for ax, v in value.items()}
    if float(value) != int(value):
        raise ValueError(f"{name} in voxels must be a whole number, got {value}; use --physical for units.")
    return int(value)


def check_single(args):
    """``zarrsmith check``: can an OME-Zarr image be read as it is? Exits with the verdict's status."""
    from zarrsmith.cli.__arguments import CHECK_EXIT
    from zarrsmith.utils.check import check_image

    check = check_image(args.input_path, levels=args.level, channels=args.channels, tile_size=args.tile_size)
    layout = check.layout
    if layout:
        shape = " x ".join(f"{n} ({ax})" for ax, n in zip(layout["axes"], layout["shapes"][0]))
        print(f"{check.path}: OME-Zarr {layout['ngff_version']}, {layout['data_type']}, {shape}, {layout['dtype']}, "
              f"{layout['levels']} level(s), chunks {tuple(layout['chunks'][0])}"
              + (f", shards {tuple(layout['shards'][0])}" if layout.get("shards") else "")
              + (f"; channels {', '.join(layout['channel_names'])}" if layout["channel_names"] else ""))
    for warning in check.warnings:
        print(f"Warning: {warning}.", file=sys.stderr)
    if check.verdict == "use":
        print("use: ZarrSmith reads it as it is.")
    elif check.verdict == "convert":
        print(f"convert: {'; '.join(check.reasons)}. zarrsmith convert writes a copy ZarrSmith reads.")
    else:
        print(f"refuse: {check.path} cannot be used: {'; '.join(check.reasons)}.", file=sys.stderr)
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(json.dumps(check.to_dict(), indent=2) + "\n")
        print(f"Wrote {args.report}")
    if check.verdict != "use":
        raise SystemExit(CHECK_EXIT[check.verdict])


def plan_tiles_single(args):
    """``zarrsmith plan-tiles``: plan the tiles of one level of an OME-Zarr image, write the tiles CSV."""
    from zarrsmith.utils.region import widen_to_voxels
    from zarrsmith.utils.tiling import write_tiles_csv

    image = mm.ZarrManager(str(args.input_path), mode="r")
    level = int(args.level)
    tile_size, overlap, halo, roi = args.tile_size, args.overlap, args.halo, args.roi
    if not args.physical:
        tile_size = _whole_voxels(tile_size, "--tile_size")
        overlap = _whole_voxels(overlap, "--overlap")
        halo = _whole_voxels(halo, "--halo")
        if roi:
            roi = {ax: widen_to_voxels(bounds) for ax, bounds in roi.items()}
    objects = args.objects
    if args.per_object and not objects:
        sys.exit("zarrsmith plan-tiles: --per_object needs --objects.")
    if args.object_margin is not None and objects in (None, "auto"):
        sys.exit("zarrsmith plan-tiles: --object_margin applies to a --objects mask (auto: zarrsmith object-mask "
                 "--margin).")
    if objects and objects != "auto":
        from zarrsmith.utils.masks import read_object_mask

        objects = read_object_mask(objects, image=image, margin=args.object_margin)
    plan = image.plan_tiles(level, tile_size=tile_size, overlap=overlap, halo=halo, roi=roi,
                            physical=bool(args.physical), max_tile_voxels=args.max_tile_voxels, resize=args.resize,
                            objects=objects, per_object=args.per_object)

    plans = plan if isinstance(plan, list) else [plan]
    n_tiles = sum(len(p.tiles) for p in plans)
    if objects and not n_tiles:
        print("No objects found: no tiles.")
    for k, one in enumerate(plans):
        if not one.tiles and objects:
            continue
        if k == 20:
            print(f"... and {len(plans) - 20} more box(es)")
            break
        counts = " x ".join(f"{one.counts[ax]} ({ax})" for ax in one.axes)
        name = f"objects {' '.join(map(str, one.object_ids))}: " if one.object_ids is not None else ""
        print(f"{name}{len(one.tiles)} tile(s): {counts}; tile size {one.tile_size}, overlap {one.overlap}, "
              f"halo {one.halo}; largest read {one.max_load_voxels} voxels (halo included)")
        if objects:
            region = ", ".join(f"{ax} {lo}:{hi}" for ax, (lo, hi) in one.roi.items())
            print(f"  in {region}; {one.empty_tiles} tile(s) without objects left out")
    if len(plans) > 1:
        print(f"{n_tiles} tile(s) in {len(plans)} box(es)")
    if args.dry_run:
        print("Dry run: nothing written.")
        return
    name = Path(str(args.input_path).rstrip("/")).name
    source_id = args.source_id or (name[:-len(".ome.zarr")] if name.endswith(".ome.zarr") else Path(name).stem)
    write_tiles_csv(plan, args.output_csv, source_id, str(args.input_path))
    print(f"Wrote {args.output_csv}")


def _split_names(cell, column: str) -> List[str]:
    """Space separated names of a batch CSV cell; quote a name with spaces: "Alexa 488" Brightfield."""
    try:
        return shlex.split(str(cell))
    except ValueError:
        raise ValueError(
            f"Unbalanced quote in the {column!r} cell {str(cell)!r} of the batch CSV. Quote names with spaces "
            f"with double quotes, e.g. \"Alexa 488\" Brightfield (Excel drops a leading ' when it saves)."
        ) from None


def convert_mosaic_batch(args):
    """Runmode to fuse a batch of mosaics listed in a CSV file."""
    csv_path = getattr(args, "input_file", args)  # parsed arguments or a path
    print(f"Fusing a batch of mosaics from {csv_path}")
    database = pd.read_csv(csv_path)
    print(database)
    columns = database.columns
    not_fused = []
    skipped = []
    for _, v in database.iterrows():
        print("-" * 20)
        kwargs = {
            "input_path": v["input"],
            "zarr_path": v["output"],
            "microscope": v["microscope"] if "microscope" in columns and _present(v.get("microscope")) else None,
            **_batch_row_kwargs(v, columns),
        }
        for key in ("downsample", "read_downsample"):  # read_downsample: the earlier column name
            if key in columns and _present(v.get(key)):
                kwargs["read_downsample"] = _int_triplet(str(v[key]))
        for key in ("transforms_only", "register_cameras"):
            if key in columns and _present(v.get(key)):
                kwargs[key] = parse_bool(v[key])
        for key in ("projection", "blend", "midline_axis", "out_dtype", "data_type", "label_offsets",
                    "label_mapping", "temp_dir", "transforms", "register_model", "register_channel"):
            if key in columns and _present(v.get(key)):
                kwargs[key] = str(v[key]).strip()
        for key in ("channels", "groups", "cameras", "fields", "tiles", "skip_tiles"):
            if key in columns and _present(v.get(key)):
                kwargs[key] = _split_names(v[key], key)
        # float: pandas reads a number in a column with empty cells as 3.0
        if "timepoints" in columns and _present(v.get("timepoints")):
            kwargs["timepoints"] = [int(float(t)) for t in str(v["timepoints"]).split()]
        if "reference_timepoint" in columns and _present(v.get("reference_timepoint")):
            kwargs["reference_timepoint"] = _timepoint_cell(v["reference_timepoint"])
        if "read_workers" in columns and _present(v.get("read_workers")):
            kwargs["read_workers"] = int(v["read_workers"])
        if "sigmoid_steepness" in columns and _present(v.get("sigmoid_steepness")):
            kwargs["sigmoid_steepness"] = float(v["sigmoid_steepness"])
        if "flatfield" in columns and _present(v.get("flatfield")):
            kwargs["flatfield"] = parse_bool(v["flatfield"])
        kwargs["dry_run"] = bool(getattr(args, "dry_run", False))
        try:
            if not mosaic_convert(**kwargs):
                not_fused.append(str(v["output"]))
        except FileExistsError as error:
            print(f"WARNING: row skipped: {error}", file=sys.stderr)
            skipped.append(str(v["output"]))
    if not_fused:
        print(f"ERROR: {len(not_fused)} row(s) not fused (tiles from several fields): {', '.join(not_fused)}")
    _warn_rows_skipped(skipped)


# ---------------------------------------------------------------------------
# Chromatic shift: chromatic-shift / chromatic-shift --batch
# ---------------------------------------------------------------------------

#: Options of ``estimate_chromatic_shift`` exposed on the command line.
_ESTIMATE_OPTIONS = ("timepoint", "max_shift", "coarse_level", "refine_level", "n_regions", "crop_yx",
                     "min_z_normal", "min_correlation", "threshold")


def _timepoint_cell(value) -> Union[int, str]:
    """A timepoint or ``all`` from a batch CSV cell (pandas reads 3 in a column with empty cells as 3.0)."""
    text = str(value).strip().lower()
    return "all" if text == "all" else int(float(text))


def _parse_shifts(value) -> Any:
    """``--shifts`` values or batch cell: one number per channel, or the path to a JSON report."""
    tokens = [str(v) for v in value] if isinstance(value, (list, tuple)) else str(value).split()
    if len(tokens) == 1 and Path(tokens[0]).is_file():
        import json

        return json.loads(Path(tokens[0]).read_text())
    try:
        return [float(t) for t in tokens]
    except ValueError as exc:
        raise ValueError(
            f"Invalid shifts {value!r}: give one number per channel or the path to a JSON report."
        ) from exc


def _print_shift_report(report: Dict[str, Any]) -> None:
    names = report.get("channel_names") or []
    unit = report.get("unit") or ""
    ref = report.get("reference_channel", 0)
    for c, shift in enumerate(report["shifts"]):
        name = names[c] if c < len(names) else f"channel {c}"
        if c == ref:
            print(f"  {name}: reference")
            continue
        surfaces = (report.get("surface_shifts") or [None] * (c + 1))[c] or {}
        print(
            f"  {name}: {shift:+.2f} {unit} (coarse {report['coarse_shifts'][c]:+.2f}, "
            f"{report['n_regions_used'][c]} regions, spread {report['spread'][c]}, "
            f"lower {surfaces.get('lower')}, upper {surfaces.get('upper')})"
        )
    for warning in report.get("warnings") or []:
        print(f"  WARNING: {warning}")


def chromatic_shift_correct(
    input_path: str,
    zarr_path: Optional[str] = None,
    *,
    report_path: Optional[str] = None,
    shifts: Any = None,
    reference_channel: Any = 0,
    extent: str = "union",
    order: int = 1,
    include_groups: bool = True,
    include_labels: bool = True,
    overwrite: bool = False,
    num_workers: Optional[int] = None,
    fail_on_warning: bool = False,
    **estimate_kwargs,
) -> Dict[str, Any]:
    """Measure the Z chromatic shift of an OME-Zarr image and write a corrected copy.

    Without ``zarr_path`` only the estimate runs (and is saved to
    ``report_path`` when given). ``shifts`` (one value per channel, a report
    dict or the path to a JSON report) skips the estimate. With
    ``fail_on_warning`` a report with warnings stops before anything is
    written except the report. Returns the report, or the given shifts. An existing
    output or report raises ``FileExistsError`` unless ``overwrite`` is given.
    """
    if zarr_path is not None:
        _refuse_output(zarr_path, overwrite=overwrite, input_path=input_path)
    if report_path is not None and Path(report_path).exists() and not overwrite:
        raise FileExistsError(f"{report_path} already exists; {_OVERWRITE_HINT} to replace it, or choose another path.")

    z = mm.ZarrManager(path=str(input_path))
    names = list(z.metadata.get("channel_names") or [])

    if shifts is not None:
        report = shifts if isinstance(shifts, dict) else _parse_shifts(shifts)
        print(f"Using the given shifts: {report['shifts'] if isinstance(report, dict) else report}")
    else:
        ref = resolve_channel(reference_channel, names, metadata_axis_size(z.metadata, "c"))
        options = {k: v for k, v in estimate_kwargs.items() if k in _ESTIMATE_OPTIONS and v is not None}
        if options.get("refine_level") == "none":
            options["refine_level"] = None
        print(f"\n--->Estimating the chromatic shift of {input_path} (reference: {names[ref] if ref < len(names) else ref}, "
              f"timepoint: {options.get('timepoint', 0)})")
        report = z.estimate_chromatic_shift(reference_channel=ref, **options)
        _print_shift_report(report)

    if report_path is not None:
        import json

        if Path(report_path).exists():
            print(f"WARNING: replacing the existing report {report_path}", file=sys.stderr)
        Path(report_path).parent.mkdir(parents=True, exist_ok=True)
        Path(report_path).write_text(json.dumps(report, indent=2))
        print(f"Report saved to {report_path}")

    if fail_on_warning and isinstance(report, dict) and report.get("warnings"):
        raise SystemExit(f"Chromatic shift estimate of {input_path} has warnings; nothing written (--fail_on_warning).")

    if zarr_path is None:
        return report

    print(f"\n--->Writing the corrected dataset to {zarr_path}")
    z.apply_chromatic_shift(
        zarr_path,
        report,
        extent=extent,
        order=int(order),
        include_groups=bool(include_groups),
        include_labels=bool(include_labels),
        overwrite=bool(overwrite),
        num_workers=num_workers,
    )
    print(f"Saved {zarr_path}")
    return report


def _chromatic_shift_kwargs(args) -> Dict[str, Any]:
    kwargs = _options(args)
    if "report" in kwargs:
        kwargs["report_path"] = kwargs.pop("report")
    return kwargs


def chromatic_shift_single(args):
    """Runmode to correct the chromatic shift of one OME-Zarr image."""
    chromatic_shift_correct(**_chromatic_shift_kwargs(args))


def chromatic_shift_batch(args):
    """Runmode to correct the chromatic shift of every OME-Zarr image listed in a CSV file."""
    csv_path = getattr(args, "input_file", args)  # parsed arguments or a path
    print(f"Correcting the chromatic shift of a batch from {csv_path}")
    database = pd.read_csv(csv_path)
    print(database)
    columns = database.columns

    def cell(v, key):
        return v.get(key) if key in columns and _present(v.get(key)) else None

    skipped = []
    for _, v in database.iterrows():
        print("-" * 20)
        kwargs: Dict[str, Any] = {"input_path": v["input"], "zarr_path": cell(v, "output")}
        for key, cast in (("report", str), ("shifts", str), ("reference_channel", str), ("extent", str),
                          ("refine_level", str), ("timepoint", int), ("coarse_level", int), ("n_regions", int),
                          ("crop_yx", int), ("order", int), ("num_workers", int), ("max_shift", float),
                          ("min_z_normal", float), ("min_correlation", float), ("threshold", float)):
            value = cell(v, key)
            if value is not None:
                kwargs["report_path" if key == "report" else key] = cast(value).strip() if cast is str else cast(value)
        if kwargs.get("refine_level") not in (None, "none"):
            kwargs["refine_level"] = int(kwargs["refine_level"])
        for key in ("include_groups", "include_labels", "overwrite", "fail_on_warning"):
            value = cell(v, key)
            if value is not None:
                kwargs[key] = parse_bool(value)
        try:
            chromatic_shift_correct(**kwargs)
        except FileExistsError as error:
            print(f"WARNING: row skipped: {error}", file=sys.stderr)
            skipped.append(str(v["input"]))
    _warn_rows_skipped(skipped)


# ---------------------------------------------------------------------------
# Pixel size: resample / resample --batch
# ---------------------------------------------------------------------------

@records("Resample", "Resampling")
def resample_zarr(
    input_path: str,
    zarr_path: str,
    pixel_size: Any,
    *,
    fast: bool = False,
    include_groups: bool = True,
    include_labels: bool = True,
    overwrite: bool = False,
    num_workers: Optional[int] = None,
) -> None:
    """Write a copy of an OME-Zarr image with a new pixel size (one value, or three in Z Y X order)."""
    _refuse_output(zarr_path, overwrite=overwrite, input_path=input_path)
    sizes = [float(v) for v in (str(pixel_size).split() if isinstance(pixel_size, str) else pixel_size)]
    if len(sizes) not in (1, 3):
        raise ValueError(f"Invalid pixel size {pixel_size!r}: give one value, or three in Z Y X order.")

    z = mm.ZarrManager(path=str(input_path))
    print(f"\n--->Resampling {input_path} from {z.metadata['scales'][0]} to {sizes} ({z.metadata.get('units')})")
    z.resample_to_zarr(
        zarr_path,
        sizes[0] if len(sizes) == 1 else sizes,
        fast=bool(fast),
        include_groups=bool(include_groups),
        include_labels=bool(include_labels),
        overwrite=bool(overwrite),
        num_workers=num_workers,
    )
    print(f"Saved {zarr_path}")


def resample_single(args):
    """Runmode to resample one OME-Zarr image."""
    resample_zarr(**_options(args, drop_unset=False))


def resample_batch(args):
    """Runmode to resample every OME-Zarr image listed in a CSV file."""
    csv_path = getattr(args, "input_file", args)  # parsed arguments or a path
    print(f"Resampling a batch from {csv_path}")
    database = pd.read_csv(csv_path)
    print(database)
    columns = database.columns

    skipped = []
    for _, v in database.iterrows():
        print("-" * 20)
        kwargs: Dict[str, Any] = {"input_path": v["input"], "zarr_path": v["output"], "pixel_size": str(v["pixel_size"])}
        for key in ("fast", "include_groups", "include_labels", "overwrite"):
            if key in columns and _present(v.get(key)):
                kwargs[key] = parse_bool(v[key])
        if "num_workers" in columns and _present(v.get("num_workers")):
            kwargs["num_workers"] = int(v["num_workers"])
        try:
            resample_zarr(**kwargs)
        except FileExistsError as error:
            print(f"WARNING: row skipped: {error}", file=sys.stderr)
            skipped.append(str(v["input"]))
    _warn_rows_skipped(skipped)


# ---------------------------------------------------------------------------
# Empty stores and in-place pyramids: allocate / pyramid
# ---------------------------------------------------------------------------

def _single_or_tuple(values):
    """A one-value CLI list as a scalar, else a tuple (``None`` stays ``None``)."""
    if values is None:
        return None
    values = list(values)
    return values[0] if len(values) == 1 else tuple(values)


def allocate_single(args):
    """Runmode creating an empty OME-Zarr image from a template or an explicit geometry."""
    from zarrsmith.utils.allocate import allocate_zarr

    _refuse_output(args.out, overwrite=args.overwrite, input_path=args.template)
    translation = args.translation
    if translation is not None:
        translation = True if len(translation) == 0 else tuple(translation)
    compression = _compression_kwargs(args.compressor, args.compressor_level)
    units = None if args.units is None else (args.units[0] if len(args.units) == 1 else tuple(args.units))
    root = allocate_zarr(
        args.out,
        template=args.template,
        size=args.size,
        axes=args.axes,
        scale=_single_or_tuple(args.scale),
        units=units,
        time_increment=args.time_increment,
        dtype=args.dtype,
        data_type=args.data_type,
        channel_names=args.channel_names,
        channel_colors=args.channel_colors,
        num_channels=args.num_channels,
        crop=args.crop,
        chunk_size=args.chunk_size,
        shards=_normalize_shards(args.shards),
        shard_target_mb=args.shard_target_mb,
        num_levels=args.num_levels,
        downscale_factor=_single_or_tuple(args.downscale_factor),
        start_level=args.start_level,
        translation=translation,
        zarr_format=args.zarr_format,
        extra_attributes=args.attrs,
        name=args.name,
        overwrite=args.overwrite,
        track_writes=False if args.track_writes is None else (args.track_writes or True),
        **compression,
    )
    level0 = root["0"]
    print(f"Created {args.out}: zarr v{root.metadata.zarr_format}, shape {tuple(level0.shape)}, "
          f"dtype {level0.dtype}, chunks {tuple(level0.chunks)}, shards {level0.shards}")


def _pyramid_groups(z, groups) -> List[Optional[str]]:
    """Group paths of ``zarrsmith pyramid --group`` (``None`` is the root image)."""
    if not groups:
        return [None]
    if any(str(g).lower() == "all" for g in groups):
        return [None] + list(z.groups) + [f"labels/{name}" for name in z.labels]
    return [None if g in ("/", "") else g for g in groups]


def pyramid_single(args):
    """Runmode building the pyramid of an OME-Zarr image in place. Each image built records a step in its
    provenance. When parallel jobs wrote level 0 (``fuse --allocate_only``, ``allocate --track_writes``):
    if every one of them is recorded, their working state (allocation, job and region records) is summed
    up in that step and removed, as it was needed only until now; if some of level 0 is missing, a warning
    lists it, the step records it, and the state is kept so the missing jobs can still run (then build
    the pyramid again)."""
    from zarrsmith.mosaic_manager.fusion import PROVENANCE_KEY, finish_fusion_jobs, fusion_status
    from zarrsmith.utils.provenance import recording
    from zarrsmith.utils.write_records import finish_tracking, tracking, write_status

    z = mm.ZarrManager(path=str(args.zarr_path), mode="r+")
    groups = _pyramid_groups(z, args.group)
    missing = {}  # group -> what level 0 still lacks
    if (z.root.attrs.asdict().get(PROVENANCE_KEY) or {}).get("allocation"):  # fuse --allocate_only
        missing[None] = fusion_status(args.zarr_path)
    tracked = {group for group in groups if tracking(z.root, group)}  # allocate --track_writes
    for group in tracked:
        missing[group] = missing.get(group, []) + write_status(args.zarr_path, group=group)
    for group, lines in missing.items():
        if lines:
            where = args.zarr_path if group is None else f"{args.zarr_path}/{group}"
            warnings.warn(f"{where}: level 0 is not complete, so its pyramid is built from an incomplete level 0. "
                          "Still missing:\n  " + "\n  ".join(lines) + "\nThe records of the parallel jobs are "
                          "kept: run the missing jobs, then build the pyramid again.", UserWarning, stacklevel=2)

    for group in groups:
        print(f"\n--->Building the pyramid of {args.zarr_path}{'' if group is None else '/' + group}")
        with recording(args.zarr_path, "Build pyramid", "Pyramid", "zarrsmith pyramid", group=group,
                       parameters=parameters_of(args, drop=("zarr_path", "group")) | {"group": group}) as step:
            z.populate_pyramid(
                group=group,
                num_levels=args.num_levels,
                downscale_factor=_single_or_tuple(args.downscale_factor),
                method=args.method,
                start_level=args.start_level,
                num_workers=args.num_workers,
            )
            if missing.get(group):  # kept: the missing jobs can still run
                step["parameters"]["incomplete_level0"] = missing[group]
            else:  # complete: the parallel jobs' state becomes this step's history, then goes
                if group in tracked:
                    step["parameters"]["parallel_writes"] = finish_tracking(args.zarr_path, group=group)
                if group is None and None in missing:
                    step["parameters"]["parallel_fusion"] = finish_fusion_jobs(args.zarr_path)
    print(f"Saved {args.zarr_path}")


def main(argv=None):
    """Entry point of the ``zarrsmith`` command: ``convert``, ``fuse``, ``resample``, ``chromatic-shift``,
    ``plan-tiles``, ``allocate``, ``fuse-labels`` or ``pyramid``."""
    args = _parse_arguments(argv)
    if hasattr(args, "storage_options"):  # for every remote read of this run, not a command's own option
        from zarrsmith.utils.remote import set_storage_options

        set_storage_options(args.storage_options)
        del args.storage_options
    if hasattr(args, "memory_fraction"):  # for every write of this run (and its worker processes)
        if args.memory_fraction is not None:
            from zarrsmith.utils.ngff import set_memory_fraction

            set_memory_fraction(args.memory_fraction)
        del args.memory_fraction
    if args.renamed_to:
        print(f"Note: `zarrsmith {args.command}` is now `{args.renamed_to}`; the old name still works for now.",
              file=sys.stderr)
    runners = {
        "convert": convert_single,
        "convert_batch": convert_batch,
        "fuse": convert_mosaic_single,
        "fuse_batch": convert_mosaic_batch,
        "chromatic_shift": chromatic_shift_single,
        "chromatic_shift_batch": chromatic_shift_batch,
        "resample": resample_single,
        "resample_batch": resample_batch,
        "allocate": allocate_single,
        "pyramid": pyramid_single,
        "check": check_single,
        "plan_tiles": plan_tiles_single,
        "object_mask": object_mask_single,
        "fuse_labels": fuse_labels_single,
        "project": project_single,
        "threshold": threshold_single,
        "mask": mask_single,
        "measure": measure_single,
        "filter_labels": filter_labels_single,
        "embed": embed_single,
        "zip": zip_single,
        "plate": plate_single,
        "bioimage_archive_zip": bioimage_archive_zip_single,
    }
    # every step this run writes names the command that ran, e.g. "zarrsmith fuse-labels"
    from zarrsmith.utils.provenance import running_as

    name = str(args.renamed_to or args.command).replace("zarrsmith ", "").replace("_", "-")
    command = f"zarrsmith {name}" + (" --batch" if args.mode.endswith("_batch") else "")
    with running_as(command):
        runners[args.mode](args)

if __name__ == "__main__":
    main()