__all__ = ['_parse_arguments']

import argparse
import os
import re
import sys
import textwrap

from zarrsmith import __version__
from zarrsmith.utils.colors import parse_color as _parse_color
from zarrsmith.utils.ngff import DEFAULT_SHARD_TARGET_MB, check_memory_fraction
from zarrsmith.utils.remote import is_remote, remote_output_refusal


class MultilineDefaultsHelpFormatter(
    argparse.RawDescriptionHelpFormatter,
    argparse.ArgumentDefaultsHelpFormatter,
):
    """Formatter that preserves line breaks while still displaying defaults."""
    pass


# Valid type of's
def valid_input_path(x):
    """Validate an existing input file or directory argument; a remote address (https://, s3://, gs://...)
    is passed on as it is, and read where the command supports it."""
    if x is not None and is_remote(x):
        return str(x).strip()
    if x is not None:
        if os.path.isdir(x) or os.path.isfile(x):
            return os.path.abspath(x)
        raise argparse.ArgumentTypeError(f'Input path {x} is not a valid directory')
    return None


#: storage_options keys that carry credentials: never given on the command line (shell history, process list).
_SECRET_OPTIONS = {"key", "secret", "token", "password", "session_token", "access_key", "secret_key",
                   "aws_access_key_id", "aws_secret_access_key", "aws_session_token", "account_key",
                   "sas_token", "client_secret", "credentials"}


def parse_storage_options(value: str):
    """A --storage_options value: a JSON object of fsspec options for remote inputs, without credentials."""
    import json

    try:
        options = json.loads(value)
    except json.JSONDecodeError as e:
        raise argparse.ArgumentTypeError(f"--storage_options must be a JSON object, e.g. "
                                         f"'{{\"endpoint_url\": \"https://s3.example.org\"}}': {e}") from e
    if not isinstance(options, dict):
        raise argparse.ArgumentTypeError("--storage_options must be a JSON object ({...}).")

    def keys(d):
        for k, v in d.items():
            yield str(k).lower()
            if isinstance(v, dict):
                yield from keys(v)

    found = sorted(set(keys(options)) & _SECRET_OPTIONS)
    if found:
        raise argparse.ArgumentTypeError(
            f"--storage_options holds credentials ({', '.join(found)}): never put them on the command line, where "
            "shell history and the process list keep them. Set them in the environment (e.g. AWS_ACCESS_KEY_ID, "
            "AWS_SECRET_ACCESS_KEY) or in a profile (~/.aws, then --storage_options '{\"profile\": \"NAME\"}').")
    return options


def parse_store_list(value: str):
    """A --stores file: one store name (or path relative to the input folder) per line; a CSV's first
    column, under an optional header such as store or segmented_tile_path."""
    path = valid_input_path(value)
    if not os.path.isfile(path):
        raise argparse.ArgumentTypeError(f"--stores {value} is not a file.")
    with open(path, encoding="utf-8") as handle:
        rows = [line.split(",")[0].strip().strip('"') for line in handle if line.strip()]
    if rows and rows[0].lower() in ("store", "stores", "segmented_tile_path", "path", "name"):
        rows = rows[1:]
    if not rows:
        raise argparse.ArgumentTypeError(f"--stores {value} names no store.")
    return [r.rstrip("/").rsplit("/", 1)[-1] if "://" in r else r for r in rows]


def local_input_path(x):
    """An existing local input file or folder; a remote address is refused (for commands that read
    local stores only)."""
    if x is not None and is_remote(x):
        raise argparse.ArgumentTypeError(f"{x} is a remote address: this command reads a local store.")
    return valid_input_path(x)


def local_output_path(x):
    """An output path, made absolute; a remote address is refused (ZarrSmith only reads remote stores)."""
    refusal = remote_output_refusal(x)
    if refusal is not None:
        raise argparse.ArgumentTypeError(refusal)
    return os.path.abspath(x)


def parse_label_mapping(value: str):
    """A --label_mapping value: ``JSON`` (every timepoint) or ``T=JSON`` (timepoint T), as ``(T or None, path)``."""
    head, sep, tail = str(value).partition("=")
    timepoint, path = (int(head), tail) if sep and head.strip().isdigit() else (None, value)
    if not os.path.isfile(path):
        raise argparse.ArgumentTypeError(f"Label mapping {path} is not a file.")
    return timepoint, os.path.abspath(path)


def parse_write_regions(value: str):
    """A --write_regions value ``K/N`` (share K of N of the regions, K from 1 to N) as ``(K, N)``."""
    head, sep, tail = str(value).partition("/")
    if not (sep and head.strip().isdigit() and tail.strip().isdigit()) or not 1 <= int(head) <= int(tail):
        raise argparse.ArgumentTypeError(f"--write_regions must be K/N with 1 <= K <= N (e.g. 3/8), got {value!r}.")
    return int(head), int(tail)


def parse_color(value: str) -> str:
    """A CLI color (6-digit hex code, ``#`` optional, or a matplotlib color name) as ``RRGGBB``;
    see :func:`zarrsmith.utils.colors.parse_color`."""
    try:
        return _parse_color(value)
    except TypeError as error:
        raise argparse.ArgumentTypeError(str(error)) from None

def parse_downscale_factor(value: str):
    """Parse a scalar or anisotropic downscale factor from a CSV cell.

    Examples
    --------
    ``2`` -> 2
    ``1 2 2`` -> (1, 2, 2)
    ``1,2,2`` -> (1, 2, 2)
    """
    if value is None:
        return 2

    text = str(value).strip()
    if text in {'', '-1', 'none', 'null', 'nan'}:
        return 2

    parts = [p for p in re.split(r'[\s,;]+', text) if p]
    if not parts:
        return 2

    try:
        factors = [int(p) for p in parts]
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"Invalid downscale factor '{value}'. Use a scalar like '2' or a sequence like '1 2 2'."
        ) from exc

    if any(f <= 0 for f in factors):
        raise argparse.ArgumentTypeError(
            f"Invalid downscale factor '{value}'. All values must be positive integers."
        )

    return factors[0] if len(factors) == 1 else tuple(factors)


def parse_bool(value) -> bool:
    """Parse a --drop_singleton value or batch CSV cell into a bool."""
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"true", "t", "yes", "y", "1"}:
        return True
    if text in {"false", "f", "no", "n", "0"}:
        return False
    raise argparse.ArgumentTypeError(
        f"Invalid boolean value '{value}'. Use true or false."
    )


def parse_memory_fraction(value) -> float:
    """Parse a --memory_fraction value: a share of the free memory, in (0, 1]."""
    try:
        return check_memory_fraction(value, "--memory_fraction")
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


MEMORY_FRACTION_HELP = ('Share of the free memory (within the memory limit of a Slurm job, or the '
                        'ZARRSMITH_MEMORY_LIMIT environment variable, e.g. 16GB) the writes in flight may use, '
                        'from 0 to 1. Default: 0.5, or the ZARRSMITH_MEMORY_FRACTION environment variable.')


def parse_shards_spec(value):
    """Parse a --shards value or batch CSV cell into "auto" or a shard shape.

    Examples
    --------
    ``auto`` -> ``"auto"``
    ``1 1 8 2160 4096`` -> ``(1, 1, 8, 2160, 4096)``
    ``1,1,8,2160,4096`` -> ``(1, 1, 8, 2160, 4096)``
    """
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        tokens = [str(v).strip() for v in value]
        if len(tokens) == 1 and tokens[0].lower() in {"none", "null", "nan", "-1", ""}:
            return None
    else:
        text = str(value).strip()
        if text == "" or text.lower() in {"none", "null", "nan", "-1"}:
            return None
        tokens = [p for p in re.split(r'[\s,;]+', text) if p]

    if len(tokens) == 1 and tokens[0].lower() == "auto":
        return "auto"

    try:
        return tuple(int(t) for t in tokens)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"Invalid shards value '{value}'. Use 'auto' or a shard shape matching "
            "the dataset's axes, e.g. '1 1 8 2160 4096'."
        ) from exc


def parse_shard_exclude_axes_spec(value):
    """Parse a --shard_exclude_axes value or batch CSV cell into an axis tuple.

    Examples
    --------
    ``t c`` -> ``('t', 'c')``
    ``none`` -> ``()`` (allow every axis to be merged by shards="auto")
    """
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        tokens = [str(v).strip().lower() for v in value]
    else:
        text = str(value).strip()
        if text == "":
            return None
        tokens = [p for p in re.split(r'[\s,;]+', text) if p]
        tokens = [t.lower() for t in tokens]

    if len(tokens) == 1 and tokens[0] in {"none", "null", "nan", "-1"}:
        return ()

    valid = {"t", "c", "z", "y", "x"}
    invalid = [t for t in tokens if t not in valid]
    if invalid:
        raise argparse.ArgumentTypeError(
            f"Invalid shard_exclude_axes {invalid!r}. Must be a subset of t, c, z, y, x, "
            "or 'none' to allow every axis to merge."
        )
    return tuple(tokens)


def _parse_subset_selection(selection: str, axis: str):
    """Parse a per-axis selection from a CLI subset specification."""
    text = selection.strip()
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1].strip()

    if text == "" or text.lower() in {"all", "none", "null", "nan", "*"}:
        return slice(None)

    if axis == "c" and ":" not in text:
        # channels by name (c=DAPI,GFP), or names and indices mixed; numbers stay indices
        tokens = [part.strip().strip('"').strip("'") for part in text.split(",") if part.strip()]
        if any(not part.lstrip("-").isdigit() for part in tokens):
            return [int(part) if part.lstrip("-").isdigit() else part for part in tokens]

    if ":" in text:
        parts = [part.strip() for part in text.split(":")]
        if len(parts) > 3:
            raise argparse.ArgumentTypeError(
                f"Invalid subset selection '{selection}' for axis '{axis}'. "
                "Use 'start:stop[:step]', a comma-separated index list, or a single integer."
            )

        def _maybe_int(value: str):
            return None if value == "" else int(value)

        try:
            start = _maybe_int(parts[0])
            stop = _maybe_int(parts[1]) if len(parts) > 1 else None
            step = _maybe_int(parts[2]) if len(parts) > 2 else None
        except ValueError as exc:
            raise argparse.ArgumentTypeError(
                f"Invalid subset selection '{selection}' for axis '{axis}'. "
                "Slice bounds must be integers."
            ) from exc

        if step == 0:
            raise argparse.ArgumentTypeError(
                f"Invalid subset selection '{selection}' for axis '{axis}'. Step cannot be 0."
            )
        return slice(start, stop, step)

    if "," in text:
        try:
            return [int(part.strip()) for part in text.split(",") if part.strip()]
        except ValueError as exc:
            raise argparse.ArgumentTypeError(
                f"Invalid subset selection '{selection}' for axis '{axis}'. "
                "Use integers separated by commas."
            ) from exc

    try:
        return int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"Invalid subset selection '{selection}' for axis '{axis}'. "
            "Use a single integer, a comma-separated list, or a slice like '0:10:2'."
        ) from exc


def parse_subset_spec(value: str):
    """Parse a compact axis subset string into kwargs for subset_dataset().

    Examples
    --------
    ``y=10:100:2;x=20:80`` -> ``{"Y": slice(10, 100, 2), "X": slice(20, 80, None)}``
    ``z=0:10;c=0,2`` -> ``{"Z": slice(0, 10, None), "C": [0, 2]}``
    ``c=DAPI,GFP`` -> ``{"C": ["DAPI", "GFP"]}`` (channel names, resolved against the dataset)
    """
    if value is None:
        return None

    text = str(value).strip()
    if text == "" or text.lower() in {"none", "null", "nan", "-1"}:
        return None

    subset = {}
    for raw_spec in re.split(r"[;\n]+", text):
        spec = raw_spec.strip()
        if not spec:
            continue
        if "=" not in spec:
            raise argparse.ArgumentTypeError(
                f"Invalid subset specification '{value}'. "
                "Use axis=selection pairs separated by semicolons, e.g. 'y=10:100:2;x=20:80'."
            )
        axis, selection = spec.split("=", 1)
        axis = axis.strip().lower()
        if axis not in {"t", "c", "z", "y", "x"}:
            raise argparse.ArgumentTypeError(
                f"Invalid axis '{axis}' in subset specification '{value}'. "
                "Supported axes are t, c, z, y, and x."
            )
        subset[axis.upper()] = _parse_subset_selection(selection, axis)

    return subset



_OVERWRITE_HELP = ('Replace an existing output. Without it a non-empty output is refused. Only a Zarr store '
                   'is ever replaced: any other non-empty folder is refused in all cases.')


# ---------------------------------------------------------------------------------------
# Help layout: every command lists its options in the same sections, in this order:
#   Input and output | Input | What to read | <the command's own sections> | Pyramid |
#   Storage layout | Channel metadata | Performance | Run
# Options marked advanced (most of Storage layout, Channel metadata, Performance, and a few
# fine-tuning options) are only shown by `zarrsmith <command> --help-all`; they work either way.
# ---------------------------------------------------------------------------------------

_ADVANCED = '_zarrsmith_advanced'


def _section(parser, title, advanced=False):
    group = parser.add_argument_group(title)
    setattr(group, _ADVANCED, advanced)
    return group


def _add(group, *flags, advanced=None, **kwargs):
    """``group.add_argument`` that marks the option as advanced (hidden without --help-all)."""
    action = group.add_argument(*flags, **kwargs)
    setattr(action, _ADVANCED, getattr(group, _ADVANCED, False) if advanced is None else advanced)
    return action


class _DeprecatedOption(argparse.Action):
    """An old spelling of an option: still works, with a warning naming the new one; not in the help."""

    def __init__(self, option_strings, dest, new=None, base='store', **kwargs):
        self.new, self.base = new, base
        if base in ('store_true', 'store_false'):
            kwargs['nargs'] = 0
        kwargs.setdefault('default', argparse.SUPPRESS)
        kwargs['help'] = argparse.SUPPRESS
        super().__init__(option_strings, dest, **kwargs)

    def __call__(self, parser, namespace, values, option_string=None):
        print(f"Note: {option_string} is now {self.new}; the old spelling still works for now.", file=sys.stderr)
        value = {'store_true': True, 'store_false': False}.get(self.base, values)
        setattr(namespace, self.dest, value)


def _deprecated(group, *flags, dest, new, **kwargs):
    group.add_argument(*flags, dest=dest, action=_DeprecatedOption, new=new, **kwargs)


class _DtypeOrDataType(argparse.Action):
    """fuse ``-dt/--dtype``: the output dtype. ``-dt`` used to be ``--data_type``, so ``-dt label``
    and ``-dt intensity`` still set the data type, with a note."""

    def __call__(self, parser, namespace, values, option_string=None):
        if str(values).lower() in ('intensity', 'label'):
            print(f"Note: {option_string} {values} sets the data type: {option_string} is now the output dtype, "
                  f"use -dty/--data_type {values}.", file=sys.stderr)
            namespace.data_type = str(values).lower()
        else:
            namespace.out_dtype = values


def _finish_help(parser, command, show_all):
    """Hide the advanced options unless --help-all, and say how many there are."""
    hidden = [a for a in parser._actions if getattr(a, _ADVANCED, False) and a.help is not argparse.SUPPRESS]
    _add(parser._optionals, '--help-all', action='store_true',
         help='Show every option, including storage layout, channel metadata and performance options.')
    if show_all or not hidden:
        return
    for action in hidden:
        action.help = argparse.SUPPRESS
    note = f"{len(hidden)} more options (storage layout, channel metadata, performance, fine tuning): " \
           f"`zarrsmith {command} --help-all`."
    parser.epilog = f"{parser.epilog}\n\n{note}" if parser.epilog else note


# ---- Sections shared by several commands -----------------------------------------------

def _io_section(parser, *, input_help, output_help='Path to the output .ome.zarr.', batch=True,
                required=False, output_type=local_output_path, input_type=None):
    group = _section(parser, 'Input and output' + (' (or --batch)' if batch and not required else ''))
    _add(group, '-i', '--input_path', required=required, type=input_type or valid_input_path, help=input_help)
    _add(group, '-z', '--zarr_path', required=required, type=output_type, help=output_help)
    if batch and not required:
        _add(group, '--batch', metavar='CSV', type=valid_input_path,
             help='Run every row of this CSV file instead (see the description above).')
    return group


PARALLEL_HELP = """\
    Parallel jobs: fuse one large output in several jobs (e.g. a cluster job array), in three steps.
    Give every step the same input and options; only --timepoints and --write_regions may differ.
      1. --allocate_only creates the output, with every pyramid level and its metadata, empty.
      2. Every job runs with --write_regions K/N, and with --timepoints to split the timepoints too:
         level 0 is cut into regions of whole shards (chunks without shards), and job K of N writes
         share K of them into the output, nothing else. Jobs never write the same file, and shares
         1/N ... N/N together cover the timepoints they are given. A job split by timepoint only
         writes every region of its timepoints: --write_regions (no K/N) --timepoints 40 41 ...
      3. zarrsmith pyramid -z OUTPUT, once every job is done, builds the levels and display windows.
         Every job leaves a record next to the output (OUTPUT.write_regions/): the pyramid step warns
         about the timepoints and shares still missing and keeps the records, so those jobs can still run
         (then build the pyramid again); once every job is recorded, the records are removed.
"""


def _parallel_section(parser):
    group = _section(parser, 'Parallel jobs (see the description)')
    _add(group, '-ao', '--allocate_only', action='store_true',
         help='Create the output, with every pyramid level and its metadata, without fusing anything: jobs then '
              'fuse into it with --write_regions.')
    _add(group, '-wr', '--write_regions', type=parse_write_regions, metavar='K/N', nargs='?', const=(1, 1),
         help='Fuse into the output made by --allocate_only (same input and options) instead of creating it: write '
              'share K of N of its level-0 regions (K from 1 to N), or all of them without K/N, for --timepoints '
              '(default: all of the output\'s), nothing else. E.g. 3/8 in the third of eight jobs '
              '(${SLURM_ARRAY_TASK_ID}/8 in a job array); no K/N for jobs split by timepoint only. Then run '
              'zarrsmith pyramid.')


def _pyramid_section(parser, *, infer=False, start_level=False, defaults=None, method=True,
                     num_levels_help='Number of pyramidal levels.',
                     factor_help='Pyramid downsampling factor. Use one value for isotropic downsampling or three '
                                 'values for anisotropic Z Y X factors, e.g. -df 1 2 2.'):
    defaults = defaults or {}
    group = _section(parser, 'Pyramid')
    _add(group, '-nl', '--num_levels', type=int, metavar='N', help=num_levels_help, **defaults.get('num_levels', {}))
    _add(group, '-df', '--downscale_factor', nargs='+', type=int, metavar='FACTOR', help=factor_help,
         **defaults.get('downscale_factor', {}))
    if method:
        _add(group, '-me', '--method', choices=['mean', 'nearest', 'mode'],
             help='Downsampling method of the pyramid levels. Default: mean for intensity data, nearest for labels.')
    if infer:
        _add(group, '-idf', '--infer_downscale_factors', metavar='IMAGE', type=valid_input_path,
             help='Make the pyramid follow this OME-Zarr image from --start_level on: the same number of '
                  'levels below it and the same factor between them, so level k of the output matches level '
                  'start + k of the image (e.g. labels of an image segmented at a coarser level). '
                  '--num_levels/--downscale_factor override it.')
        _add(group, '-sl', '--start_level', type=int, default=0, metavar='LEVEL',
             help='Level of --infer_downscale_factors that the output\'s level 0 matches.')
    if start_level:
        _add(group, '-sl', '--start_level', default='0', help=start_level)
    return group


def _storage_section(parser, *, chunk_help='Chunk size in TCZYX format, or whatever axes are present in the dataset.',
                     max_size_help='Max chunk size in MB (uncompressed). Default: about 4 MB, about cubic in '
                                   'micrometers (from the voxel size) with at most 32 z planes. Ignored if '
                                   '--chunk_size is provided.',
                     shard_target_help='Target uncompressed shard size in MB, used when --shards auto. Default: '
                                       '512 for convert, 256 for fuse (each fusion worker holds one shard).'):
    group = _section(parser, 'Storage layout', advanced=True)
    _add(group, '-zf', '--zarr_format', choices=[2, 3], type=int, advanced=False,
         help='Output zarr format. Zarr v2 maps to NGFF 0.4 and Zarr v3 maps to NGFF 0.5.')
    _add(group, '-cs', '--chunk_size', nargs='+', type=int, advanced=False, help=chunk_help)
    _add(group, '-ms', '--max_size', type=float, help=max_size_help)
    _add(group, '-sh', '--shards', nargs='+',
         help='Zarr v3 sharding for the output. Use "auto" to size shards automatically, a shard shape matching '
              'the dataset axes, e.g. "-sh 1 1 8 2160 4096", or "none" to disable sharding. With --zarr_format 2 '
              'sharding is not supported and is set to none with a warning. Default: auto.')
    _add(group, '-stm', '--shard_target_mb', type=float, help=shard_target_help)
    _add(group, '-sea', '--shard_exclude_axes', nargs='+',
         help='Axes that --shards auto never merges chunks along, e.g. "-sea t c". Use "none" to allow every '
              'axis to merge. Default: t c.')
    _add(group, '-cp', '--compressor', type=str.lower, choices=['blosc', 'gzip', 'none'],
         help='Codec of the output. "blosc" is Blosc with zstd and byte shuffle, "gzip" needs --zarr_format 2, '
              '"none" stores the chunks uncompressed. Default: blosc.')
    _add(group, '-cpl', '--compressor_level', type=int,
         help='Compression level, 0 to 9. Higher levels write much more slowly and rarely save much space. Default: 1.')
    _add(group, '-ds', '--drop_singleton', type=parse_bool,
         help='Remove singleton t/c/z axes from the output ("true" or "false"). Default: true.')
    return group


def _channel_metadata_section(parser, names_help='Name of channels. Example: -cn bf gfp rfp'):
    group = _section(parser, 'Channel metadata', advanced=True)
    _add(group, '-cn', '--channel_names', nargs='+', help=names_help)
    _add(group, '-cc', '--channel_colors', type=parse_color, nargs='+',
         help='Color(s) of channel(s). It needs to be hex or matplotlib color name. Example: -cc 0000FF cyan 00ff00')
    return group


def _performance_section(parser, *, read_workers=False, temp_dir=False, num_workers_default=None,
                         num_workers_help='Number of threads used to write the zarr in parallel. Default: half of '
                                          'the available cores, capped at 8.'):
    group = _section(parser, 'Performance', advanced=True)
    kwargs = {} if num_workers_default is None else {'default': num_workers_default}
    _add(group, '-nw', '--num_workers', type=int, help=num_workers_help, **kwargs)
    _add(group, '-mf', '--memory_fraction', type=parse_memory_fraction, default=None, help=MEMORY_FRACTION_HELP)
    if read_workers:
        _add(group, '-rw', '--read_workers', type=int, default=0,
             help='Regions fused in parallel (worker processes). Default: 0, chosen from the cores, the regions and '
                  'the free memory, as in the napari widget. Not to be confused with -nw (write threads).')
    if temp_dir:
        _add(group, '-td', '--temp_dir', help=argparse.SUPPRESS)  # deprecated and ignored
    return group


def _run_section(parser, *, dry_run=True, overwrite=True, legacy_overwrite=False, dry_run_help=None):
    group = _section(parser, 'Run')
    if dry_run:
        _add(group, '-dr', '--dry_run', action='store_true', help=dry_run_help or (
            'Print what would be written and stop, writing nothing: the output (axes, size, voxel), its chunks '
            'and shards (size and count), the pyramid levels and, for fuse, the fusion workers; the same recap '
            'as the napari widgets. Only metadata is read (fuse: camera registration is skipped). With --batch: '
            'every row.'))
    if legacy_overwrite:
        _add(group, '-ow', '--overwrite', type=parse_bool, default=False,
             help='Replace an existing output ("true" or "false").')
    elif overwrite:
        _add(group, '-ow', '--overwrite', action='store_true', help=_OVERWRITE_HELP)
    return group


# ---- convert ----------------------------------------------------------------------------

CONVERT_HELP = """\
    Convert a dataset to OME-Zarr, or every dataset listed in a CSV file (--batch).

    Examples:
      zarrsmith convert -i /path/to/dataset -z out.ome.zarr
      zarrsmith convert -i /path/to/file.czi -m zeiss -si 1 -z out.ome.zarr -nl 4 -sh auto
      zarrsmith convert --batch datasets.csv

    The --batch CSV file has the columns input | microscope | output, plus any of
    chunk_size | max_size(MB) | scene_index | zarr_format | downscale_factor | subset | channel_colors |
    channel_names | num_levels | method | shards | shard_target_mb | shard_exclude_axes | compressor | compressor_level |
    drop_singleton | num_workers | overwrite
    with the same meaning as the options below, e.g.
      input            | microscope | output          | chunk_size    | zarr_format | downscale_factor | subset             | num_levels | shards
      /path/to/input_1 | opera      | /path/to/zarr_1 | 1 1 2 512 512 | 3           | 1 2 2            | y=10:100:2;x=20:80 | 3          | auto
      /path/to/input_2 | viventis   | /path/to/zarr_2 |               | 2           | 2                | z=0:10;c=0,2       |            |
    Leave a cell empty for the default. channel_colors can be hex codes or matplotlib color names.
    shards: "auto" (default when empty), an explicit shard shape, or "none". Not supported with zarr_format 2.
    shard_target_mb only applies to shards=auto (default 512). shard_exclude_axes defaults to "t c"
    ("none" lets every axis merge). compressor: "blosc" (default when empty), "gzip" (zarr_format 2 only) or
    "none", in lowercase; compressor_level goes from 0 to 9 (default 1).
    drop_singleton (true/false, default true) removes singleton t/c/z axes.
    method: "mean", "nearest" or "mode" (default when empty: mean for intensity data, nearest for labels).
    num_workers is the number of write threads (default: half of the available cores, capped at 8).
    overwrite (true/false, default false) replaces an existing output; a row whose output is in the way is
    skipped with a warning, and the other rows still run.
"""

CONVERT_MICROSCOPES = ['luxendo', 'opera', 'viventis', 'zeiss', 'evident', 'zarrv04', 'zarr', 'scape']


def _add_convert_arguments(parser, *, legacy=False):
    _io_section(parser, required=legacy, batch=not legacy,
                input_help='Path to input file.' if legacy else 'Path to the input dataset (file or folder).')
    read = _section(parser, 'What to read')
    _add(read, '-m', '--microscope', default=None, choices=CONVERT_MICROSCOPES, type=str,
         help='Microscope used for imaging. Leave empty to auto-detect from the input path.')
    _add(read, '-si', '--scene_index', type=int, help='Scene index for .czi and .vsi files. Default: the first scene.')
    _add(read, '-s', '--subset', type=str,
         help='Subset the input before pyramid generation. Format: axis=selection pairs separated by semicolons, '
              'e.g. "y=10:100:2;x=20:80;c=DAPI,GFP". Use integers, comma-separated indices, or slices like '
              '0:10:2; channels (c) also by name.')
    _pyramid_section(parser)
    _storage_section(parser)
    _channel_metadata_section(parser)
    _performance_section(parser)
    _run_section(parser)


# ---- fuse -------------------------------------------------------------------------------

FUSE_HELP = """\
    Fuse the raw tiles of a mosaic (a raw Luxendo acquisition, an Opera Harmony export, a Zeiss .czi,
    a folder of OME-Zarr stores) into one OME-Zarr image, 3D or a 2D projection (-p max), or every
    mosaic listed in a CSV file (--batch). The output options are those of `zarrsmith convert`;
    -s/--subset crops the fused output (z/y/x in output voxels, after --downsample) and selects
    channels (c). Label tiles of a tiled segmentation: see `zarrsmith fuse-labels`.

    Examples:
      zarrsmith fuse -i /path/to/2026-10-14_103957 -z out_3D.ome.zarr -rds 4 8 8 -nl 3
      zarrsmith fuse -i /path/to/2026-10-14_103957 -z out_MIP.ome.zarr -rds 1 8 8 -p max -b midline
      zarrsmith fuse -i /path/to/2026-10-14_103957 -z field1_MIP.ome.zarr -rds 1 8 8 -p max -fi field1 -st 3-x01-y00
      zarrsmith fuse -i "/path/to/plate-Measurement 1" -z A3_MIP.ome.zarr -p max -fi A3_field1
      zarrsmith fuse -i /path/to/timelapse -z out_t.ome.zarr -rds 4 8 8 -tp 0 1 2 3 -rtp 0
      zarrsmith fuse --batch mosaics.csv

    Tiles that touch or overlap form a field (field0, field1, ... ordered by position; for Opera plates
    one set per well: A3_field0, A3_field1, ...); the fields are listed when the mosaic is loaded. Only
    one field is fused at a time: the first one by default, another with -fi. Tiles from separate fields
    are never fused together: an error is printed and the fusion is not done (in a batch, the other
    rows still run). Opera tiles are flat-field corrected as in Harmony, unless -nff is given.

    A mosaic with several timepoints gives an output with a t axis. The geometry comes from one
    reference timepoint (-rtp, default: the first) and every timepoint is fused with it; -rtp all places
    every timepoint at its own stage positions instead. -tp selects the timepoints to fuse.

    MuVi SPIM acquisitions (two opposing cameras) get one field per stack (sample): field0 for stack 0
    (0-x00-y00, 0-x01-y00, ...). The two camera views are fused into one image: the right one is
    mirrored back, and they are blended along z, each camera on the side it images sharply. Tile ids
    then end with the camera (DAPI/0-x00-y00/right); DAPI/0-x00-y00 still names both cameras.

    A large output can be fused by several jobs at once: see Parallel jobs below.

    Before fusing, the position of every tile at every timepoint is written to
    <output>.transforms.json (fused.ome.zarr -> fused.transforms.json). -tfo only writes this file;
    -tf FILE fuses with the positions of such a file instead of the stage positions.

    The --batch CSV file has the columns input | microscope | output, plus any of the output columns of
    `zarrsmith convert --batch` (chunk_size | max_size(MB) | zarr_format | downscale_factor | subset | channel_colors |
    channel_names | num_levels | method | shards | shard_target_mb | shard_exclude_axes | compressor | compressor_level |
    drop_singleton | num_workers | overwrite)
    and of the fusion columns
    downsample | projection | blend | sigmoid_steepness | channels | groups | cameras | fields | tiles | skip_tiles | timepoints |
    reference_timepoint | midline_axis | out_dtype | data_type | label_offsets | label_mapping | read_workers | temp_dir |
    transforms | transforms_only (true/false) | register_cameras (true/false) | register_model | register_channel |
    flatfield (true/false, Opera only, default true), e.g.
      input                  | microscope | output                 | downsample | projection | blend   | num_levels
      /path/to/acquisition_1 | luxendo    | /path/to/acq1_3D.zarr  | 4 8 8      | none       | sigmoid | 3
      /path/to/acquisition_1 | luxendo    | /path/to/acq1_MIP.zarr | 1 8 8      | max        | midline |
    Leave a cell empty for the default. Lists (channels, groups, fields, tiles, skip_tiles, timepoints, channel_names...) are space
    separated; put a name that contains spaces in double quotes in channels, groups, cameras, fields, tiles and
    skip_tiles, e.g. "Alexa 488" Brightfield.
    The napari "Mosaic Fusion" widget writes such files with "Append to batch CSV".

""" + PARALLEL_HELP

FUSE_MICROSCOPES = ['luxendo', 'opera', 'zeiss', 'zarr']

_MOSAIC_STORAGE_HELP = dict(
    chunk_help='Output chunk size in C Z Y X (C Y X for projections) order, after T for several timepoints.',
    max_size_help='Max output chunk size in MB (default about 4 MB). Ignored if --chunk_size is provided.',
)


def _add_fuse_arguments(parser, *, legacy=False):
    _io_section(parser, required=legacy, batch=not legacy,
                input_help='Acquisition folder.' if legacy else
                'Acquisition folder (for Luxendo: the folder containing raw/; for Opera: the Harmony export '
                'containing Images/).')

    read = _section(parser, 'What to read')
    _add(read, '-m', '--microscope', default=None, choices=FUSE_MICROSCOPES, type=str,
         help='Microscope of the mosaic. Leave empty to auto-detect (raw Luxendo acquisitions, Opera Harmony '
              'exports with Images/Index.xml, Zeiss .czi files, folders of OME-Zarr stores placed at their '
              'NGFF translation).')
    _add(read, '-si', '--scene_index', type=int,
         help='Scene of a Zeiss mosaic to load (default: all of them, one field per scene).')
    _add(read, '-nff', '--no_flatfield', dest='flatfield', action='store_false',
         help='Opera: do not apply the flat-field correction stored by Harmony (applied by default, as in the '
              'images stitched by Harmony).')
    _add(read, '-ch', '--channels', nargs='+', help='Tile channels to fuse, in output order. Default: all.')
    _add(read, '-gr', '--groups', nargs='+', help='Tile groups to fuse (e.g. L R). Default: all.')
    _deprecated(read, '-g', dest='groups', new='-gr/--groups', nargs='+')
    _add(read, '-cam', '--cameras', nargs='+',
         help='Cameras to fuse (MuVi SPIM: left right). Default: all, blended into one image.')
    _add(read, '-fi', '--fields', nargs='+',
         help='Field to fuse (the output fits it): fields are groups of touching tiles, named field0, field1, '
              '... by position and listed when the mosaic is loaded. Tiles from several fields are not fused '
              '(an error is printed). Default: the first field (field0), unless --tiles is given.')
    _deprecated(read, '-f', dest='fields', new='-fi/--fields', nargs='+')
    _add(read, '-tl', '--tiles', nargs='+',
         help='Only fuse these tiles (the output fits them): stacks such as 1-x00-y00 (every channel), or '
              '"channel/stack" ids such as cFos-647/1-x00-y00. Default: all.')
    _deprecated(read, '-t', dest='tiles', new='-tl/--tiles', nargs='+')
    _add(read, '-st', '--skip_tiles', nargs='+',
         help='Tiles to leave blank (not read; the output keeps its full size): "channel/stack" ids such as '
              'cFos-647/1-x00-y00, or a stack such as 1-x00-y00 for every channel.')
    _add(read, '-tp', '--timepoints', nargs='+', type=int,
         help='Timepoints to fuse, as listed when the mosaic is loaded. More than one gives an output with a '
              't axis. Default: all.')
    _add(read, '-rtp', '--reference_timepoint', type=parse_timepoint_or_all,
         help='Timepoint whose tiles set the geometry (output size, tile positions, transitions): every '
              'timepoint is fused with it. It need not be among --timepoints. "all" places every timepoint '
              'at its own stage positions instead. Default: the first timepoint.')
    if not legacy:
        _add(read, '--stores', dest='tile_stores', type=parse_store_list, metavar='FILE', advanced=True,
             help='For a folder of OME-Zarr tile stores: read only the stores this file names (one per line, or '
                  'the first column of a CSV), instead of listing the folder. Needed for a remote folder served '
                  'over https, which cannot be listed.')
    _add(read, '-s', '--subset', type=str,
         help='Crop the fused output and/or select channels: axis=selection pairs separated by semicolons, '
              'e.g. "z=0:100;y=200:900;c=1" or "c=DAPI,GFP" (channels by index or name). z/y/x are in output '
              'voxels (after --downsample); slices may not have a step. Timepoints are chosen with --timepoints.')

    fusion = _section(parser, 'Fusion')
    _add(fusion, '-rds', '--read_downsample' if legacy else '--downsample', dest='read_downsample', nargs='+',
         type=int, metavar='FACTOR',
         help='Downsampling applied while reading the tiles (block mean): one value or Z Y X, e.g. -rds 4 8 8. '
              'Default: 1 (full resolution).')
    _add(fusion, '-p', '--projection', choices=['none', 'max', 'sum'], default='none',
         help='"none" writes a 3D volume; "max"/"sum" write a 2D projection along z.')
    _add(fusion, '-b', '--blend', choices=['sigmoid', 'max', 'sum', 'midline', 'none'], default=None,
         help='How overlapping tiles are merged: sigmoid (default for images: smooth transition across every '
              'overlap, between tiles and between tile groups), max, sum (overlaps brighter), midline (each tile '
              'group, e.g. illumination side, up to the middle of the overlap, with a sharp switch there), or none '
              '(no blending: every voxel is copied unchanged from one tile, cut in the middle of each overlap; '
              'the default and the only choice for label data).')
    _add(fusion, '-ss', '--sigmoid_steepness', type=float, advanced=True,
         help='Steepness of the blend=sigmoid transition: higher is sharper. Default: 4 (the switch takes the '
              'central ~27%% of the overlap).')
    _add(fusion, '-ma', '--midline_axis', choices=['x', 'y', 'z'], advanced=True,
         help='Axis along which blend=midline/sigmoid separates the groups (or the cameras). Default: z for the '
              'opposing cameras of a MuVi SPIM, x otherwise.')
    _add(fusion, '-dt', '--dtype', dest='out_dtype', action=_DtypeOrDataType,
         help='Output dtype, e.g. uint16 or float32. Default: input dtype (float32 for blend=sum).')
    _deprecated(fusion, '-od', '--out_dtype', dest='out_dtype', new='-dt/--dtype')
    _add(fusion, '-dty', '--data_type', choices=['intensity', 'label'], default=None,
         help='Write the output as an intensity image or as a label image (tiles of label IDs that already '
              'agree across tiles; needs --blend none, the default for labels, and an integer dtype). Default: '
              'label when every tile is label data (a folder of label stores), else intensity. For a folder of '
              'OME-Zarr stores, it also chooses which stores are read.')
    _deprecated(fusion, '-lo', '--label_offsets', dest='label_offsets', default=None,
                new='`zarrsmith fuse-labels --label_offsets`')
    _deprecated(fusion, '-lm', '--label_mapping', dest='label_mapping', default=None,
                new='`zarrsmith fuse-labels --label_mapping`')

    place = _section(parser, 'Tile positions')
    _add(place, '-tf', '--transforms',
         help='Transforms JSON (written by an earlier fuse, possibly edited) giving the tile positions to use '
              'instead of the stage positions. Tiles not listed keep their stage positions.')
    _add(place, '-tfo', '--transforms_only', action='store_true',
         help='Only compute the transforms and write them (next to the output, <output>.transforms.json): '
              'nothing is fused. Every fuse writes this file before fusing.')
    _add(place, '-rc', '--register_cameras', action='store_true',
         help='MuVi SPIM: register the camera views on the images before fusing. The transform between the right '
              'and the left view (translation and rotation, see --register_model) is measured around the z centre '
              'of the stack, where the fusion hands over from one camera to the other, and applied to the right '
              'view (the detection paths of the two cameras never match exactly, so the stage positions alone '
              'leave a jump). The transforms file records the registration: reuse it with --transforms.')
    _add(place, '-rm', '--register_model', choices=['rigid', 'translation'], default='rigid', advanced=True,
         help='Transform fitted by --register_cameras: rigid (translation and rotation, default; the right view is '
              'resampled on the left grid) or translation (the right view is only moved).')
    _add(place, '-rch', '--register_channel', advanced=True,
         help='Reference channel of --register_cameras (e.g. a nuclear stain such as DAPI): the transform is '
              'measured on it and applied to every channel. "all" registers every channel on its own images (also '
              'corrects a chromatic difference between the cameras; a channel that cannot be registered takes the '
              'transform of the best registered one). Default: the first channel. Timepoints follow '
              '--reference_timepoint: measured at the reference timepoint and applied to all, or at every '
              'timepoint with -rtp all.')

    _pyramid_section(parser, infer=not legacy)
    if not legacy:
        _parallel_section(parser)
    _storage_section(parser, **_MOSAIC_STORAGE_HELP)
    _channel_metadata_section(parser, names_help='Names of the output channels. Example: -cn autofluo cfos')
    _performance_section(parser, read_workers=True, temp_dir=True)
    _run_section(parser, legacy_overwrite=legacy)


# ---- fuse-labels ------------------------------------------------------------------------

FUSE_LABELS_HELP = """\
    Stitch the label stores of a segmentation run tile by tile into one OME-Zarr label image.
    Every store in the folder sits at its own NGFF translation. Tiles numbered separately get an
    offset each (--label_offsets), then the objects cut by a tile edge are merged (--label_mapping,
    e.g. from a label solver). Labels are never blended: every voxel is copied from one tile,
    overlaps are cut in their middle, and the pyramid levels sample voxels instead of averaging them.

    Examples:
      zarrsmith fuse-labels -i tiles/ -z merged.ome.zarr -lo offsets.csv -lm mapping.json
      zarrsmith fuse-labels -i tiles/ -z merged.ome.zarr -lo offsets.csv -lm mapping.json \\
          --infer_downscale_factors image.ome.zarr --start_level 1
      zarrsmith fuse-labels -i tiles/ -z merged.ome.zarr        (ids already agree across tiles)
      zarrsmith fuse-labels -i tiles/ -z merged.ome.zarr --tiles_csv tiles.csv --label_offset_step 100000 \\
          -lm 0=mapping_t0.json 1=mapping_t1.json ...                  (a time-lapse, one mapping per timepoint)

    --label_offsets is a CSV with the columns store (the store name, with or without .ome.zarr) and
    offset, added to every non-zero id of that store; every store needs one. --label_mapping is a JSON
    {"id": new_id} applied after the offsets; ids not listed are kept. Each tile is given only the
    mapping entries between its offset and the next larger one, so the ids of a tile must stay below
    the next tile's offset. Without either, only stores marked as labels are read, as they are.

    Time-lapses: a store's t axis gives the timepoints 0, 1, ... of its tile, or t_min, t_min + 1, ...
    with a t_min column in --label_offsets (or --tiles_csv). The stores of one tile at different
    timepoints (e.g. segmented in batches of timepoints) name that tile in a tile column (--tiles_csv:
    tile_index): they are fused as one position over time. Objects are merged across tile edges
    within a timepoint: give one mapping per timepoint as T=JSON (T the timepoint), or one JSON for
    every timepoint. Only the mappings of the fused timepoints (--timepoints) are needed.

""" + PARALLEL_HELP


def _add_fuse_labels_arguments(parser):
    _io_section(parser, batch=False, required=True, input_help='Folder of the tile label stores (OME-Zarr).',
                output_help='Path to the merged label .ome.zarr.')
    labels = _section(parser, 'Labels')
    _add(labels, '-lo', '--label_offsets', metavar='CSV', type=valid_input_path,
         help='CSV store,offset: the offset added to every non-zero id of each store.')
    _add(labels, '-lm', '--label_mapping', metavar='[T=]JSON', nargs='+', type=parse_label_mapping,
         help='JSON {"id": new_id}, applied after the offsets (e.g. objects merged across tile edges): one for '
              'every timepoint, or one per timepoint as T=JSON.')
    _add(labels, '--tiles_csv', metavar='CSV', type=valid_input_path,
         help='Instead of --label_offsets: a CSV with the columns tile_index and segmented_tile_path (or store) of '
              'every tile store; each store gets the offset tile_index * --label_offset_step. Optional column '
              't_min: the timepoint of the store\'s first t index (stores of one tile_index are one tile over time).')
    _add(labels, '--label_offset_step', type=int, metavar='N',
         help='With --tiles_csv: the step between the offsets of consecutive tiles.')
    _add(labels, '-dt', '--dtype', dest='out_dtype', default='uint32', help='Output dtype (an integer type).')
    _add(labels, '-tp', '--timepoints', nargs='+', type=int,
         help='Timepoints to fuse (with t_min, the time-lapse\'s timepoints). Default: all of the stores.')
    _pyramid_section(parser, infer=True)
    _parallel_section(parser)
    _storage_section(parser, **_MOSAIC_STORAGE_HELP,
                     shard_target_help='Target uncompressed shard size in MB, used when --shards auto. Default: 256 '
                                       '(each fusion worker holds one shard).')
    _performance_section(parser, read_workers=True)
    _run_section(parser, dry_run_help='Print what would be written and stop, writing nothing: the output, its '
                                      'chunks and shards, the pyramid levels and the fusion workers.')


# ---- check ------------------------------------------------------------------------------

CHECK_HELP = """\
    Check whether an OME-Zarr image can be read as it is, from its metadata only (never the
    pixels, so it takes seconds whatever its size, local or remote), and describe it: OME-Zarr
    version, axes, levels, shapes, chunks, shards, data type and channels. Pipelines use it to skip
    the conversion of inputs that are already usable.

    Examples:
      zarrsmith check -i image.ome.zarr
      zarrsmith check -i image.ome.zarr -lv 0 1 -ch DAPI 2 -ts "y=512;x=512" -r check.json
      zarrsmith check -i https://example.org/data/image.ome.zarr

    The verdict, also the exit status:
      use      (0)  ZarrSmith reads it as it is (warnings, e.g. chunks larger than the tiles, are
                    printed but do not change it)
      convert  (3)  not an OME-Zarr image ZarrSmith reads (not a Zarr store, no OME-NGFF multiscales
                    metadata, or metadata it cannot read): zarrsmith convert writes a copy it reads
      refuse   (4)  converting would not help: a plate, well or bioformats2raw root instead of an
                    image (it names an image inside to give instead), a label image, or a level
                    (-lv) or channel (-ch) that the image does not have
    Any other status is an error of the command itself. The report (-r) holds the verdict, the
    reasons, the warnings and the layout, as JSON.
"""

#: Exit status of ``zarrsmith check`` per verdict.
CHECK_EXIT = {"use": 0, "convert": 3, "refuse": 4}


def _add_check_arguments(parser):
    io = _section(parser, 'Input and output')
    _add(io, '-i', '--input_path', required=True, type=valid_input_path, help='OME-Zarr image to check.')
    _add(io, '-r', '--report', type=local_output_path,
         help='Save the verdict, its reasons, the warnings and the layout (JSON) to this file.')
    needs = _section(parser, 'What will be read')
    _add(needs, '-lv', '--level', type=int, nargs='+', default=[],
         help='Resolution levels that will be read: a level the image does not have is refused. The chunks are '
              'checked at the first one (default: 0).')
    _add(needs, '-ch', '--channels', nargs='+', default=[],
         help='Channels that will be read, by index or name (a number is always an index): one the image does '
              'not have is refused.')
    _add(needs, '-ts', '--tile_size', type=parse_axis_values,
         help='Size of the tiles that will read it, in voxels of the first --level: one value for every spatial '
              f'axis, or per axis, e.g. "y=512;x=512". Larger y/x chunks are a warning. Default: chunks over '
              f'2048 voxels are.')


# ---- plan-tiles -------------------------------------------------------------------------

PLAN_TILES_HELP = """\
    Cut one level of an OME-Zarr image into overlapping tiles for parallel processing, and write
    them to a CSV: one row per tile with its bounds (voxels of that level, half-open [min, max)),
    its forward neighbours and the planned tile size and overlap.

    Examples:
      zarrsmith plan-tiles -i image.ome.zarr -oc tiles.csv -ts 512 -ov 32 -ha 16
      zarrsmith plan-tiles -i image.ome.zarr -oc tiles.csv -ts "y=1024;x=1024" -ov 32 -lv 1
      zarrsmith plan-tiles -i image.ome.zarr -oc tiles.csv -mtv 300000000 -ov 16 -ha 20
      zarrsmith plan-tiles -i image.ome.zarr -oc tiles.csv -ts 100 -ov 5 -ha 10 -pu --roi "y=50:400;x=0:300"

    An axis given a tile size is cut at that size; an axis without one is left whole, unless a tile
    would read more than --max_tile_voxels voxels (halo included, times --resize ** ndim): those axes
    are then cut, choosing the tile counts with the least cut area that fit. A last tile smaller than
    the halo (at least 2 voxels) is merged into the one before it. Tiles are numbered from 1, x
    fastest, then y, then z.

    CSV columns: dataset_id (<id>__<tile_id>), source_dataset_id, tile_id, tile_index, input_uri,
    x_min ... z_max, resolution_level, tile_overlap_<ax>, tile_size_<ax> (the planned size; an axis
    left whole reports its ROI length and overlap 0) and the forward neighbours right_* (next along x),
    bottom_* (along y), behind_* (along z): their dataset_id and tile_index, blank at the end of an axis.

    --objects auto (or a mask from `zarrsmith object-mask`) tiles only where the objects are: the
    tiled region is cut down to the box around the objects of every timepoint, and the tiles whose
    core holds no objects are left out (their neighbours' columns are blank; a fused output keeps 0
    there). object_timepoints lists the timepoints with objects of each tile, so the timepoints of a
    time-lapse without objects can be skipped too. An image without objects gives a CSV without rows.
    A mask made with another tool works too (a label OME-Zarr covering the image, or a TIFF of it);
    --per_object then tiles each object in its own box, and object_ids says which.
      zarrsmith plan-tiles -i field.ome.zarr -oc tiles.csv -mtv 300000000 -ov 16 -ha 20 --objects auto
      zarrsmith plan-tiles -i well.ome.zarr -oc tiles.csv -mtv 300000000 -ov 32 --objects objects.ome.zarr --per_object
"""


def parse_axis_values(value):
    """``--tile_size`` / ``--overlap`` / ``--halo``: one number for every spatial axis, or
    ``"z=16;y=512;x=512"``."""
    if value is None:
        return None
    text = str(value).strip()
    if '=' not in text:
        try:
            return float(text)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"Invalid value '{value}': a number, or e.g. \"y=512;x=512\".") from exc
    out = {}
    for part in re.split(r'[;,\s]+', text):
        if not part:
            continue
        match = re.fullmatch(r'([zyxZYX])=([0-9.eE+-]+)', part)
        if match is None:
            raise argparse.ArgumentTypeError(f"Invalid '{part}': use axis=value with z, y or x, e.g. \"y=512;x=512\".")
        out[match.group(1).lower()] = float(match.group(2))
    return out


def parse_roi_spec(value):
    """``--roi "z=0:40;y=100:900"`` (voxels, or physical units with --physical); a side may be empty."""
    if value is None:
        return None
    roi = {}
    for part in re.split(r'[;,\s]+', str(value).strip()):
        if not part:
            continue
        match = re.fullmatch(r'([zyxZYX])=([0-9.eE+-]*):([0-9.eE+-]*)', part)
        if match is None:
            raise argparse.ArgumentTypeError(f"Invalid ROI '{part}'. Use axis=start:stop, e.g. \"y=100:900;x=0:500\".")
        axis, start, stop = match.groups()
        roi[axis.lower()] = (float(start) if start else None, float(stop) if stop else None)
    return roi or None


def _add_plan_tiles_arguments(parser):
    io = _section(parser, 'Input and output')
    _add(io, '-i', '--input_path', required=True, type=valid_input_path, help='OME-Zarr image to tile.')
    _add(io, '-oc', '--output_csv', required=True, type=local_output_path, help='Path of the tiles CSV.')
    _add(io, '-id', '--source_id',
         help='source_dataset_id of the rows (dataset_id is <id>__<tile_id>). Default: the store name without '
              '.ome.zarr.')
    tiles = _section(parser, 'Tiles')
    _add(tiles, '-lv', '--level', type=int, default=0, help='Pyramid level to tile; the bounds are in its voxels.')
    _add(tiles, '-ts', '--tile_size', type=parse_axis_values,
         help='Tile size: one value for every spatial axis, or per axis, e.g. "y=1024;x=1024". An axis without '
              'one is left whole unless --max_tile_voxels cuts it.')
    _add(tiles, '-ov', '--overlap', type=parse_axis_values, default=0,
         help='Overlap between neighbouring tiles: one value, or per axis.')
    _add(tiles, '-ha', '--halo', type=parse_axis_values, default=0,
         help='Context the processing step reads around each tile: counts towards --max_tile_voxels, and is the '
              'smallest last tile before it is merged into the previous one.')
    _add(tiles, '-mtv', '--max_tile_voxels', type=int,
         help='Most voxels one tile may read, halo included (e.g. what fits in GPU or host memory). Axes without '
              'a tile size are cut to fit it.')
    _add(tiles, '-rs', '--resize', type=float, default=1.0,
         help='Linear factor by which the processing step enlarges each tile (e.g. 30 / diameter for Cellpose); '
              'the budget is checked on voxels * resize ** ndim.')
    _add(tiles, '-roi', '--roi', type=parse_roi_spec,
         help='Part of the level to tile, e.g. "z=0:40;y=100:900". Default: the whole level.')
    _add(tiles, '-pu', '--physical', action='store_true',
         help='--tile_size, --overlap, --halo and --roi are in physical units (the NGFF translation is the centre '
              'of the first voxel). Default: voxels of --level.')
    _add(tiles, '--objects',
         help='Tile only where the objects are: "auto" finds them (as zarrsmith object-mask with its defaults), '
              'or a mask: a label OME-Zarr (from zarrsmith object-mask, or any tool) or a '
              'TIFF of the image, every non-zero voxel an object. Default: tile everything.')
    _add(tiles, '--per_object', action='store_true',
         help='With --objects: tile each object on its own, in the box around it (objects closer than the overlap '
              'together), so the background between them is not tiled; object_ids names the objects of each tile.')
    _add(tiles, '--object_margin', type=int,
         help='With a --objects mask: voxels of the level it is read at by which it is widened, so the cells at '
              'the edge of an object stay inside. Default: 1 (0 for a mask from zarrsmith object-mask, already '
              'widened).')
    _run_section(parser, overwrite=False, dry_run_help='Print the plan (tile counts, sizes, largest read) and '
                                                       'write nothing.')


# ---- chromatic-shift --------------------------------------------------------------------

CHROMATIC_SHIFT_HELP = """\
    Measure the axial (Z) chromatic shift between the channels of an OME-Zarr image on the sample
    itself (its lower and upper surfaces) and write a corrected copy with the same chunks, shards,
    compression and metadata as the input. Only a Z translation per channel is corrected.

    Examples:
      zarrsmith chromatic-shift -i brain.ome.zarr -z brain_csc.ome.zarr -r shift.json
      zarrsmith chromatic-shift -i brain.ome.zarr -r shift.json                  (measure only)
      zarrsmith chromatic-shift -i brain.ome.zarr -z brain_csc.ome.zarr -sf 0 104.4
      zarrsmith chromatic-shift -i other.ome.zarr -z other_csc.ome.zarr -sf shift.json
      zarrsmith chromatic-shift -i brain.ome.zarr -z brain_csc.ome.zarr -r shift.json --fail_on_warning
      zarrsmith chromatic-shift --batch images.csv

    Shifts are corrections in the Z unit (usually micrometer): positive values move a channel
    towards higher Z. The reference channel gets 0.

    The --batch CSV file has the columns input | output (empty: measure only), plus any of
    report | shifts | reference_channel | timepoint | max_shift | coarse_level | refine_level | n_regions |
    crop_yx | min_z_normal | min_correlation | threshold | extent | order | include_groups | include_labels |
    overwrite | num_workers | fail_on_warning, with the same meaning as the options below, e.g.
      input                | output                   | report               | reference_channel | max_shift
      /path/to/a.ome.zarr  | /path/to/a_csc.ome.zarr  | /path/to/a_csc.json  | cFos-647          | 150
      /path/to/b.ome.zarr  | /path/to/b_csc.ome.zarr  |                      | 0                 |
    Leave a cell empty for the default; shifts are space separated.
"""


def parse_timepoint_or_all(value):
    """``--reference_timepoint`` value: a timepoint, or ``all``."""
    text = str(value).strip().lower()
    if text == "all":
        return "all"
    try:
        return int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Invalid timepoint '{value}'. Use a timepoint or 'all'.") from exc


def parse_refine_level(value):
    """``--refine_level`` value: a level index, or ``none`` to skip refinement."""
    text = str(value).strip().lower()
    if text in {"none", "null"}:
        return "none"
    try:
        return int(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Invalid refine level '{value}'. Use a level index or 'none'.") from exc


def _add_chromatic_shift_arguments(parser):
    # Options whose default lives in the library are left out of the namespace when not
    # given (SUPPRESS), so the help shows the real default instead of "(default: None)".
    io = _io_section(parser, input_help='Path to the input OME-Zarr image.', batch=False,
                     output_help='Path to the corrected .ome.zarr. Leave out to only measure the shift.')
    io.title = 'Input and output (or --batch)'
    _add(io, '-r', '--report', type=local_output_path, help='Save the estimate report (JSON) to this file.')
    _add(io, '--batch', metavar='CSV', type=valid_input_path,
         help='Run every row of this CSV file instead (see the description above).')

    est = _section(parser, 'Estimate')
    _add(est, '-sf', '--shifts', default=argparse.SUPPRESS, nargs='+',
         help='Skip the estimate and apply these shifts: one value per channel, or a JSON report from an earlier run.')
    _add(est, '-ref', '--reference_channel', default='0', help='Reference channel, as an index or a channel name.')
    _deprecated(est, '-rc', dest='reference_channel', new='-ref/--reference_channel')
    _add(est, '-tp', '--timepoints', dest='timepoint', default=argparse.SUPPRESS, type=int, metavar='TIMEPOINT',
         help='Timepoint the shift is measured on, an index along the t axis. Every timepoint is corrected with '
              'the same shift. Default: 0.')
    _deprecated(est, '--timepoint', dest='timepoint', new='-tp/--timepoints', type=int)
    _add(est, '-mxs', '--max_shift', default=argparse.SUPPRESS, type=float,
         help='Largest shift searched, in the Z unit. Default: 10%% of the stack depth.')
    _add(est, '-cl', '--coarse_level', default=argparse.SUPPRESS, type=int, advanced=True,
         help='Pyramid level of the coarse estimate. Default: the coarsest level with at least 16 Z planes and '
              '32 pixels in Y and X.')
    _add(est, '-rl', '--refine_level', default=argparse.SUPPRESS, type=parse_refine_level, advanced=True,
         help='Pyramid level of the refinement crops, or "none" to skip refinement. Default: 0.')
    _add(est, '-nr', '--n_regions', default=argparse.SUPPRESS, type=int, advanced=True,
         help='Number of refinement crops. Default: 32.')
    _add(est, '-cy', '--crop_yx', default=argparse.SUPPRESS, type=int, advanced=True,
         help='Crop width in Y and X, in pixels. Default: 64.')
    _add(est, '-mzn', '--min_z_normal', default=argparse.SUPPRESS, type=float, advanced=True,
         help='How flat a surface must be to count as Z-facing (1 = flat). Default: 0.7.')
    _add(est, '-mc', '--min_correlation', default=argparse.SUPPRESS, type=float, advanced=True,
         help='Crops with a lower correlation peak are left out. Default: 0.2.')
    _add(est, '-th', '--threshold', default=argparse.SUPPRESS, type=float, advanced=True,
         help='Sample mask threshold on the 0-1 rescaled coarse image. Default: Otsu.')
    _add(est, '-fw', '--fail_on_warning', action='store_true',
         help='Exit with an error, without writing the corrected image, when the estimate has warnings (e.g. the '
              'search limit was reached).')

    out = _section(parser, 'Corrected image')
    _add(out, '-e', '--extent', choices=['union', 'same', 'intersection'], default='union',
         help='union grows Z so no channel loses data, same keeps the input size, intersection crops to the planes '
              'every channel covers.')
    _add(out, '-o', '--order', type=int, choices=[0, 1], default=1,
         help='1 interpolates linearly; 0 rounds the shifts to whole planes (voxel values untouched).')
    _add(out, '-ig', '--include_groups', type=parse_bool, default=True,
         help='Also shift image subgroups with the same channels ("true" or "false").')
    _add(out, '-il', '--include_labels', type=parse_bool, default=True,
         help='Also write labels, padded or cropped to the new Z extent ("true" or "false").')
    _performance_section(parser, num_workers_default=argparse.SUPPRESS,
                         num_workers_help='Number of threads used to write the zarr. Default: half of the available '
                                          'cores, capped at 8.')
    _run_section(parser, dry_run=False)


# ---- resample ---------------------------------------------------------------------------

RESAMPLE_HELP = """\
    Change the pixel size of an OME-Zarr image, rescaling the data accordingly, and write a copy with
    the same compression and number of levels as the input, and chunks and shards fitted to each level.
    Image groups and labels are resampled too. Run `zarrsmith convert` first for other formats.

    Examples:
      zarrsmith resample -i brain.ome.zarr -z brain_1um.ome.zarr -ps 1
      zarrsmith resample -i brain.ome.zarr -z brain_iso.ome.zarr -ps 1 0.5 0.5
      zarrsmith resample --batch images.csv

    The pixel size is in the units of the dataset, usually micrometer. Images use linear interpolation,
    with anti-aliasing on the axes that shrink, and labels use nearest neighbour.

    The --batch CSV file has the columns input | output | pixel_size, plus any of fast | include_groups |
    include_labels | overwrite | num_workers, with the same meaning as the options below, e.g.
      input                | output                  | pixel_size  | fast
      /path/to/a.ome.zarr  | /path/to/a_1um.ome.zarr | 1           |
      /path/to/b.ome.zarr  | /path/to/b_iso.ome.zarr | 1 0.5 0.5   | true
    Leave a cell empty for the default; the pixel size is space separated.
"""


def _add_resample_arguments(parser):
    _io_section(parser, input_help='Path to the input OME-Zarr image.', output_help='Path to the resampled .ome.zarr.')
    out = _section(parser, 'Resampling')
    _add(out, '-ps', '--pixel_size', nargs='+', type=float, metavar='SIZE',
         help='New pixel size: one value for every spatial axis, or three values in Z Y X order.')
    _add(out, '-f', '--fast', action='store_true',
         help='Read images from the coarsest pyramid level still fine enough instead of level 0: much less data '
              'when shrinking, but it keeps the aliasing of that level. Labels always do this.')
    _add(out, '-ig', '--include_groups', type=parse_bool, default=True,
         help='Also resample image subgroups ("true" or "false").')
    _add(out, '-il', '--include_labels', type=parse_bool, default=True, help='Also resample labels ("true" or "false").')
    _performance_section(parser, num_workers_default=argparse.SUPPRESS,
                         num_workers_help='Number of threads used to write the zarr. Default: half of the available '
                                          'cores, capped at 8, and fewer if memory requires it.')
    _run_section(parser, dry_run=False)


# ---- allocate ---------------------------------------------------------------------------

ALLOCATE_HELP = """\
    Create an empty OME-Zarr image, to be filled tile by tile (e.g. by parallel jobs) and then
    given its pyramid with `zarrsmith pyramid`. Its geometry comes from a template OME-Zarr image,
    or from --size/--axes/--scale.

    Examples:
      zarrsmith allocate -t raw.ome.zarr -z probabilities.ome.zarr --dtype float32 --num_channels 3
      zarrsmith allocate -t raw.ome.zarr -z seg.ome.zarr --data_type label --dtype uint32 \\
          --crop "t=0:10;y=512:1536" --attrs '{"t_range": [0, 10]}'
      zarrsmith allocate -z new.ome.zarr --axes tczyx --size 5 2 100 2048 2048 --scale 2 0.5 0.5

    From a template, the output keeps its axes, level-0 size, dtype, pixel size, units, origin
    (translation), channels, chunks, shards, pyramid levels and zarr format, unless an option
    below changes them. --start_level N starts from level N of the template instead of level 0
    (e.g. to segment at a coarser resolution); --crop is then in that level's pixels.
    A label output (--data_type label) drops the template's channel axis unless channels are given.
    A crop moves the origin, so the output gets a translation that keeps it where it was.
    Zarr v2 outputs (NGFF 0.4) have no shards: explicit --shards are refused, "auto" is dropped.

    Write tiles that start and end on the shard grid (the chunk grid without shards), e.g. with
    ZarrManager(..., mode="r+").write_image_region(tile, ..., aligned=True, update_pyramid=False),
    so parallel writers never share a file, then fill the other levels with `zarrsmith pyramid`.
"""


def parse_crop_spec(value):
    """Parse --crop "t=0:10;y=512:1536" (or several "axis=start:stop" values) into a dict."""
    if value is None:
        return None
    tokens = value if isinstance(value, (list, tuple)) else [value]
    crop = {}
    for token in tokens:
        for part in re.split(r'[;,\s]+', str(token).strip()):
            if not part:
                continue
            match = re.fullmatch(r'([tczyxTCZYX])=(-?\d*):(-?\d*)', part)
            if match is None:
                raise argparse.ArgumentTypeError(
                    f"Invalid crop '{part}'. Use axis=start:stop, e.g. \"t=0:10;y=512:1536\"."
                )
            axis, start, stop = match.groups()
            crop[axis.lower()] = (int(start) if start else None, int(stop) if stop else None)
    return crop or None


def parse_attrs_spec(value):
    """Parse --attrs: a JSON object, or the path of a JSON file holding one."""
    import json

    if value is None:
        return None
    text = str(value)
    if os.path.isfile(text):
        with open(text, encoding="utf-8") as f:
            text = f.read()
    try:
        attrs = json.loads(text)
    except json.JSONDecodeError as exc:
        raise argparse.ArgumentTypeError(f"--attrs is not valid JSON: {exc}") from None
    if not isinstance(attrs, dict):
        raise argparse.ArgumentTypeError("--attrs must be a JSON object, e.g. '{\"t_range\": [0, 10]}'.")
    return attrs


def _add_allocate_arguments(parser):
    src = _section(parser, 'Template (or --size/--axes)')
    _add(src, '-t', '--template', type=valid_input_path,
         help='OME-Zarr image whose root image gives the geometry and metadata.')
    _add(src, '-sl', '--start_level', default='0',
         help="Level of the template (index or path) that becomes the output's level 0; --crop is in its pixels. "
              'Default: 0 (full resolution).')
    _add(src, '-cr', '--crop', nargs='+', type=str,
         help='Part of the template to keep, as axis=start:stop, e.g. "t=0:10;y=512:1536".')
    _add(src, '-sz', '--size', nargs='+', type=int, metavar='N',
         help='Without a template: level-0 size, one value per axis of --axes.')
    _add(src, '-ax', '--axes', type=str.lower, help='Without a template: axes, e.g. tczyx or zyx.')
    _add(src, '-sc', '--scale', nargs='+', type=float, metavar='SIZE',
         help="Pixel size: one value, or one per spatial axis (e.g. Z Y X). Default: the template's, else 1.")
    _add(src, '-u', '--units', nargs='+', metavar='UNIT', help="Spatial unit(s). Default: the template's, else micrometer.")
    _add(src, '-ti', '--time_increment', type=float, help="Time step. Default: the template's, else 1.")

    out = _section(parser, 'Output')
    _add(out, '-z', '--zarr_path', dest='out', type=local_output_path, help='Path of the new .ome.zarr.')
    _deprecated(out, '-o', '--out', dest='out', new='-z/--zarr_path', type=local_output_path)
    _add(out, '-dt', '--dtype', help="Data type, e.g. uint16, uint32, float32. Default: the template's.")
    _add(out, '-dty', '--data_type', choices=['intensity', 'label'],
         help="intensity (images, probabilities) or label. Default: the template's.")
    _add(out, '-nc', '--num_channels', type=int, help='Number of channels; adds a c axis if needed.')

    _pyramid_section(parser, method=False,
                     num_levels_help="Levels to create; `zarrsmith pyramid` fills them once level 0 is written. "
                                     "Default: the template's levels from --start_level on, else 1.",
                     factor_help="Factor between levels: one value, or one per spatial axis. Default: the "
                                 "template's, else 2.")

    storage = _section(parser, 'Storage layout', advanced=True)
    _add(storage, '-zf', '--zarr_format', type=int, choices=[2, 3], advanced=False,
         help="2 (NGFF 0.4) or 3 (NGFF 0.5). Default: the template's, else 3.")
    _add(storage, '-cs', '--chunk_size', nargs='+', type=int, advanced=False,
         help="Level-0 chunks, one per output axis. Default: the template's.")
    _add(storage, '-sh', '--shards', nargs='+',
         help='"auto", a shard shape (one per output axis), or "none". Default: the template\'s (zarr v3), "auto" '
              'without a template. Not available on zarr v2.')
    _add(storage, '-stm', '--shard_target_mb', type=float, default=DEFAULT_SHARD_TARGET_MB,
         help='Target shard size in MB for --shards auto.')
    _add(storage, '-cp', '--compressor', type=str.lower, choices=['blosc', 'gzip', 'none'], default='blosc',
         help='Codec; "gzip" needs --zarr_format 2.')
    _add(storage, '-cpl', '--compressor_level', type=int, default=1, help='Compression level, 0 to 9.')

    meta = _channel_metadata_section(parser, names_help='Channel names (sets the number of channels).')
    meta.title = 'Metadata'
    _add(meta, '-tr', '--translation', nargs='*', type=float, metavar='ORIGIN',
         help='Without a value: keep the origin of the template, moved by --crop. With one value per spatial axis: '
              'the level-0 origin. An all-zero origin is not written (NGFF reads it the same way). Default: write '
              'one when the template has one, the crop moves it, or the coarser levels are averaged (intensity data '
              'with --num_levels > 1: they sit half a block further than level 0, from an origin of 0 without a '
              'template one).')
    _add(meta, '-at', '--attrs', type=parse_attrs_spec,
         help='Custom group attributes as a JSON object (or a .json file), e.g. \'{"t_range": [0, 10]}\'. Stored '
              'next to the NGFF metadata.')
    _add(meta, '-n', '--name', help="Name of the image in the metadata. Default: the template's.")
    jobs = _section(parser, 'Parallel writers')
    _add(jobs, '--track_writes', nargs='*', type=int, default=None, metavar='T',
         help='The image will be written by parallel jobs that record each region they write (ZarrSmith\'s '
              'region writers do it themselves; other writers call zarrsmith.utils.write_records.record_region). '
              'zarrsmith pyramid warns about the write blocks of level 0 not recorded yet for these timepoints, '
              'and keeps the records until they all are. Without a value: every timepoint.')
    _run_section(parser, dry_run=False)


# ---- pyramid ----------------------------------------------------------------------------

PYRAMID_HELP = """\
    Build the pyramid of an OME-Zarr image in place: the levels after --start_level (default 0)
    are created (or replaced) from it, each level from the one above it, one task per output
    shard (chunk on zarr v2). The start level and the levels above it are kept as they are.
    The format, codecs and chunks come from level 0; the multiscales metadata is updated.
    --num_levels counts every level from level 0.

    Examples:
      zarrsmith pyramid -z probabilities.ome.zarr
      zarrsmith pyramid -z seg.ome.zarr --num_levels 4 --downscale_factor 1 2 2
      zarrsmith pyramid -z image.ome.zarr --start_level 2 --num_levels 6   # keep 0-2, rebuild 3-5
      zarrsmith pyramid -z image.ome.zarr --group labels/nuclei --method mode
      zarrsmith pyramid -z image.ome.zarr --group all

    Methods: "mean" averages each block (default for intensity data), "nearest" keeps one pixel
    of it (default for labels) and "mode" keeps its most frequent value (smoother label pyramids).
"""


def _add_pyramid_arguments(parser):
    image = _section(parser, 'Image')
    _add(image, '-z', '--zarr_path', type=valid_input_path, required=True, help='OME-Zarr store to update in place.')
    _add(image, '-g', '--group', nargs='+', default=None,
         help='Image(s) to process: a group path such as labels/nuclei, or "all" for the root image, every image '
              'group and every label. Default: the root image.')
    pyramid = _section(parser, 'Pyramid')
    _add(pyramid, '-nl', '--num_levels', type=int, default=None,
         help='Total number of levels, level 0 included. Default: the number the image already has (e.g. as '
              'allocated from a template); with a single level, downscale until no spatial axis is above 2048 pixels.')
    _add(pyramid, '-df', '--downscale_factor', nargs='+', type=int, default=None,
         help='Factor between levels: one value, or one per spatial axis (e.g. 1 2 2 keeps Z). Default: the factor '
              'between the existing levels, else 2.')
    _add(pyramid, '-me', '--method', choices=['mean', 'nearest', 'mode'], default=None,
         help='Downsampling method. Default: mean for intensity data, nearest for labels.')
    _add(pyramid, '-sl', '--start_level', default='0',
         help='Level to build from: its index, or its path in the store (e.g. 1). It and the levels above it are '
              'kept; the levels after it are rebuilt. Default: 0.')
    perf = _section(parser, 'Performance')
    _add(perf, '-nw', '--num_workers', type=int, default=None,
         help='Number of threads. Default: half of the available cores, capped at 8.')
    _add(perf, '-mf', '--memory_fraction', type=parse_memory_fraction, default=None, help=MEMORY_FRACTION_HELP)


# ---- segment and measure: project, threshold, mask, measure, filter-labels ---------------

PROJECT_HELP = """\
    Project an OME-Zarr image along a spatial axis (default z): a maximum (or sum, or mean)
    intensity projection, on every pyramid level. The axis is removed from the output, which
    keeps the channels, the other axes and the pyramid of the input.

    Examples:
      zarrsmith project -i stack.ome.zarr -z mip.ome.zarr
      zarrsmith project -i stack.ome.zarr -z sum.ome.zarr -p sum
"""

THRESHOLD_HELP = """\
    Label the objects of one channel of an OME-Zarr image: a global threshold (Otsu, times
    --factor) at one pyramid level, then connected components, per timepoint. The other levels
    are that labelling resized with nearest neighbour, so an object keeps its id on every level.
    The output is a label image without a channel axis.

    The Otsu threshold is computed over the whole level, chunk by chunk (any size), or at a
    coarser --otsu_level for speed; --threshold gives the value instead. --roi labels only a
    region (with the threshold of the whole image, so as the whole image would be): the output
    is that region, placed at its position, with the pyramid of the image from --level on.
    --dry_run prints the threshold and writes nothing. The threshold used is recorded in the
    output's provenance (provenance:steps, the result of its threshold step).

    Examples:
      zarrsmith threshold -i image.ome.zarr -z nuclei.ome.zarr -c DAPI
      zarrsmith threshold -i image.ome.zarr -z nuclei.ome.zarr -c 0 -lv 2 -fa 1.2
      zarrsmith threshold -i image.ome.zarr -z test.ome.zarr -c DAPI --otsu_level 3 -roi "y=0:1024;x=0:1024"
      zarrsmith threshold -i image.ome.zarr -z x.ome.zarr -c DAPI -lv 1 -dr     (only print the threshold)
"""

OBJECT_MASK_HELP = """\
    Find where the objects of an OME-Zarr image are, on a coarse pyramid level, and write that
    mask (1 for objects) as a label image with the image's pyramid from that level on: to look at
    in napari, and for `zarrsmith plan-tiles --objects`, which then tiles only there (so Cellpose,
    for example, does not run on the empty background).

    Per timepoint: every channel (or --channels) is scaled to its background noise, the channels
    are added up and blurred (--sigma voxels), and Otsu splits the sum. The split counts only when
    the objects stand --min_contrast noise widths above the background; otherwise the objects are
    the voxels --outlier_contrast noise widths above the median (a few small objects in a large
    field), and pure noise gives no objects. The mask is then widened by --margin voxels. How each
    timepoint was found, and how much of it the objects cover, is printed and recorded in the
    output's provenance.

    Examples:
      zarrsmith object-mask -i field.ome.zarr -z field_objects.ome.zarr
      zarrsmith object-mask -i field.ome.zarr -z objects.ome.zarr -ch DAPI GFP -lv 2
      zarrsmith object-mask -i field.ome.zarr -z objects.ome.zarr -dr     (only print what it finds)
"""

MASK_HELP = """\
    Zero one channel of an OME-Zarr image outside the objects of a label image (e.g. from
    `zarrsmith threshold` or `filter-labels`), on every pyramid level, and add it to the image
    as a new channel named <channel><suffix> (default _clean), or write it alone.

    Examples:
      zarrsmith mask -i image.ome.zarr -l nuclei.ome.zarr -c DAPI -z image_clean.ome.zarr
      zarrsmith mask -i image.ome.zarr -l nuclei.ome.zarr -c 1 -z dapi_only.ome.zarr --masked_only
"""

MEASURE_HELP = """\
    Measure every object of a label image against the channels of an intensity image
    (skimage.measure.regionprops) and write one CSV row per label (and timepoint): area,
    bounding box, centroid, solidity, extent (2D also perimeter, orientation, eccentricity,
    axis lengths and form factor), plus per channel the mean, min and max intensity, as
    <property>_ch<i>_<name> columns.

    Examples:
      zarrsmith measure -i image.ome.zarr -l nuclei.ome.zarr -oc features.csv
      zarrsmith measure -i image.ome.zarr -l nuclei.ome.zarr -oc features.csv -ch DAPI GFP \\
          --properties euler_number --intensity_properties weighted_centroid
"""

FILTER_LABELS_HELP = """\
    Keep the objects of a label image whose measurements (a CSV with a label column, e.g. from
    `zarrsmith measure`) are within limits, zero every other one on every pyramid level, and
    renumber the kept objects 1..N (per timepoint). Also writes the kept rows, with the new label
    and the old one as original_label.

    Examples:
      zarrsmith filter-labels -l nuclei.ome.zarr -tb features.csv -z kept.ome.zarr -oc kept.csv --min_area 50
      zarrsmith filter-labels -l nuclei.ome.zarr -tb features.csv -z kept.ome.zarr -oc kept.csv \\
          --filters "solidity:0.8:;mean_intensity_ch1_GFP:100:"
"""

EMBED_HELP = """\
    PCA + UMAP of the objects of features tables (one row per object, e.g. from `zarrsmith
    measure`): each table on its own, or with --joint all of them in one PCA and UMAP space.
    The objects with a non-finite feature, too small, too large (merges) or too thin in z are
    left out; the skewed features (sizes, intensities) are taken as log, every feature is
    robust-scaled (median / IQR) and clipped, then PCA keeps the components explaining
    --pca_variance and UMAP embeds their scores.

    Default features: area, solidity, extent, bg_area (2D also perimeter, eccentricity, axis
    lengths, form factor) and per channel the mean, std, cv, p25, p75, sbr and snr intensity,
    plus bgsub_mean_intensity_<channel> (mean - bg_median). Positions, ids and paths are never
    features. --features, --exclude, --log and --no_log take names or patterns (e.g. "*_ch1_*").

    Every output is its table with every column unchanged, plus umap_included (the object was
    embedded), PC1..PCk and UMAP1..UMAPn (empty for the objects left out), named
    <table><suffix>.csv, with what was done in <table><suffix>.json beside it. With --joint,
    -oc writes one table of all the objects instead, with the image_path and labels_path of
    their images (found beside the tables) and source_table: the Objects Explorer loads it.
    An input table is never replaced, and an existing output only with --overwrite.

    Examples:
      zarrsmith embed -i B3_F1_features.csv
      zarrsmith embed -i "results/*_features.csv"                     (one UMAP per table)
      zarrsmith embed -i "results/*_features.csv" --joint             (one UMAP space for all)
      zarrsmith embed -i "results/**/*_features.csv" --joint -oc all_umap.csv \\
          --exclude "*_ch2_*" --n_neighbors 50 --min_dist 0.05 --random_state 0
"""


def _derived_io(parser, *, input_help, labels=False, labels_help='Label OME-Zarr image.', output=True,
                output_help='Path to the output .ome.zarr.'):
    io = _section(parser, 'Input and output')
    _add(io, '-i', '--input_path', required=True, type=valid_input_path, help=input_help)
    if labels:
        _add(io, '-l', '--labels', required=True, type=valid_input_path, help=labels_help)
    if output:
        _add(io, '-z', '--zarr_path', required=True, type=local_output_path, help=output_help)
    return io


def _derived_storage(parser):
    storage = _section(parser, 'Storage layout')
    _add(storage, '-zf', '--zarr_format', choices=[2, 3], type=int,
         help='2 (NGFF 0.4) or 3 (NGFF 0.5). Default: as the input.')


def _add_project_arguments(parser):
    _derived_io(parser, input_help='OME-Zarr image to project.')
    proj = _section(parser, 'Projection')
    _add(proj, '-p', '--projection', choices=['max', 'sum', 'mean'], default='max', help='Projection.')
    _add(proj, '--axis', choices=['z', 'y', 'x'], default='z', help='Spatial axis to project along.')
    _derived_storage(parser)
    _run_section(parser, dry_run=False)


def _add_threshold_arguments(parser):
    _derived_io(parser, input_help='OME-Zarr intensity image.')
    read = _section(parser, 'What to read')
    _add(read, '-c', '--channel',
         help='Channel to threshold, by index or name. Needed when the image has more than one channel.')
    _add(read, '-lv', '--level', type=int, default=0,
         help='Pyramid level the threshold and the labelling are made at; the other levels are derived from it.')
    _add(read, '-roi', '--roi', type=parse_roi_spec,
         help='Label only this region of --level, e.g. "z=0:40;y=100:900" (a side may be empty). Default: all.')
    _add(read, '-pu', '--physical', action='store_true', help='--roi is in physical units (default: voxels).')
    th = _section(parser, 'Threshold')
    _add(th, '--threshold_method', choices=['otsu'], default='otsu', help='Global threshold.')
    _add(th, '-fa', '--factor', type=float, default=1.0, help='Multiplier applied to the threshold.')
    _add(th, '--otsu_level', type=int,
         help='Pyramid level the Otsu threshold is computed at (a coarser one is faster, nearly the same value). '
              'Default: --level.')
    _add(th, '--threshold', type=float, nargs='+', metavar='VALUE',
         help='The threshold itself (one value, or one per timepoint), instead of Otsu x --factor.')
    _add(th, '-dt', '--dtype', default='uint32', help='Label dtype (an integer type).')
    pyr = _section(parser, 'Pyramid')
    _add(pyr, '--levels', choices=['all', 'from_level'], default='all',
         help='all: every level of the image (the finer ones upsampled), so the labels line up level for level '
              'with it; from_level: --level and the coarser levels only. With --roi: always from_level.')
    _derived_storage(parser)
    _run_section(parser, dry_run_help='Print the threshold (and the region) and stop, writing nothing.')


def _add_object_mask_arguments(parser):
    from zarrsmith.utils.masks import MARGIN, MIN_CONTRAST, MIN_MASK_SIZE, OUTLIER_CONTRAST, SIGMA

    _derived_io(parser, input_help='OME-Zarr intensity image.', output_help='Path to the mask .ome.zarr.')
    read = _section(parser, 'What to read')
    _add(read, '-lv', '--level', type=int,
         help=f'Pyramid level the mask is made at. Default: the coarsest with at least {MIN_MASK_SIZE} voxels '
              'along y and x.')
    _add(read, '-ch', '--channels', nargs='+',
         help='Channels to add up, by index or name. Default: every channel.')
    find = _section(parser, 'Finding the objects')
    _add(find, '--sigma', type=float, default=SIGMA,
         help='Gaussian blur of the sum, in voxels of the level along y and x (the same length along z).')
    _add(find, '--min_contrast', type=float, default=MIN_CONTRAST,
         help='Noise widths the objects must stand above the background for the Otsu split to count.')
    _add(find, '--outlier_contrast', type=float, default=OUTLIER_CONTRAST,
         help='Without a clear Otsu split: noise widths above the median that make a voxel an object.')
    _add(find, '--margin', type=int, default=MARGIN, help='Voxels of the level the mask is widened by.')
    _derived_storage(parser)
    _run_section(parser, dry_run_help='Print what is found per timepoint and write nothing.')


def _add_mask_arguments(parser):
    _derived_io(parser, input_help='OME-Zarr intensity image.', labels=True,
                labels_help='Label OME-Zarr image with the same pyramid as the image (no channel axis).')
    read = _section(parser, 'What to read')
    _add(read, '-c', '--channel',
         help='Channel to mask, by index or name. Needed when the image has more than one channel.')
    mask = _section(parser, 'Mask')
    _add(mask, '--suffix', default='_clean', help='Appended to the channel name to name the masked channel.')
    _add(mask, '--masked_only', action='store_true',
         help='Write only the masked channel, instead of every channel plus the masked one.')
    _derived_storage(parser)
    _run_section(parser, dry_run=False)


def _add_measure_arguments(parser):
    io = _derived_io(parser, input_help='OME-Zarr intensity image.', labels=True, output=False)
    _add(io, '-oc', '--output_csv', required=True, type=local_output_path, help='Path of the features CSV.')
    read = _section(parser, 'What to read')
    _add(read, '-ch', '--channels', nargs='+', help='Channels to measure, by index or name. Default: all.')
    _add(read, '-lv', '--level', type=int, default=0, help='Pyramid level of the intensity image.')
    _add(read, '-llv', '--labels_level', type=int, default=0, help='Pyramid level of the labels.')
    props = _section(parser, 'Measurements')
    _add(props, '--properties', nargs='+', default=[], metavar='PROPERTY',
         help='Extra regionprops shape properties, measured once per label (e.g. euler_number).')
    _add(props, '--intensity_properties', nargs='+', default=[], metavar='PROPERTY',
         help='Extra regionprops intensity properties, measured per channel (e.g. weighted_centroid).')
    _add(props, '--dataset_id', help='Value of a first dataset_id column. Default: no such column.')
    _run_section(parser, dry_run=False, overwrite=False)


def _add_filter_labels_arguments(parser):
    io = _section(parser, 'Input and output')
    _add(io, '-l', '--labels', required=True, type=valid_input_path, help='Label OME-Zarr image to filter.')
    _add(io, '-tb', '--table', required=True, type=valid_input_path,
         help='CSV of measurements with a label column (and timepoint for labels with a t axis).')
    _add(io, '-z', '--zarr_path', required=True, type=local_output_path, help='Path of the filtered label .ome.zarr.')
    _add(io, '-oc', '--output_csv', required=True, type=local_output_path, help='Path of the CSV of the kept rows.')
    lim = _section(parser, 'Limits')
    _add(lim, '--min_area', type=float, help='Smallest area kept (the area column, in voxels).')
    _add(lim, '--max_area', type=float, help='Largest area kept.')
    _add(lim, '--filters',
         help='Limits on any column: "property:min:max" separated by semicolons, either bound may be empty, '
              'e.g. "solidity:0.8:;mean_intensity_ch1:100:".')
    _add(lim, '--keep_ids', action='store_true', help='Keep the original ids instead of renumbering 1..N.')
    _derived_storage(parser)
    _run_section(parser, dry_run=False)


def _add_embed_arguments(parser):
    from zarrsmith.utils.embed import EmbedSettings

    default = EmbedSettings()
    io = _section(parser, 'Input and output')
    _add(io, '-i', '--input_path', nargs='+', required=True, metavar='TABLE',
         help='Features tables (CSV), or glob patterns (quoted; ** is any depth). Tables named <...><suffix>.csv '
              '(outputs) are skipped.')
    _add(io, '--joint', action='store_true',
         help='One PCA and UMAP of the objects of all the tables, in one space; without it, one per table.')
    _add(io, '-oc', '--output_csv', type=local_output_path,
         help='Output CSV: for one table, or with --joint one table of all the objects (with their image_path, '
              'labels_path and source_table). Default: <table><suffix>.csv per table.')
    _add(io, '--output_dir', type=local_output_path,
         help='Folder of the outputs. Default: beside each table.')
    _add(io, '--suffix', default='_umap', help='Added to the name of a table to name its output.')
    feats = _section(parser, 'Features')
    _add(feats, '--features', nargs='+', metavar='NAME',
         help='Features to embed (names or patterns). Default: shape and per channel intensity statistics '
              '(see above).')
    _add(feats, '--exclude', nargs='+', metavar='NAME', help='Features not to embed (names or patterns).')
    _add(feats, '--log', nargs='+', metavar='NAME', dest='log_features',
         help='More features taken as log (signed log1p). Default: sizes, intensities, bgsub.')
    _add(feats, '--no_log', nargs='+', metavar='NAME', dest='no_log_features',
         help='Features not taken as log.')
    objects = _section(parser, 'Objects left out')
    _add(objects, '--min_area', type=float, default=default.min_area, help='Objects with a smaller area (voxels).')
    _add(objects, '--max_area_quantile', type=float, default=default.max_area_quantile,
         help='Objects with an area above this quantile (likely merges). 1: none.')
    _add(objects, '--min_z_slices', type=int, default=default.min_z_slices,
         help='3D objects spanning fewer z-slices (from the bbox columns). 0: none.')
    pca = _section(parser, 'Scaling and PCA')
    _add(pca, '--clip', type=float, default=default.clip,
         help='Robust-scaled features are clipped to +/- this value. 0: not clipped.')
    _add(pca, '--pca_variance', type=float, default=default.pca_variance,
         help='PCA keeps the components explaining this fraction of the variance.')
    _add(pca, '--pca_components', type=int, help='PCA keeps this many components (instead of --pca_variance).')
    _add(pca, '--no_pca', dest='pca', action='store_false', help='UMAP of the scaled features, without PCA.')
    umap = _section(parser, 'UMAP')
    _add(umap, '--n_neighbors', type=int, default=default.n_neighbors,
         help='Neighbourhood size: larger keeps more of the global structure.')
    _add(umap, '--min_dist', type=float, default=default.min_dist,
         help='Smallest distance between embedded points: smaller makes tighter clusters.')
    _add(umap, '--n_components', type=int, default=default.n_components, help='Dimensions of the embedding.')
    _add(umap, '--metric', default=default.metric, help='Distance (euclidean, manhattan, cosine, correlation, ...).')
    _add(umap, '--random_state', type=int,
         help='Seed for reproducible results (UMAP then runs on one thread: slower).')
    _add(umap, '--spread', type=float, default=default.spread, advanced=True,
         help='Scale of the embedded points (with --min_dist, how clumped they are).')
    _add(umap, '--n_epochs', type=int, advanced=True, help='Optimisation epochs. Default: chosen by UMAP.')
    _add(umap, '--learning_rate', type=float, default=default.learning_rate, advanced=True,
         help='Initial learning rate of the optimisation.')
    _add(umap, '--init', default=default.init, choices=['spectral', 'random', 'pca'], advanced=True,
         help='Initialisation of the embedding.')
    _add(umap, '--densmap', action='store_true', advanced=True, help='densMAP: keeps the local density (slower).')
    _add(umap, '--n_jobs', type=int, default=default.n_jobs, advanced=True,
         help='Threads of UMAP (-1: all). Not used with --random_state.')
    _add(umap, '--no_low_memory', dest='low_memory', action='store_false', advanced=True,
         help='Faster neighbour search, using more memory.')
    run = _run_section(parser, dry_run=False, overwrite=False)
    _add(run, '-ow', '--overwrite', action='store_true',
         help='Replace existing outputs (without it, a table whose output exists is skipped; with --joint, '
              'nothing is written). An input table is never replaced.')


# ---- command line -----------------------------------------------------------------------

#: Old command names, kept working: old name -> (mode, new spelling)
RENAMED = {
    '2zarr': ('convert', 'zarrsmith convert'),
    'batch2zarr': ('convert_batch', 'zarrsmith convert --batch'),
    'mosaic2zarr': ('fuse', 'zarrsmith fuse'),
    'batch-mosaic2zarr': ('fuse_batch', 'zarrsmith fuse --batch'),
    'batchmosaic2zarr': ('fuse_batch', 'zarrsmith fuse --batch'),
}

ZIP_HELP = """\
    Pack an OME-Zarr (Zarr v3, NGFF 0.5 or later) into one zipped OME-Zarr file (.ozx), following
    RFC-9 of OME-NGFF ("Zipped OME-Zarr", a proposal under review): one file to share, upload or
    attach, that readers supporting RFC-9 open in place.

    Examples:
      zarrsmith zip -i image.ome.zarr -z image.ozx
      zarrsmith zip -i image.ome.zarr -z image.ozx --overwrite

    The zip's root is the image's root; entries are stored without zip compression (the chunks
    are already compressed) and with ZIP64; every zarr.json comes first, the root one first, then
    the chunks and shards; the archive comment records the OME-Zarr version. The input is left as
    it is, so the disk needs room for both. Sharded arrays are recommended (one zip entry per
    shard instead of per chunk): an input without shards is packed with a warning. Zarr v2 inputs
    (NGFF 0.4) are refused: convert them first with zarrsmith convert -zf 3. The output is always
    local: copy it to remote storage afterwards.
"""


def _add_zip_arguments(parser, *, versions='Zarr v3, NGFF 0.5 or later', output_help='Path of the .ozx file.',
                        output_required=True):
    """The options of ``zip`` (and, with other texts, ``bioimage-archive-zip``)."""
    io = _section(parser, 'Input and output')
    _add(io, '-i', '--input_path', required=True, type=local_input_path,
         help=f'Local OME-Zarr store to pack ({versions}).')
    _add(io, '-z', '--zarr_path', required=output_required, type=local_output_path, help=output_help)
    run = _run_section(parser, dry_run=False)
    _add(run, '--verify', action='store_true',
         help='After writing, read every byte of the zip back against its CRC (reads the whole zip); the '
              'entries are always read back.')


BIA_ZIP_HELP = """\
    Pack an OME-Zarr into the .ome.zarr.zip the BioImage Archive (EMBL-EBI) asks submitters for:
    one zip per image, holding the image folder, so that unzipping image.ome.zarr.zip gives
    image.ome.zarr/ back. Zarr v2 (NGFF 0.4) and v3 (NGFF 0.5) images are both packed.

    Examples:
      zarrsmith bioimage-archive-zip -i image.ome.zarr                  (writes image.ome.zarr.zip next to it)
      zarrsmith bioimage-archive-zip -i image.ome.zarr -z /upload/image.ome.zarr.zip --verify

    The Archive accepts no file larger than 2 TB: a larger image is refused before anything is
    written (split it, e.g. one image per position or batch of timepoints). It recommends zips
    below 100 GB, for reliable uploads: a larger one is packed with a warning. Entries are stored
    without zip compression (the chunks are already compressed), with ZIP64, metadata first. The
    archive's entries are read back once written; --verify also reads every byte against its CRC,
    as the Archive advises checking a zip before uploading it. The input is left as it is, so the
    disk needs room for both. OME-Zarr support at the Archive is in alpha, and its guidance may
    change: see https://www.ebi.ac.uk/bioimage-archive/help-zarr/
"""


def _add_bia_zip_arguments(parser):
    _add_zip_arguments(parser, versions='Zarr v2 or v3', output_required=False,
                       output_help='Path of the zip, ending with .ome.zarr.zip. Default: next to the input, '
                                   'image.ome.zarr -> image.ome.zarr.zip.')


PLATE_HELP = """\
    Arrange the fields ZarrSmith fused from a plate (e.g. Opera: expt_A1_field0.ome.zarr, ...)
    into the layouts other tools read as a screen: one OME-Zarr plate, or one OME-Zarr well per
    store. The fused fields are the default output and stay as they are unless --move is given.

    Examples:
      zarrsmith plate -i results/ -z expt.ome.zarr                      (plate: expt.ome.zarr/A/01/0, ...)
      zarrsmith plate -i results/ -z wells/ --layout well               (wells: wells/expt_A01.ome.zarr/0, ...)
      zarrsmith plate -i results/expt_A1_field0.ome.zarr results/expt_A1_field1.ome.zarr -z a1.ome.zarr

    Each field image is copied unchanged (pyramid, labels, translation) to <row>/<column>/<k> of
    the plate, or <k> of its well store; k is the field's number within its well. Rows are named
    A, B, ...; columns 01, 02, ... (zero-padded, so wells sort in order). The plate lists every
    row and column of its format (e.g. 8 x 12), and the wells that have fields.

    Fused fields record their plate, well and field (root attribute zarrsmith_hcs); fields fused
    by older versions are placed from their names (..._A1_field0.ome.zarr). The fields must come
    from one plate and share one OME-Zarr version.

    Labels: those inside a field (<field>/labels/) are copied with it. Label stores named after a
    field (expt_A1_field0_labels.ome.zarr, expt_A1_field0_mask.ome.zarr, ...) go with it: by
    default into parallel stores of the same layout, one per suffix (expt_labels.ome.zarr/A/01/0,
    or wells/expt_A01_labels.ome.zarr/0); with --labels nested, inside the field
    (expt.ome.zarr/A/01/0/labels/labels), where other tools look for them.

    Viewers: napari-ome-zarr shows a plate (the first field of each well) but not a well store;
    vizarr shows both; Fiji opens each field image (well.ome.zarr/0), not plates or wells.
"""


def _add_plate_arguments(parser):
    io = _section(parser, 'Input and output')
    _add(io, '-i', '--input_path', required=True, nargs='+', type=local_input_path,
         help='Fused field images, or folders of them (their *.zarr entries).')
    _add(io, '-z', '--zarr_path', required=True, type=local_output_path,
         help='--layout plate: the plate store (expt.ome.zarr). --layout well: the folder the well stores '
              '(expt_A01.ome.zarr, ...; see --name) are written to.')
    layout = _section(parser, 'Layout')
    _add(layout, '--layout', choices=['plate', 'well'], default='plate',
         help='plate: one OME-Zarr plate; well: one OME-Zarr well per store.')
    _add(layout, '--name', default=None,
         help='Plate name, in the metadata and the well store names. Default: in the metadata, the plate the '
              'fields record (Opera: the Harmony export folder); for well stores, the name the fields were '
              'fused under (expt_A1_field0.ome.zarr -> expt_A01.ome.zarr).')
    _add(layout, '--labels', choices=['separate', 'nested'], default='separate',
         help='Where label stores named after a field (<field>_<suffix>.ome.zarr) go: separate: parallel stores '
              'of the same layout, one per suffix (expt_labels.ome.zarr); nested: inside the field '
              '(<field>/labels/<suffix>). Labels already inside a field are copied with it either way.')
    _add(layout, '--move', action='store_true',
         help='Move the field images instead of copying them: instant on one filesystem, no extra disk space, '
              'but the fields are no longer where they were.')
    _run_section(parser, dry_run=False)


#: Commands that read local stores only (no --storage_options).
_LOCAL_ONLY_COMMANDS = {'zip', 'bioimage-archive-zip', 'allocate', 'plate', 'embed'}


def _remote_section(parser):
    group = _section(parser, 'Remote inputs', advanced=True)
    _add(group, '--storage_options', type=parse_storage_options, metavar='JSON',
         help='Options for reading inputs at remote addresses (s3://, gs://, https://), as JSON, e.g. '
              '\'{"endpoint_url": "https://s3.example.org"}\', \'{"profile": "lab"}\' or \'{"requester_pays": true}\'. '
              'Credentials are refused here: set them in the environment or a profile. Default: anonymous for '
              'public S3 when no AWS credentials are configured.')


#: The commands, by stage: (stage title, [(command, mode, one-line help, help text, builder)])
STAGES = [
    ('Check an OME-Zarr', [
        ('check', 'check', 'can an OME-Zarr image be read as it is? Its layout, from the metadata only',
         CHECK_HELP, _add_check_arguments),
    ]),
    ('Make an OME-Zarr', [
        ('convert', 'convert', 'one dataset or microscope file -> OME-Zarr (or a CSV batch with --batch)',
         CONVERT_HELP, _add_convert_arguments),
        ('fuse', 'fuse', 'the raw tiles of a microscope mosaic -> one OME-Zarr (or a CSV batch)',
         FUSE_HELP, _add_fuse_arguments),
    ]),
    ('Correct an OME-Zarr', [
        ('resample', 'resample', 'change the pixel size (or a CSV batch)', RESAMPLE_HELP, _add_resample_arguments),
        ('chromatic-shift', 'chromatic_shift', 'measure and correct the z shift between channels (or a CSV batch)',
         CHROMATIC_SHIFT_HELP, _add_chromatic_shift_arguments),
    ]),
    ('Process an OME-Zarr in tiles', [
        ('plan-tiles', 'plan_tiles', 'cut an image into tiles: a CSV of tile bounds and neighbours',
         PLAN_TILES_HELP, _add_plan_tiles_arguments),
        ('allocate', 'allocate', 'create an empty OME-Zarr (e.g. the output of tiled jobs)',
         ALLOCATE_HELP, _add_allocate_arguments),
        ('fuse-labels', 'fuse_labels', 'stitch per-tile label stores into one label image',
         FUSE_LABELS_HELP, _add_fuse_labels_arguments),
        ('pyramid', 'pyramid', '(re)build the pyramid levels of an OME-Zarr in place',
         PYRAMID_HELP, _add_pyramid_arguments),
    ]),
    ('Segment and measure', [
        ('project', 'project', 'max (or sum, mean) projection along an axis, on every level',
         PROJECT_HELP, _add_project_arguments),
        ('object-mask', 'object_mask', 'where the objects are (all channels, coarse level): a mask to tile on',
         OBJECT_MASK_HELP, _add_object_mask_arguments),
        ('threshold', 'threshold', 'label the objects of one channel (Otsu threshold, connected components)',
         THRESHOLD_HELP, _add_threshold_arguments),
        ('mask', 'mask', 'zero one channel outside the objects of a label image, as a new channel',
         MASK_HELP, _add_mask_arguments),
        ('measure', 'measure', 'regionprops of every label against the channels of an image -> CSV',
         MEASURE_HELP, _add_measure_arguments),
        ('filter-labels', 'filter_labels', 'keep the labels whose measurements are within limits, renumbered',
         FILTER_LABELS_HELP, _add_filter_labels_arguments),
        ('embed', 'embed', 'PCA + UMAP of features tables, each on its own or all in one space',
         EMBED_HELP, _add_embed_arguments),
    ]),
    ('Share an OME-Zarr', [
        ('plate', 'plate', 'arrange fused fields into an OME-Zarr plate, or one OME-Zarr well per store',
         PLATE_HELP, _add_plate_arguments),
        ('zip', 'zip', 'pack an OME-Zarr into one zipped .ozx file (RFC-9)', ZIP_HELP, _add_zip_arguments),
        ('bioimage-archive-zip', 'bioimage_archive_zip', 'pack an OME-Zarr into the .ome.zarr.zip the BioImage '
         'Archive asks for', BIA_ZIP_HELP, _add_bia_zip_arguments),
    ]),
]


def _overview() -> str:
    width = max(len(name) for _, commands in STAGES for name, *_ in commands)
    lines = ["Welcome fellow MIF users!", ""]
    for title, commands in STAGES:
        lines.append(f"{title}:")
        lines += [f"  {name:<{width}}  {short}" for name, _, short, *_ in commands]
        lines.append("")
    lines.append("Run `zarrsmith <command> -h` for the options of a command, `--help-all` for every option.")
    return "\n".join(lines)


def _build_parser(show_all: bool = False):
    """The ``zarrsmith`` parser and its subcommand parsers (``--help-all``: every option shown)."""
    parser = argparse.ArgumentParser(prog='zarrsmith', description=_overview(),
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    # No `help` for the commands: the overview above lists them, grouped by stage.
    subparsers = parser.add_subparsers(dest='command', metavar='<command>', required=True)

    for _, commands in STAGES:
        for name, mode, short, text, builder in commands:
            sub = subparsers.add_parser(name, description=textwrap.dedent(text),
                                        formatter_class=MultilineDefaultsHelpFormatter)
            sub.set_defaults(mode=mode, renamed_to=None)
            builder(sub)
            if name not in _LOCAL_ONLY_COMMANDS:
                _remote_section(sub)
            _finish_help(sub, name, show_all)

    # Old names (not listed in the help), with their original arguments
    for old, (mode, new) in RENAMED.items():
        if old == 'batchmosaic2zarr':
            continue  # alias of batch-mosaic2zarr
        aliases = ['batchmosaic2zarr'] if old == 'batch-mosaic2zarr' else []
        p = subparsers.add_parser(old, aliases=aliases, description=f'Old name of `{new}`.',
                                  formatter_class=MultilineDefaultsHelpFormatter)
        p.set_defaults(mode=mode, renamed_to=new)
        if mode == 'convert':
            _add_convert_arguments(p, legacy=True)
        elif mode == 'fuse':
            _add_fuse_arguments(p, legacy=True)
        else:
            group = p.add_argument_group('Required Named arguments.')
            group.add_argument('-i', '--input_file', required=True, type=valid_input_path,
                               help='Path to the batch .csv file.')
    return parser, subparsers


def _parse_arguments(argv=None):
    """Build and parse the ZarrSmith command line interface arguments."""
    argv = list(sys.argv[1:] if argv is None else argv)
    show_all = '--help-all' in argv
    if show_all:
        argv = ['-h' if a == '--help-all' else a for a in argv]
    parser, subparsers = _build_parser(show_all)
    args = parser.parse_args(argv)
    if hasattr(args, 'help_all'):
        del args.help_all

    # convert / fuse: either -i and -z, or --batch
    if args.mode in ('convert', 'fuse') and args.renamed_to is None:
        command = subparsers.choices[args.mode]
        if args.batch is not None:
            if args.input_path is not None or args.zarr_path is not None:
                command.error('--batch cannot be combined with -i/-z: the CSV file lists inputs and outputs.')
            if args.overwrite:
                command.error('--batch cannot be combined with --overwrite: use the overwrite column of the CSV file.')
            args.mode += '_batch'
            args.input_file = args.batch
        elif args.input_path is None or args.zarr_path is None:
            command.error('the following arguments are required: -i/--input_path and -z/--zarr_path (or --batch CSV)')

    # chromatic-shift: -i (with an optional -z), or --batch
    if args.mode == 'chromatic_shift':
        command = subparsers.choices['chromatic-shift']
        if args.batch is not None:
            if args.input_path is not None or args.zarr_path is not None or args.report is not None:
                command.error('--batch cannot be combined with -i/-z/-r: the CSV file lists them.')
            if args.overwrite:
                command.error('--batch cannot be combined with --overwrite: use the overwrite column of the CSV file.')
            args.mode = 'chromatic_shift_batch'
            args.input_file = args.batch
        elif args.input_path is None:
            command.error('the following arguments are required: -i/--input_path (or --batch CSV)')

    # resample: -i, -z and -ps, or --batch
    if args.mode == 'resample':
        command = subparsers.choices['resample']
        if args.batch is not None:
            if args.input_path is not None or args.zarr_path is not None or args.pixel_size is not None:
                command.error('--batch cannot be combined with -i/-z/-ps: the CSV file lists them.')
            if args.overwrite or args.fast:
                command.error('--batch cannot be combined with --overwrite or --fast: use the columns of the CSV file.')
            args.mode = 'resample_batch'
            args.input_file = args.batch
        elif args.input_path is None or args.zarr_path is None or args.pixel_size is None:
            command.error('the following arguments are required: -i/--input_path, -z/--zarr_path and '
                          '-ps/--pixel_size (or --batch CSV)')
        elif len(args.pixel_size) not in (1, 3):
            command.error('-ps/--pixel_size takes one value, or three values in Z Y X order.')

    # allocate: an output, and a template or --size and --axes
    if args.mode == 'allocate':
        command = subparsers.choices['allocate']
        if getattr(args, 'out', None) is None:
            command.error('the following arguments are required: -z/--zarr_path')
        if args.template is not None and (args.size is not None or args.axes is not None):
            command.error('give either -t/--template or --size/--axes, not both.')
        if args.template is None and (args.size is None or args.axes is None):
            command.error('the following arguments are required: -t/--template, or --size and --axes')
        if args.template is None and len(args.size) != len(args.axes):
            command.error(f'--size has {len(args.size)} values for the {len(args.axes)} axes {args.axes!r}.')
        try:
            args.crop = parse_crop_spec(args.crop)
        except argparse.ArgumentTypeError as error:
            command.error(str(error))

    # threshold: Otsu x factor, or a given threshold
    if args.mode == 'threshold':
        command = subparsers.choices['threshold']
        if args.threshold is not None and (args.otsu_level is not None or args.factor != 1.0):
            command.error('--threshold is the threshold itself: it cannot be combined with --otsu_level or --factor.')
        if args.physical and args.roi is None:
            command.error('-pu/--physical applies to -roi/--roi: give a region.')

    # fuse-labels: offsets from a CSV or from the tiles CSV, and an integer dtype
    if args.mode == 'fuse_labels':
        import numpy as np

        command = subparsers.choices['fuse-labels']
        if args.tiles_csv is not None and args.label_offsets is not None:
            command.error('give either --label_offsets or --tiles_csv, not both.')
        if (args.tiles_csv is None) != (args.label_offset_step is None):
            command.error('--tiles_csv and --label_offset_step go together.')
        try:
            if np.dtype(args.out_dtype).kind not in 'iu':
                command.error(f'--dtype must be an integer type for labels, got {args.out_dtype}.')
        except TypeError:
            command.error(f'--dtype {args.out_dtype!r} is not a data type.')
    return args
