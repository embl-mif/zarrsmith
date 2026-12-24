# Contributing and extending ZarrSmith

## Package layout

| Package | What it contains |
|---|---|
| `zarrsmith.microscope_manager` | **microscope managers**: one reader class per acquisition system, each exposing *one image* (`MicroscopeManager` subclasses), plus `ZarrManager` for reading, editing and correcting OME-Zarr stores |
| `zarrsmith.mosaic_manager` | **mosaic managers**: readers for acquisitions saved as separate positioned *tiles* (`MosaicManager` subclasses), the `Tile` model and the fusion engine (`fuse_tiles`, `plan_fusion`) |
| `zarrsmith.utils` | helpers shared by both: metadata, axes, units, colours, pyramids, OME-Zarr writing, chromatic shift correction (see [Layout of `zarrsmith.utils`](#layout-of-zarrsmithutils)) |
| `zarrsmith.cli` | the `zarrsmith convert`, `zarrsmith fuse` and `zarrsmith chromatic-shift` commands |
| `zarrsmith.napari` | the Converter and Mosaic Fusion widgets |

## Two kinds of readers

ZarrSmith has two extension points, and a new acquisition system needs one or both:

- A **microscope manager** reads a dataset that already is **one image** (one array per pyramid level, possibly with several timepoints and channels). It is what `zarrsmith convert` and the Converter widget use.
- A **mosaic manager** reads an acquisition saved as **many tiles** at different stage positions. It only becomes an image once the tiles are fused, which `zarrsmith fuse` and the Mosaic Fusion widget do. The fused result is an ordinary OME-Zarr image, read back with `ZarrManager`.

Some systems need both: Harmony images stitched by the vendor software and the raw Harmony tiles. For a format [micro-reader](https://github.com/bugraoezdemir/micro-reader) reads, which is every microscope zarrsmith reads, both sides are micro-reader's: the image side is `MicroReaderManager` with the details of the format (a `FormatDetails` in `zarrsmith/microscope_manager/micro_reader_manager.py`, which `details_for()` picks from the name `detect_format()` gives the path: `CziDetails`, `VsiDetails`, `HarmonyStitchedDetails`, `ViventisDetails`, `ScapeDetails`), and the tile side `MicroReaderMosaicManager` with the layout of the microscope (see below). What zarrsmith adds is only what micro-reader does not give, or gives differently. A format micro-reader does not read is best added to micro-reader; add a manager of its own only when that is not possible. The command line and the napari widgets offer two readers: `micro-reader` and `zarr`.

## Adding a microscope manager

### Implement the reader

Subclass `MicroscopeManager` (exported from `zarrsmith.microscope_manager`) and implement two hooks. The base class provides `read()`, which calls them and stores the results in `self.metadata` and `self.data`:

```python
from zarrsmith.microscope_manager import MicroscopeManager
from zarrsmith.utils.metadata import ChannelInfo, build_metadata

class MyManager(MicroscopeManager):
    DEFAULT_CHUNKS = (1, 1, 8, 2048, 2048)  # used when chunks=None

    def __init__(self, path, chunks=None):
        super().__init__(path, chunks)  # sets self.path (Path) and self.chunks
        self.read()

    def _parse_metadata(self) -> dict:
        # Parse the vendor metadata and return the normalized schema.
        return build_metadata(
            size=[(t, c, z, y, x)],           # one shape per pyramid level
            scales=[(sz, sy, sx)],            # one voxel size per pyramid level (z, y, x)
            units=("micrometer",) * 3,
            channels=[ChannelInfo("DAPI", "0000FF"), ChannelInfo("GFP", "#00ff00")],
            dtype="uint16",
            time_increment=60.0,
            time_increment_unit="s",
            translations={"z": z0, "y": y0, "x": x0},  # stage position of voxel 0, or None if unknown
        )

    def _build_dask_array(self) -> list:
        # Return one lazy dask array per pyramid level, in TCZYX order.
        ...
```

`build_metadata()` normalizes the units and colours for you, and `zarrsmith.utils` has helpers that the built-in readers share: `parse_channel_color` (vendor colour formats to `RRGGBB`), `normalize_unit` / `to_micrometers`, `to_tczyx` (reorder or add axes), `parse_ome_xml` (OME-XML `<Pixels>` and channels) and `scale_for_level`.

The metadata must follow the ZarrSmith schema used across the repository:

```python
{
  "size": [... per pyramid level ...],
  "chunksize": [... per pyramid level ...],
  "scales": [... per pyramid level ...],
  "translations": [... per pyramid level, e.g. {"z": 0.0, "y": 1200.5, "x": -340.0} ...] or None,
  "units": (...),
  "axes": "tczyx",
  "channel_names": [...],
  "channel_colors": [...],
  "time_increment": ...,
  "time_increment_unit": ...,
  "dtype": ...,
}
```

If a manager needs the data before it can describe it (like `ArrayManager`) or reads several datasets at once (like `ZarrManager`), it can override `read()` instead; it should still return `None` and fill `self.data` and `self.metadata`. File handles appended to `self._open_files` are closed by `close()` and when the manager is used as a context manager.

Once that contract is respected, the new manager gets the common ZarrSmith tooling: `build_pyramid()`, `to_zarr()`, `visualize()`, `reorder_channels()`, `update_metadata()` and `subset_dataset()`.

### Register it

For details of a format micro-reader reads, add the `FormatDetails` subclass to `details_for()` and, if the format is recognised from the path, a rule to `detect_format()` (`zarrsmith/microscope_manager/readers.py`); nothing else changes. For a manager of its own:

1. Export the class from `zarrsmith/microscope_manager/__init__.py`.
2. Add it to `READERS` in `zarrsmith/microscope_manager/readers.py`, which the napari Converter takes its *Reader* choices from, and its key to `CONVERT_MICROSCOPES` (the `--microscope` choices, `zarrsmith/cli/__arguments.py`). If the format can be recognised from the path, add a rule to `detect_format()` and `detect_reader()` so `-m` can be left out.
3. Documentation: list it in [Readers and conventions](readers.md).

### Test it

A reader can be tested without real data by writing a small synthetic dataset in the vendor format to `tmp_path`, or by subclassing with hooks that return in-memory arrays (see `tests/test_manager_refactor.py`). Check at least the shape, axes, scales, channel names and a round trip through `to_zarr()` and `ZarrManager`.

## Adding a mosaic manager

### Implement the reader

Subclass `MosaicManager` (exported from `zarrsmith.mosaic_manager`) and implement a single hook, `_scan()`, which returns one `Tile` per acquired tile. The base constructor calls it and stops with an error when it returns no tile. A mosaic with several timepoints returns the tiles of all of them.

```python
from zarrsmith.mosaic_manager import MosaicManager, TiffStackArray, Tile


class MyMosaicManager(MosaicManager):
    def _scan(self):
        return [
            Tile(
                data=TiffStackArray(planes, shape, dtype),  # any lazy array with shape/dtype/slicing
                origin=(z0, y0, x0),               # position of voxel [0, 0, 0]
                voxel_size=(dz, dy, dx),
                channel="GFP",
                group=None,                        # e.g. illumination side, for blend="sigmoid"/"midline"
            )
            for planes, (z0, y0, x0) in ...
        ]
```

A `Tile` describes one stack and where it sits in the sample:

| Field | Meaning |
|---|---|
| `data` | lazy `(z, y, x)` array: anything with `shape`, `dtype` and numpy-style slicing (`MicroReaderTileArray`, `TiffStackArray`, dask, numpy). Only read when a fusion needs it |
| `origin`, `voxel_size` | `(z, y, x)` position of the first voxel and voxel spacing, in `units`. Placement is translation only, and all tiles of a mosaic share units and voxel size |
| `channel` | dye name; tiles with the same name are fused into one output channel |
| `group` | optional label of tiles that are fused among themselves first, such as the `L`/`R` illumination side; `blend="sigmoid"` and `blend="midline"` then join the groups across their overlap |
| `timepoint` | timepoint index (`0` for a single timepoint) |
| `attrs` | free-form reader metadata (stack name, grid position, ...); `stack` also matches the tiles of a position across timepoints |

Things to get right:

- **Keep loading light.** `_scan()` should read metadata only, never pixel data. Give the tile arrays their `shape` and `dtype` from the metadata, so no file has to be opened: this matters on network drives (the `luxendo` layout lists its stack folders in parallel and reads one JSON per folder; the `opera` layout reads its index in one pass).
- **Make tile data picklable for parallel fusion.** `fuse_tiles(workers > 1)` reads tiles in worker processes when the data allows it. `TiffStackArray` and `MicroReaderTileArray` open the file on every read, hold no handle and set `picklable = True`; use them, or the same pattern, for file-backed tiles. Other data falls back to threads.
- **Close what you open.** Append open file handles to `self._open_files`; `close()` and the context manager close them.
- **Name tiles stably.** `tile_id()` (`<channel>/<stack>`) is used by `skip`, the CSV batch `tiles` column and the napari tile map. Set `attrs["stack"]` to the vendor's stack name, the same at every timepoint: fusion uses it to give all timepoints the geometry of the reference timepoint. Without it the id falls back to the tile's index, which changes with the scan order, and tiles are matched across timepoints by their order, which breaks when a timepoint misses a tile.

`visualize()`, `fuse()`, `plan_fusion()`, `zarrsmith fuse` and the napari widget then work unchanged.

### Register it

1. Export the class from `zarrsmith/mosaic_manager/__init__.py`.
2. Add it to `MOSAIC_READERS` in `zarrsmith/mosaic_manager/readers.py`: the command line and the napari widget take their readers from there. If the folder layout is recognisable, add a rule to `detect_microscope()` there too: `zarrsmith fuse` then picks the reader without `--microscope`, and every reader refuses a folder recognised as another microscope's (`WrongReaderError`, raised by `MosaicManager.__init__` before `_scan()`).
3. Command line: add the key to `FUSE_MICROSCOPES` (the `--microscope` choices, `zarrsmith/cli/__arguments.py`).
4. Documentation: add it to the reader table in [Mosaics](mosaic.md).

Reader options other than the path (such as `flatfield`) are passed by the command line and the napari widget only to readers that accept them (`reader_options()`, from the signature of the class or of the `MOSAIC_READERS` entry).

For a format micro-reader reads, do not subclass `MicroReaderMosaicManager`: write a layout for it, an object with the steps of `_scan()` that differ (`check(m)` refuses a path before it is opened, `prepare(m, images)`, `tiles_of(m, image)` gives the tiles of one micro-reader image, `label_fields(m, tiles)`), or a whole `scan(m)`, where `m` is the reader. Name it in `layout_for()` (`micro_reader_mosaic_manager.py`) and add a rule for its paths to `detect_microscope()`, as the `zeiss` (`CziLayout`: placement from the CZI directory), `opera` (`HarmonyLayout`: geometry and flat-field from the Harmony index) and `luxendo` (`LuxendoLayout`) layouts are. `MicroReaderMosaicManager(path, layout="<name>")` then reads only that microscope's acquisitions, and without `layout`, as `zarrsmith fuse` and the napari widget read every acquisition, applies the same details to a path `detect_microscope()` recognises. Their tiles are `MicroReaderTileArray`s (`zarrsmith.utils.micro_reader`): picklable, they keep only the path, the options of `micro_reader.open` and the image index, and every process opens each file once; `planes` picks the planes of the image and `transform` corrects whole planes (e.g. a flat-field). For data stored as one file per plane without micro-reader, `TiffStackArray` builds on `PlaneStackArray`, which you can subclass for other formats.

### Test it

Fusion can be tested with in-memory tiles: a `MosaicManager` subclass whose `_scan()` returns `Tile`s holding small numpy arrays at known origins (see `tests/test_mosaic_fusion.py`). For the reader itself, write a few tiny tiles in the vendor format to `tmp_path` and check positions, channels, groups and `tile_id()`s (see `tests/test_luxendo_mosaic.py`).

## Layout of `zarrsmith.utils`

Shared helpers live in one place each, so readers, writers and the napari viewer behave the same way:

| Module | What it owns |
| --- | --- |
| `colors` | `parse_channel_color` / `parse_color` / `ome_color_to_hex` / `hex_to_rgb` and the default channel palette |
| `units` | `normalize_unit`, `to_micrometers` |
| `axes` | axis validation, `to_tczyx`, index selections |
| `chunks` | `shape_tuple`, `get_chunks`, `rechunk_to_shape` |
| `downsampling` | factor math and `downsample_nearest` (NumPy or Dask) |
| `metadata`, `ome` | `build_metadata`, `ChannelInfo`, `scale_for_level`, `parse_ome_xml` |
| `dataset_ops` | validation and in-place edits shared by `MicroscopeManager` and `ZarrManager` (`subset_levels`, `reorder_channels`, `apply_metadata_updates`) |
| `ngff` | `ZarrWriteConfig`, array creation (`_array_create_kwargs`), sharding, NGFF metadata (`_write_ngff_metadata`, through ome-zarr-py) and the pyramid writers |
| `chromatic_shift` | Z chromatic shift estimation (`estimate_chromatic_shift`) and the writer of corrected stores that copies the input's array layout (`write_chromatic_shift_corrected`); see [Chromatic shift correction](chromatic-shift.md) |
| `store_copy` | shared steps of the writers that copy a store with its structure (chromatic shift, resampling) |

## Running the tests

The tests need the `dev` extra (`pip install -e ".[dev]"`), which also installs every microscope reader. Without a reader's libraries, its tests are skipped, not failed.

```bash
pytest -q                  # everything (about 4.5 minutes); CI runs this
pytest -q -m "not slow"    # skip the tests marked slow (about 1.5 minutes), while you work
```

Tests that take a second or more (real shift estimates, camera registrations, resampling) are marked `@pytest.mark.slow`; mark a new one the same way.

## Documentation

ZarrSmith uses **Sphinx + MyST + AutoAPI**, and the `documentation/` folder is the Sphinx source:

- the root `README.md` is the landing page. `documentation/index.md` pulls it in with a MyST `include`, so it is never copied;
- every other page is a Markdown file in `documentation/`, readable on GitHub and rendered on the documentation site;
- API pages are generated from the Python docstrings, so documenting classes, methods and helpers in the source code is the best way to improve the API reference.

To add a page, create `documentation/<page>.md`, add it to the `toctree` in `documentation/index.md` and link it from the README table. Build the site locally with:

```console
pip install -e .[docs]
sphinx-build documentation _build
```

The API entry points to document and keep stable are:

- `MicroscopeManager`, the vendor reader classes and `ZarrManager` in `zarrsmith.microscope_manager`
- `MosaicManager`, `Tile`, `TiffStackArray`, `MicroReaderTileArray`, `fuse_tiles` and `plan_fusion` in `zarrsmith.mosaic_manager`
- the zarr-writing helpers in `zarrsmith.utils`
- the CLI entry points in `zarrsmith.cli`
- the napari widgets in `zarrsmith.napari`
