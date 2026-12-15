<h1>
  <img src="https://raw.githubusercontent.com/embl-mif/zarrsmith/main/zarrsmith/napari/resources/zarrsmith-icon.svg" alt="ZarrSmith logo" width="120" align="left">
  ZarrSmith — microscopy I/O, OME-Zarr forging, and NGFF utilities
  <br clear="left">
</h1>
<!-- The logo and the links to the documentation are absolute URLs so that they also work on PyPI.
documentation/index.md repeats this header in Markdown (Sphinx needs a Markdown title and does not
rewrite HTML paths) and includes this README from here. -->

![Python](https://img.shields.io/badge/python-3.12%20%7C%203.13-green)
[![License](https://img.shields.io/github/license/embl-mif/zarrsmith.svg)](https://github.com/embl-mif/zarrsmith/blob/main/LICENSE)
[![Tests](https://github.com/embl-mif/zarrsmith/actions/workflows/tests.yml/badge.svg)](https://github.com/embl-mif/zarrsmith/actions/workflows/tests.yml)
[![codecov](https://codecov.io/gh/embl-mif/zarrsmith/graph/badge.svg)](https://codecov.io/gh/embl-mif/zarrsmith)
[![Documentation](https://github.com/embl-mif/zarrsmith/actions/workflows/documentation.yml/badge.svg)](https://github.com/embl-mif/zarrsmith/actions/workflows/documentation.yml)
[![Docker](https://github.com/embl-mif/zarrsmith/actions/workflows/docker-publish.yml/badge.svg)](https://github.com/embl-mif/zarrsmith/actions/workflows/docker-publish.yml)
[![GitHub release](https://img.shields.io/github/v/release/embl-mif/zarrsmith.svg)](https://github.com/embl-mif/zarrsmith/releases)
[![GitHub stars](https://img.shields.io/github/stars/embl-mif/zarrsmith.svg?style=social)](https://github.com/embl-mif/zarrsmith/stargazers)

**ZarrSmith** is a Python package for reading microscopy datasets from multiple acquisition systems, building multiscale pyramids, writing **OME-NGFF / OME-Zarr**, and working with those datasets from Python, the command line and napari.

The rendered documentation is at **[embl-mif.github.io/zarrsmith](https://embl-mif.github.io/zarrsmith/)**.

> [!NOTE]
> ZarrSmith was called **PyMIF** up to version 0.5.5. From 0.6.0, import `zarrsmith` and run the `zarrsmith` command instead of `pymif`. The Docker images of PyMIF stay available at `ghcr.io/embl-mif/pymif:<version>`; newer images are at `ghcr.io/embl-mif/zarrsmith`.

---

## What ZarrSmith does

- **Microscope managers** read Luxendo, Opera, SCAPE, Viventis, Zeiss, Evident (Olympus VSI) and OME-Zarr datasets into one lazy (Dask) API with a shared metadata schema. → [Readers and conventions](https://embl-mif.github.io/zarrsmith/readers.html)
- **OME-Zarr writing**: full export, empty datasets and groups, image and label region updates, any subset of the `tczyx` axes. → [Python API](https://embl-mif.github.io/zarrsmith/python-api.html)
- **Pyramids and subsetting**: multiscale generation, cropping, channel reordering, metadata updates. → [Python API](https://embl-mif.github.io/zarrsmith/python-api.html)
- **Mosaics**: raw tiles shown at their stage position and fused into one OME-Zarr image (3D or projection, one timepoint or a timelapse). → [Mosaics](https://embl-mif.github.io/zarrsmith/mosaic.html)
- **Chromatic shift correction**: the Z offset between channels measured on the sample itself, on the reference channel and timepoint you choose and applied to every timepoint, and a corrected copy with the same layout as the input. → [Chromatic shift correction](https://embl-mif.github.io/zarrsmith/chromatic-shift.html)
- **Command line**: one-off and CSV-batch conversion, mosaic fusion, chromatic shift correction and pixel size changes. → [Command line](https://embl-mif.github.io/zarrsmith/cli.html)
- **Tiles only where the objects are**: `zarrsmith object-mask` finds the objects of an image in a moment (every channel scaled to its noise, added up, blurred and split by Otsu on a coarse level, per timepoint; an empty field gives none), and `zarrsmith plan-tiles --objects` then tiles only the box around them and leaves out the tiles without objects, so a segmentation on GPU tiles (e.g. Cellpose on a screen) skips the empty background. A mask of the objects made with another tool works too (a label OME-Zarr or a TIFF), and `--per_object` gives each object its own tile, sized to it. → [Tile only where the objects are](https://embl-mif.github.io/zarrsmith/cli.html#tile-only-where-the-objects-are)
- **Napari widgets**: conversion with ROI selection, mosaic fusion, exploration of segmented objects (features plot linked with the viewer, measuring and filtering them), and an object mask (where the objects are, and the tiles a segmentation would run on). → [Napari plugin](https://embl-mif.github.io/zarrsmith/napari-plugin.html)
- **Output tuning**: sharding, singleton axes, parallel writing, progress bars. → [Advanced writing options](https://embl-mif.github.io/zarrsmith/advanced.html)

**Remote OME-Zarr:** inputs can be read at remote addresses (`https://…`, `s3://…`, `gs://…`): an image for every command that reads OME-Zarr, and a folder of tile stores for `fuse` and `fuse-labels`. Public S3 buckets are read anonymously when no AWS credentials are configured. Outputs are always local: write them locally, then copy them up. Raw microscope acquisitions are read from local or mounted folders only. `zarrsmith zip` packs an OME-Zarr into one zipped `.ozx` file (RFC-9) to share or upload.

<!-- demo-start: GitHub-hosted videos, which GitHub plays inline. documentation/index.md skips this block,
since they play only on github.com. -->
## In napari

**Converter**: a region of interest cropped out of a 2.2 TB stitched whole brain (2 channels, 2820 x 16304 x 12055 px). Draw a box, set the Z range, and the region is written in the background as an OME-Zarr of its own.

https://github.com/user-attachments/assets/55b62e77-b099-4424-962e-32818ce37d59

**Mosaic Fusion**: the 1925 tiles of an Opera plate (25 wells, 4 channels) at their stage positions; four tiles picked on the tile map and fused into a 3D OME-Zarr at full resolution.

https://github.com/user-attachments/assets/e5e32dd4-0537-4aca-929f-1a90d77eacb0

**Objects Explorer**: hovering a point shows a thumbnail of its object, clicking a point goes to the object, and clicking an object in the image marks it on the plot, in 2D and in 3D.

https://github.com/user-attachments/assets/95ce640e-eb68-47ed-b2e4-cca2a37c7ada
<!-- demo-end -->

## Installation

```console
conda create -n zarrsmith python=3.12
conda activate zarrsmith
pip install zarrsmith
```

`pip install zarrsmith` is the core; the microscope readers and the napari widgets are extras:

| Install | Adds | For |
|---|---|---|
| `pip install zarrsmith` (or `zarrsmith[core]`) | the core | every command on OME-Zarr data, including `fuse` of OME-Zarr tiles |
| `pip install "zarrsmith[readers]"` | every microscope reader: Zeiss, Evident, Opera, Viventis, Scape, Luxendo | `convert`, and `fuse` of raw microscope tiles |
| `pip install "zarrsmith[napari]"` | napari, Qt, and every reader | the napari widgets |
| `pip install "zarrsmith[notebooks]"` | Jupyter | running the example notebooks |

Extras combine, e.g. `pip install "zarrsmith[napari,notebooks]"`. Without the readers, `convert` says which extra to install when it opens a microscope file.

### For developers

Working on zarrsmith itself (tests, documentation, releases) uses three more extras, best installed from a clone in editable mode (`pip install -e ".[dev]"`):

| Extra | Adds | For |
|---|---|---|
| `dev` | pytest, the OME-Zarr validator, packaging tools, every reader | running the tests (on every format) and building the package |
| `docs` | Sphinx and its themes | building the documentation website |
| `all` | every extra: readers, napari, notebooks, dev, docs | a full development setup (as `environment.yml`) |

See [Contributing](https://embl-mif.github.io/zarrsmith/contributing.html) for the development workflow.

Installing from source, development installs, versioning and releases: [Installation and versioning](https://embl-mif.github.io/zarrsmith/installation.html).

## Quick start

```python
import zarrsmith.microscope_manager as mm

source = mm.ViventisManager("path/to/Position_1")   # any microscope manager
source.build_pyramid(num_levels=3)
source.to_zarr("output.zarr")                       # NGFF v0.5 / Zarr v3

z = mm.ZarrManager("output.zarr")
z.visualize()                                       # open in napari
```

```console
zarrsmith convert -i INPUT_PATH -m MICROSCOPE -z OUTPUT_ZARR
zarrsmith fuse -i ACQUISITION_FOLDER -z OUTPUT_ZARR -rds 4 8 8   # fuse raw tiles
zarrsmith chromatic-shift -i INPUT_ZARR -z OUTPUT_ZARR -r shift.json   # align channels in Z
zarrsmith resample -i INPUT_ZARR -z OUTPUT_ZARR -ps 1 0.5 0.5          # change the pixel size (Z Y X)
```

## Documentation

**Getting started**

| Page | Contents |
|---|---|
| [Installation and versioning](https://embl-mif.github.io/zarrsmith/installation.html) | environments, extras, release labels |
| [Readers and conventions](https://embl-mif.github.io/zarrsmith/readers.html) | supported microscopes, shared reader behaviour, logging |

**Working with data**

| Page | Contents |
|---|---|
| [Python API](https://embl-mif.github.io/zarrsmith/python-api.html) | export, empty datasets, axis-aware metadata, labels, region writes |
| [Mosaics](https://embl-mif.github.io/zarrsmith/mosaic.html) | raw tiles, placement check, fusion options, timelapses |
| [Chromatic shift correction](https://embl-mif.github.io/zarrsmith/chromatic-shift.html) | measuring the Z offset between channels, the corrected dataset, checking the result, `zarrsmith chromatic-shift` |
| [Advanced writing options](https://embl-mif.github.io/zarrsmith/advanced.html) | sharding, singleton axes, parallel writing, progress bar |

**Interfaces**

| Page | Contents |
|---|---|
| [Command line](https://embl-mif.github.io/zarrsmith/cli.html) | `zarrsmith convert`, `zarrsmith fuse`, `zarrsmith chromatic-shift`, `zarrsmith resample` (one dataset or a CSV batch), `zarrsmith plan-tiles` and `zarrsmith object-mask` (tiling only where the objects are) |
| [Napari plugin](https://embl-mif.github.io/zarrsmith/napari-plugin.html) | converter, mosaic fusion, objects explorer and object mask widgets |

**Reference**

| Page | Contents |
|---|---|
| [API reference](https://embl-mif.github.io/zarrsmith/autoapi/zarrsmith/index.html) | generated from the docstrings |
| [Contributing](https://embl-mif.github.io/zarrsmith/contributing.html) | package layout, adding a microscope manager or a mosaic manager, `zarrsmith.utils`, documentation |

## Help

For questions or bug reports, open an
[issue](https://github.com/embl-mif/zarrsmith/issues) on GitHub, or contact the current maintainers.

> [!IMPORTANT]
> If you use ZarrSmith in work, please acknowledge ZarrSmith and its developers at the EMBL Mesoscopic Imaging Facility and the EMBL Data Science Centre.
