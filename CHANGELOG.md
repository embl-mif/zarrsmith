# Changelog

All notable changes to ZarrSmith are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). Versions follow the git tags; releases up to 0.7.1 are described in the [GitHub releases](https://github.com/embl-mif/zarrsmith/releases).

## [Unreleased]

Every microscope is now read with [micro-reader](https://github.com/bugraoezdemir/micro-reader) (0.8.0), and ZarrSmith has two readers: `micro-reader` for microscope files and `zarr` for OME-Zarr stores. This release removes the per-microscope readers and the deprecated command names and options. Scripts and batch CSV files that use them need the changes listed under *Removed*.

### Added

- **`MicroReaderManager`** reads Zeiss CZI, Evident/Olympus VSI, Luxendo, Opera Harmony stitched images, Viventis, Leica SCAPE and every other format micro-reader reads. New formats include:
  - Nikon ND2;
  - Leica LIF/LOF/XLEF;
  - Imaris;
  - Olympus OIR/OIB/OIF;
  - DeltaVision, MRC, ICS, KLB;
  - Micro-Manager, MetaMorph;
  - whole-slide TIFFs (SVS, NDPI, ...);
  - plate formats.

  ZarrSmith adds only what micro-reader does not give, or gives differently, through per-format details:
  - CZI scenes;
  - VSI stage positions;
  - Harmony binned levels and field positions;
  - Viventis stage positions;
  - SCAPE channel names and colours, from `Metadata/<name>.xlif`.
- **`MicroReaderMosaicManager`** reads the raw tiles of every microscope. Each microscope's layout (`CziLayout`, `HarmonyLayout`, `LuxendoLayout`) finds and places the tiles as before. The layout is detected from the path; `layout="zeiss"`, `"opera"` or `"luxendo"` asks for one explicitly and refuses another microscope's data. It also fuses any other tiled format micro-reader reads with stage positions:
  - Leica LIF/XLEF tile scans;
  - ND2 multipoint;
  - OME-TIFF;
  - Imaris;
  - BigDataViewer;
  - FluoView tiling sets;
  - scanR;
  - plates.

  Its tiles are `MicroReaderTileArray`s, which parallel fusion can read in worker processes.
- **`detect_format(path)`** names the microscope a path comes from (`"zeiss"`, `"evident"`, `"luxendo"`, `"opera"`, `"viventis"`, `"scape"`, `"micro-reader"`, `"zarr"` or `None`).
- **SCAPE scenes and positions:**
  - A raw SCAPE OME-TIFF lists every tile of its region as a scene (`--scene_index`). Before, only the first tile was read.
  - Each image has its stage position.

### Changed

- **Reader choices.**
  - `zarrsmith convert -m` and `zarrsmith fuse -m` take `micro-reader` or `zarr`, and are detected from the input path when left out.
  - The napari Converter and Mosaic Fusion widgets have the same two choices, labelled *Reader*. They switch to the right one when a path is chosen.
- **Reader registries.**
  - `READERS` is `{"micro-reader": MicroReaderManager, "zarr": ZarrManager}`.
  - `MOSAIC_READERS` is `{"micro-reader": MicroReaderMosaicManager, "zarr": ZarrMosaicManager}`.
  - `detect_reader(path)` returns one of these readers and its name.
- **Opera stitched images:**
  - channel colours come from the OME-XML (e.g. `00FF00` instead of the index's `3EFF00`);
  - the time step is read from the file; it used to default to 1 s.
- **Dependencies.**
  - The `readers` extra needs `micro-reader>=0.8.0,<0.8.1`.
  - `bioio`, `bioio-czi`, `aicspylibczi` and `slideio` are no longer used.
  - `h5py` is only needed for the tests (`dev`).

### Removed

- **Microscope managers:**
  - `ZeissManager`, `EvidentManager`, `LuxendoManager`, `OperaManager`, `ViventisManager` and `ScapeManager`: use `MicroReaderManager`.
  - `ZarrV04Manager`: use `ZarrManager`, which reads NGFF v0.4 and v0.5, and writes v0.4 with `ngff_version="0.4", zarr_format=2`.
- **Mosaic managers:** `ZeissMosaicManager`, `OperaMosaicManager` and `LuxendoMosaicManager`: use `MicroReaderMosaicManager(path)`, or `MicroReaderMosaicManager(path, layout="zeiss")` (`"opera"`, `"luxendo"`) to name the layout.
- **Reader names:** `luxendo`, `opera`, `viventis`, `zeiss`, `evident`, `scape` and `zarrv04` are no longer reader names: in `-m`, in the `microscope` column of batch CSV files, in `READERS` and in `MOSAIC_READERS`. Use `micro-reader` (or `zarr`), or leave the value empty to detect it.
- **Old command names:** use the new names instead.

  | Old | New |
  |---|---|
  | `zarrsmith 2zarr` | `zarrsmith convert` |
  | `zarrsmith batch2zarr -i FILE.csv` | `zarrsmith convert --batch FILE.csv` |
  | `zarrsmith mosaic2zarr` | `zarrsmith fuse` |
  | `zarrsmith batch-mosaic2zarr`, `batchmosaic2zarr` | `zarrsmith fuse --batch FILE.csv` |

- **Old flags:** use the new spellings instead.

  | Command | Old | New |
  |---|---|---|
  | `fuse` | `-t` | `-tl` (tiles) |
  | `fuse` | `-od`, `--out_dtype` | `-dt`, `--dtype` |
  | `fuse` | `-lo`, `-lm` | `zarrsmith fuse-labels -lo ... -lm ...` |
  | `chromatic-shift` | `-rc` | `-ref` |
  | `allocate` | `-o`, `--out` | `-z`, `--zarr_path` |

  `-f`, `-g` and `--timepoint` are still accepted as abbreviations of `-fi`, `-gr` and `--timepoints`.
- **`temp_dir`:** the `fuse` option `-td/--temp_dir`, its batch CSV column, and the `temp_dir` and `temp_compression` arguments of `fuse_tiles` are gone. They were already ignored: level 0 is fused directly into the output.

### Fixed

- Zeiss tile scans: a tile that moved between timepoints is placed in its own box at each timepoint.
- CZI scenes:
  - the position is the stage reading of the scene's corner, with the focus of its first plane as `z`;
  - a scene stitched in ZEN takes its `CenterPosition`;
  - the time interval comes from the file.
- Viventis positions are found in renamed acquisition folders.

[Unreleased]: https://github.com/embl-mif/zarrsmith/compare/v0.7.1...HEAD
