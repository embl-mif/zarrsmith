# Readers and conventions

The microscope managers in `zarrsmith.microscope_manager` read a dataset and normalize it to one shared API.

The main reader classes currently exposed by `zarrsmith.microscope_manager` are:

- `ArrayManager` — wrap an in-memory NumPy or Dask array using ZarrSmith metadata conventions.
- `MicroReaderManager` — every microscope, and every format [micro-reader](https://github.com/bugraoezdemir/micro-reader) reads: Zeiss CZI, Olympus/Evident cellSens VSI (the `.vsi` file plus its `_<name>_/` folder of `.ets` pixel data), Luxendo datasets already fused (XML + HDF5), Opera Phenix / Operetta images stitched by Harmony (`stitchresult/*.ome.tiff`), Viventis LS1 positions (the position folder or its companion `.ome`), Leica SCAPE OME-TIFFs (with `Metadata/<name>.xlif` beside them), Nikon ND2, Leica LIF/LOF/XLEF, Imaris, Olympus OIR/OIB/OIF, DeltaVision, MRC, ICS, KLB, Micro-Manager, MetaMorph, whole-slide TIFFs (SVS, NDPI, ...) and plate formats (`zarrsmith convert -m micro-reader`, detected from the file suffix). A file holds one or more images (scenes, series, wells and fields), listed in `scenes`: one is loaded at a time, select it with `scene_index`; an index the file does not have is an error. The stored resolution levels are the pyramid (e.g. a CZI's pyramid, the lower-resolution levels cellSens stores for a large VSI); tiles are placed on one canvas (micro-reader's `tiles="mosaic"`, not blended) for the formats that can (CZI, Leica, FluoView tiling sets, BigDataViewer), otherwise every tile is its own image (fuse them with `zarrsmith fuse -m micro-reader`). A pixel size the file does not record is 1 and marked as unrecorded. Some formats get what zarrsmith reads differently from micro-reader: a `.czi` its scenes (not a plate's wells), first phase only; a `.vsi` cellSens' stage position (micro-reader's `stage_position`: `x`, `y`, and the stage `z` where a frame records it, as in a multi-tile acquisition) and no slide photo among the scenes; a Harmony stitched OME-TIFF its binned levels and the position of its fields (from the raw index of the export); a Viventis position its stage position (from the acquisition settings); a SCAPE OME-TIFF the names and colours of its channels (the LUTs of its `.xlif`; a raw SCAPE OME-TIFF holds every tile of its region, one scene each). A file micro-reader cannot read is an error. A `.czi` scene's position is micro-reader's: the stage reading of its corner, with the focus of its first plane as `z` (a scene stitched in ZEN: its `CenterPosition`), and so is its time interval.
- `ZarrManager` — OME-Zarr datasets, NGFF v0.4 and v0.5 (it reads both and writes either, `zarr_format=2` for v0.4).

`zarrsmith convert` and the napari converter have two readers, `READERS = {"micro-reader": MicroReaderManager, "zarr": ZarrManager}`: every microscope's datasets are read with `MicroReaderManager`, OME-Zarr stores with `ZarrManager`. `detect_format(path)` names what a path is (`"zeiss"`, `"evident"`, `"luxendo"`, `"opera"`, `"viventis"`, `"scape"`, `"micro-reader"` for any other format micro-reader reads, `"zarr"`, or `None`), and `detect_reader(path)` returns the reader for it and its name (`(MicroReaderManager, "micro-reader")` or `(ZarrManager, "zarr")`). The details of each microscope (see above) come from the path. A dataset micro-reader cannot read is an error: there is no other reader to fall back on.

All file-based readers share the same conventions:

- The dataset location is the first argument (`path`) and `chunks` is an optional TCZYX tuple. When omitted, `chunks` defaults to the manager's `DEFAULT_CHUNKS` (`(1, 1, 8, 4096, 4096)`).
- The dataset is read in the constructor, so `.data` (one lazy dask array per pyramid level) and `.metadata` are available immediately. `read()` returns `None`.
- Managers can be used as context managers, which closes any open file on exit:

  ```python
  with mm.MicroReaderManager("path/to/file.czi") as dataset:
      dataset.to_zarr("output.zarr")
  ```
- The metadata uses one spelling everywhere: channel colors are `RRGGBB` hex strings (no `#`), spatial units are NGFF names such as `"micrometer"`, and time units are e.g. `"second"`.
- Progress messages (opened scenes, subsets, metadata updates, the Zarr tree printed when opening a store) go through the standard `logging` module under the `"zarrsmith"` logger and are silent by default. Show them with:

  ```python
  import logging
  logging.basicConfig(format="%(message)s")
  logging.getLogger("zarrsmith").setLevel(logging.INFO)
  ```

To support a new acquisition system, see [Adding a microscope manager](contributing.md#adding-a-microscope-manager); for acquisitions saved as separate tiles, see [Mosaics](mosaic.md).

## Position (translation)

`metadata["translations"]` holds where a dataset was acquired: one dict per pyramid level, keyed by spatial axis, with the physical position (in the units of `metadata["units"]`, µm for the vendor readers) of the centre of voxel `[0, 0, 0]`, e.g. `[{"z": -1049.0, "y": 198.5, "x": 8988.5}]`. Coarser levels follow the NGFF 0.6 convention, where a pixel's position is its centre: a level that averages or bins blocks of the level above (`mean`, `mode`, a vendor's binned pyramid such as Opera's) sits at `t0 + (s_k - s0) / 2`, `s_k` being its pixel size, and a `nearest` level keeps the position of level 0. It is written as the NGFF `translation` after the `scale` of every level, so that viewers place datasets acquired at different stage positions side by side, and `ZarrManager` reads it back (combined with a `coordinateTransformations` of the multiscale itself, which some writers use). `None` means the position is unknown: no `translation` is written, as before, unless the coarser levels are averaged (`mean`/`mode` pyramids, Opera's binned levels). Those still need their offset from level 0, so they are placed from an origin of 0, which NGFF reads the same as no translation. Subsetting moves the position to the first kept voxel, a dropped singleton axis drops its entry, resampling keeps it, and pyramids place their levels as above.

Where each reader finds it:

| Reader | Source | Without it |
|---|---|---|
| `MicroReaderManager`, Harmony stitched image | The stitched `stitchresult/<well>_F<n>.ome.tiff` has none: the raw `Images/Index.xml` of the export is looked up two folders up, and the corner of the well's fields is placed as the Harmony tiles are placed (`zarrsmith fuse -m opera`: well on the plate, `y` flipped, relative `PositionZ`). `stitchresult/FieldTables.json`, when present, selects the fields of cluster `F<n>`. Harmony refines the field positions by about 2 µm. | `None` |
| `MicroReaderManager`, Viventis position | `<acquisition>/Settings/STAGE_PositionSettings.json`, entry named as the position in the companion OME-XML (`Position 3` for `Position 3_Settings 1`; else like the folder), used as given: the file does not say whether it is the centre or the corner of the field. | `None` |
| `MicroReaderManager` | micro-reader's `metadata.position`: the centre of the first pixel, converted from each format's own convention (none for OIB/OIF, OIR alone, DeltaVision, MetaXpress, IN Cell, Cellomics, ...). Plate fields are relative to the centre of their well. Zeiss files: the stage reading of the scene's corner with the focus of its first plane as `z`; a scene stitched in ZEN is placed by its `CenterPosition`. Evident files: micro-reader's `stage_position`, the `RWC frame origin` of the scene (x, y) and the stage z of its first frame that records one (multi-tile acquisitions). Opera (stitched) and Viventis files: see the rows above. | `None` |
| `ArrayManager` | `translations` in the metadata you pass: a dict, a sequence in spatial axis order, or one per level | `None` |
| `ZarrManager` | the NGFF `translation` | `None` |

Set or clear it on any manager with `update_metadata({"translations": {"y": 10.0, "x": -5.0}})` (`None` clears it). `visualize()` places the napari layers at the position; the objects explorer works in the voxel frame of the image and ignores it.
