# Mosaics: raw tiles and fusion

Some acquisitions are saved as many separate **tiles** (stacks acquired at different stage positions) instead of one image. `zarrsmith.mosaic_manager` reads such tiles lazily, shows them in napari at their position and **fuses** them into one OME-Zarr image.

A mosaic manager is different from a [microscope manager](readers.md): a `MicroscopeManager` is *one* image, while a `MosaicManager` is a set of positioned tiles that only becomes an image once it is fused. The fused result is an ordinary OME-Zarr dataset, so everything else in ZarrSmith works on it.

| Class | Reads | Status |
|---|---|---|
| `LuxendoMicroReaderMosaicManager` | raw Luxendo acquisitions (`raw/<stack>/Cam_*.lux.h5` + `.json`), including the two cameras of a [MuVi SPIM](#muvi-spim-two-opposing-cameras): the `luxendo` reader, with micro-reader, else `LuxendoMosaicManager` | available |
| `LuxendoMosaicManager` | the same, with h5py | available |
| `OperaMosaicManager` | Opera Phenix / Operetta Harmony exports (`Images/Index.xml` + one TIFF per plane) | available |
| `ZeissMosaicManager` | Zeiss tile scans (one `.czi` file) | available |
| `MicroReaderMosaicManager` | any [other tiled format](#other-formats-micro-reader) micro-reader reads with stage positions: Leica LIF/XLEF tile scans, ND2 multipoint, OME-TIFF, Imaris, BigDataViewer, FluoView tiling sets, scanR, plates | available |
| `ZarrMosaicManager` | a folder of [OME-Zarr stores](#ome-zarr-stores-any-microscope) from any microscope, each placed at its NGFF translation | available |

`ZeissMosaicManager` and `OperaMosaicManager` are `MicroReaderMosaicManager`s: their own code finds the tiles and places them as before, and [micro-reader](https://github.com/bugraoezdemir/micro-reader) reads the pixels (`MicroReaderTileArray`). `LuxendoMicroReaderMosaicManager`, the `luxendo` reader of `zarrsmith fuse` and of the napari widget, is one too: it gives the tiles of `LuxendoMosaicManager` read with micro-reader. When micro-reader is not installed or cannot read the acquisition (a release that refuses stacks split into tiles, a re-acquired stack `*_R_<n>`, more files than the process may keep open), `LuxendoMosaicManager` reads it with h5py, as before (see below).

The first four readers are for the **raw** tiles. Data already fused by the vendor software is read by `zarrsmith convert` with micro-reader first, else with `LuxendoManager`, `OperaManager` (Harmony's `stitchresult/*.ome.tiff`) and `ZeissManager` ([readers](readers.md)).

Every reader first checks that the folder is not another microscope's: a Harmony export (`Images/Index.xml`) opened with `LuxendoMosaicManager`, or a Luxendo acquisition (`*.lux.h5`) opened with `OperaMosaicManager`, stops at once with a `WrongReaderError` naming the right reader. `detect_microscope(path)` returns `"zeiss"` (a `.czi` file), `"opera"`, `"luxendo"`, `"zarr"` (an OME-Zarr store or a folder of them, checked last), `"micro-reader"` (a file of another format micro-reader reads, by its suffix: `.lif`, `.nd2`, `.ims`, `.ome.tif`, ...) or `None`; `zarrsmith fuse` uses it when `--microscope` is not given, and the napari widget switches its *Microscope* choice to the detected one.

A runnable walk-through with synthetic data is in [examples/10_mosaic_fusion.ipynb](https://github.com/embl-mif/zarrsmith/blob/main/examples/10_mosaic_fusion.ipynb).

## Load and inspect

```python
from zarrsmith.mosaic_manager import LuxendoMosaicManager, plan_fusion

mosaic = LuxendoMosaicManager("path/to/2026-10-14_103957")   # acquisition folder (contains raw/)
mosaic.channels          # ['autofluo-488', 'cFos-647']
mosaic.groups            # ['L', 'R']  (illumination side)
mosaic.bounding_box()    # ((zmin, ymin, xmin), (zmax, ymax, xmax)) in micrometer

# Output shape and size, without reading any pixel data
print(plan_fusion(mosaic.tiles, ds=(4, 8, 8)).summary())

# Check placement: one napari layer per tile, at its stage position
mosaic.visualize(tiles=mosaic.select(channel="cFos-647"))
```

Loading reads only the JSON files (in parallel) and a single `.h5` header, so it stays fast on network drives.

`mosaic.tiles` is a list of `Tile` objects: a lazy `(z, y, x)` array (`data`), the position of its first voxel (`origin`), `voxel_size`, `channel`, an optional `group` and reader-specific `attrs`. `mosaic.tile(i)` returns one tile as an `ArrayManager`.

For Luxendo data, the two illumination sides of a dye (e.g. `autofluo-488-L` and `autofluo-488-R`) become **one channel** (`autofluo-488`). The side is kept as the tile `group`. If a stack was re-acquired (`*_R_<n>.lux.h5`), only the latest retake is used.

### MuVi SPIM (two opposing cameras)

A Luxendo **MuVi SPIM** images every stack with two cameras that look at the sample from opposite sides (`raw/stack_0-x00-y00_channel_2-DAPI_obj_left/Cam_left_00000.lux.h5` and `..._obj_right/Cam_right_00000.lux.h5`). `LuxendoMosaicManager` reads them with no extra option:

```python
mosaic = LuxendoMosaicManager("path/to/2026-11-10_125636")
mosaic.cameras           # ['left', 'right']
mosaic.fields            # ['field0', 'field1', 'field2', 'field3']: one per stack (sample)
mosaic.tile_id(tile)     # 'DAPI/0-x00-y00/right'
zm = mosaic.fuse("sample0.ome.zarr", field="field0", ds=(1, 4, 4))   # both cameras, both tiles
```

- **Camera.** Every tile has `Tile.camera`, the JSON `camera`.
- **Mirror.** The right camera sees the mirror image of the left one: its voxel-to-stage scale is negative along x in `affine_to_sample`. The tile gets `Tile.flip = (False, False, True)` and is mirrored back when it is read, for fusion and in napari. Both cameras share the stage position, so after the flip the two views overlap.
- **Frame.** Tiles are placed in the stage frame: the stage rotation (the last entry of `affine_to_sample`, 45° or 90°) is not applied. It is the same for all tiles of a stack. Tiles acquired at several rotations are not fused together.
- **Fields are stacks.** A MuVi experiment often holds several samples, each imaged as its own stack (`stack_0-...`, `stack_1-...`), possibly at another rotation. Every stack is one field, named after it: `0-x00-y00` and `0-x01-y00` are the two tiles of stack `0`, so `field0`. Fields are not guessed from touching tiles, as for other microscopes.
- **Blending the cameras.** The tiles of each camera are fused first, e.g. tiles `x00` and `x01` across their overlap in y, exactly as for any mosaic. Then the two views are blended along z, the detection axis: each camera gets the side of the stack it images sharply, the one its `detection_directions` points to (left: high z, right: low z). The switch follows the `sigmoid` of the other blends, over the whole depth and centred in the middle of the stack (`blend="midline"`: a sharp switch there). `plan.summary()` shows it as `2 cameras (blended along z, right -> left)`.
- **Projections.** The views of several cameras are merged with the maximum (`projection="max"`) or the mean (`"sum"`), since they cannot be blended along z once projected.
- **Selection.** `--cameras left` (CLI) or the *cameras* selector (napari) fuses only some cameras. Tile ids end with the camera (`DAPI/0-x00-y00/right`); `DAPI/0-x00-y00` still names both cameras, `0-x00-y00/left` every channel of one camera, and `0-x00-y00` everything at that position.
- **Not supported yet.** Tiles split by camera *and* by illumination side are refused.

#### Registering the camera views

Both cameras share the stage position, but their detection paths (objective, tube lens, camera) never match exactly: at the stage position the views are offset by a few micrometres and slightly rotated with respect to each other, so the fused image jumps where one camera hands over to the other. `register_cameras` measures the transform between the views on the images and applies it to the right view:

```python
results = mosaic.register_cameras(field="field0", reference_channel="DAPI")   # default: the first channel
for r in results.values():
    print(r.summary())   # right -> left (rigid): shift, rotation, misalignment before/after
zm = mosaic.fuse("sample0.ome.zarr", field="field0", ds=(1, 4, 4))
```

- **Where.** The fusion switches camera around the middle of the stack, so the transform is measured in a z band (default 200 um, `band_um`) centred on that handover plane, the middle of the overlap of the two views along z.
- **How.** Both views are read downsampled (`factors`, default `(1, 4, 4)`), band-passed to keep nucleus-sized structure (`structure_um`), and cut into 3D blocks. Blocks where both views hold structure are matched by phase correlation and kept when they correlate well once shifted (`min_ncc`). The model is fitted to the block shifts, weighted by their correlation, discarding outliers, and the matching is repeated on the corrected views (`rounds`).
- **Models.** `model="rigid"` (default): translation and rotation. The right tiles are then resampled on the left tile's grid, lazily, when the fusion (or napari) reads them (linear interpolation). `model="translation"`: the right tiles are only moved (`Tile.origin`), their data is read unchanged.
- **Channels.** The transform is measured on `reference_channel` (default: the first channel; a nuclear stain such as DAPI matches best) and applied to every channel of the stack. `reference_channel="all"` registers every channel on its own images instead, which also corrects a chromatic difference between the two cameras; a channel that cannot be registered (too little structure) takes the transform of the channel with the most matched blocks, with a warning.
- **Timepoints.** The transform is measured at `reference_timepoint` (default: the first timepoint) and applied to every timepoint, as the fusion places every timepoint with the geometry of its reference timepoint; `reference_timepoint="all"` registers every timepoint. On the command line and in napari, the fusion's reference timepoint (`-rtp`) is used.
- **Transforms file.** The [transforms file](#transforms-file) records the registration (`method` `"registration"`, and per tile `registration`: the matrix, and for a rotation the grid the data is resampled on), so `-tf` reuses it without measuring again. `reset_transforms()` goes back to the stage positions.

On the command line: `zarrsmith fuse ... -rc` (`--register_cameras`), optionally `-rch DAPI` (`--register_channel`, `all` for every channel) and `-rm translation` (`--register_model`) for a translation only.

### Opera (Harmony exports)

```python
from zarrsmith.mosaic_manager import OperaMosaicManager

mosaic = OperaMosaicManager("path/to/plate__2026-06-18T20_23_37-Measurement 1")  # contains Images/
mosaic.channels          # ['DAPI', 'Alexa 647_extended', ...]  (ChannelName of the index)
mosaic.fields            # ['A3_field0', 'A3_field1', 'B2_field0', ...]
mosaic.fuse("A3_MIP.ome.zarr", field="A3_field1", projection="max")
```

The path is the Harmony export folder, its `Images` folder or the `Index.xml` itself. Loading reads only the index (one pass, also for indexes of several hundred MB) and one TIFF header. Every Opera field of every channel is one tile, made of its planes (`r01c03f01p01-ch1sk1fk1fl1.tiff`, ...); tile ids are `channel/r01c03f01` (`"r01c03f01"` names that position in every channel).

- **Fields per well.** Tiles are grouped into fields within each well and the fields are named after it: `A3_field0`, `A3_field1`, ... These are the clusters that Harmony stitches into `A3_F1.ome.tiff`, `A3_F2.ome.tiff`, ...
- **Plate, well and field of each output.** A fused field records them in its root attribute `zarrsmith_hcs` (plate: the export folder's name; plate format; well; row and column, from 1; field and its number within the well). `zarrsmith plate` uses them to arrange the fields into an OME-Zarr plate or one OME-Zarr well per store: see [Arrange fields into a plate](cli.md#arrange-fields-into-a-plate).
- **Wells on the plate.** Harmony gives stage positions relative to the centre of each well, so each well is shifted to its place on the plate (A1 at the top left), using the well pitch of the plate format (`PlateRows` × `PlateColumns` in the index: 9 mm for 96 wells, 4.5 mm for 384, ...). Without a known format, wells are placed side by side. This only affects where the wells are shown, not the fused images.
- **Geometry**, as in the images stitched by Harmony (and read by `OperaManager`). The x/y pixel size is the `ImageResolution` of the index times the scale of the channel's `OrientationMatrix`, a calibration of a few percent (e.g. 0.5934 µm × 0.968 = 0.5744 µm). Tiles are centred on their field position, with the stage `y` axis running against the image rows. Planes are placed at their `PositionZ`, so the z step is the stage step.
- **Flat-field correction** (`flatfield=True`, the default). Harmony stores, for every channel, a background profile `P` (a 2D polynomial with a mean of 1) and the mean background level `Mean` (`FlatfieldProfile` in the index, or `FFC_Profile/*.xml`). Every plane is corrected as Harmony does: pixels above the background level, `raw >= Mean·P`, become `raw - Mean·(P - 1)` (the uneven background is removed), darker pixels become `raw / P`, both rounded to the data type. The result matches Harmony's stitched images to within rounding. Channels with an `Identity` profile (e.g. brightfield) are not changed; `mosaic.flatfields` lists the correction of every channel. Pass `flatfield=False` for the raw data.

Planes that Harmony marks as failed are read as zeros.

### Zeiss (tile scans)

`ZeissMosaicManager` reads one `.czi` file, not a folder:

```python
from zarrsmith import mosaic_manager as mos

mosaic = mos.ZeissMosaicManager("tile_scan.czi")
mosaic.fields            # ['scene0_TR1', 'scene1_P1']: one field per scene
mosaic.timepoints        # [0, 1]
mosaic.fuse("TR1.ome.zarr", field="scene0_TR1", ds=(1, 2, 2))

mos.ZeissMosaicManager("tile_scan.czi", scene_index=1)   # only this scene
```

- **Fields are scenes.** Every tile region or position of the ZEN experiment is one field, named after its index and name. Tile ids look like `AF488-T2/scene0_TR1-m01`.
- **Placement.** `y` and `x` are the stage reading micro-reader gives for the tile (versions after 0.7.2), moved at each timepoint by the tile's move in the pixel coordinates of the file, as micro-reader places it in the scene; with micro-reader 0.7.2 they come from the pixel coordinates alone, the stage position rounded to a pixel. `z` is the `FocusPosition` of the tile's first plane, read from the subblock directory of the file. micro-reader reads the pixels (every compression ZEN writes, JPEG XR included). Tiles are not registered, so the result can differ from the images stitched by ZEN by a few pixels.
- **Timelapses.** The file records slightly different positions at every timepoint. By default every timepoint is fused with those of the reference timepoint; `reference_timepoint="all"` uses those of each timepoint, see [Timepoints](#own-positions-per-timepoint). The fused output has 1 second per timepoint, like every fused timelapse, not the interval of the experiment.
- **Files without tiles**, such as the output of ZEN's *Stitching*, are refused: read them with `ZeissManager`.

### Other formats (micro-reader)

`MicroReaderMosaicManager` reads the tiles of any format [micro-reader](https://github.com/bugraoezdemir/micro-reader) places, one file (or a folder, for formats that are one):

```python
mosaic = mos.MicroReaderMosaicManager("tile_scan.lif")
mosaic.fields            # ['field0', ...]; ['B2_field0', 'B3_field0', ...] for a plate
mosaic.fuse("scan.ome.zarr", ds=(1, 2, 2))
mos.MicroReaderMosaicManager("cells.nd2", scene_index=2)   # only this series
```

- **One tile per image, channel and timepoint**: every image micro-reader opens with `tiles="separate"`. Tile ids look like `GFP/series0-tile3`, or `EGFP/B2-field4` for a plate.
- **Placement**: micro-reader's `metadata.position`, the centre of the first pixel (`z` 0 when the file records none), and its pixel sizes. Images without a position are left out with a warning; a file without any is refused.
- **Luxendo acquisitions** give the same tiles, cameras, illumination sides and fields as `luxendo`. micro-reader lists the stacks and reads the pixels. The tiles are placed in the stage frame: the stage rotation micro-reader applies is taken back out, using the JSON of the first file of each stack folder, which also gives the cameras' detection directions. Some acquisitions are read with `LuxendoMosaicManager` instead (`mosaic.delegate`), as before:
  - micro-reader releases that refuse stacks split into tiles (`x00`, `x01`);
  - re-acquired stacks (`*_R_1.lux.h5`);
  - acquisitions with more files than the process may keep open (`ulimit -n`): micro-reader keeps every file open.
- A folder of OME-Zarr stores is refused with a `WrongReaderError` that names `zarr`.
- **Fields**: positions are only comparable within one coordinate system (the stage, or one well of a plate), so fields are the touching tiles within each one.
- **Illuminations** become groups (`illumination1`), for `blend="sigmoid"` and `"midline"`.
- **Zeiss and Harmony** files give the same tiles as `zeiss` and `opera`: the details where those formats differ from micro-reader's view (`CziLayout`: placement from the CZI directory at every timepoint, `z` from the focus, scene fields; `HarmonyLayout`: Harmony's pixel calibration, flat-field (`flatfield=False` to skip it), failed planes, wells laid out on the plate) are applied by both. An older Harmony export whose index records the resolution only per image (`Index.idx.xml`), which `opera` refuses, is placed as micro-reader says, with a warning.

### OME-Zarr stores (any microscope)

`ZarrMosaicManager` takes a folder of OME-Zarr stores, from any microscope, converted with ZarrSmith or written by another tool, and places each one at its [position](readers.md#position-translation) (its NGFF `translation`):

```python
mosaic = mos.ZarrMosaicManager("converted/")   # every *.zarr store directly in the folder
mosaic.visualize()                             # one layer per store, at its stage position
mosaic.fields                                  # stores that touch form one field
mosaic.fuse("slide.ome.zarr", field="field0", ds=(1, 4, 4))
```

- **Tiles.** Every store gives one tile per timepoint and channel, from its full-resolution level, with its voxel size. Stores with the same channel names are fused channel by channel (`ch0`, `ch1`, ... without names). A 2D store is a tile one plane deep.
- **Label stores** (a segmentation run tile by tile) are read when the folder holds only label stores, or with `ZarrMosaicManager(folder, data_type="label")` (`zarrsmith fuse -dty label`, or `zarrsmith fuse-labels`). Their tiles are marked as label data, so they are fused into a label image without blending: no `data_type` or `blend` to give. In a folder that also holds images, the images are read and the label stores left out, with a message.
- **Left out**, with a message: a store fused from the stores of the same folder, i.e. an earlier fusion of this mosaic written into it (the widget's default output). Fused images record the files or folders of their tiles in the root attribute `zarrsmith_sources`. A fused field moved to another folder is an ordinary tile there.
- **Without a position**, a store is placed at the origin, with a warning: convert it with a reader that finds the position, or set one with `update_metadata({"translations": ...})`.
- **Fusion** needs one voxel size and unit for all the stores of a field. Stores that do not touch stay in separate fields, so for separately imaged positions (e.g. the files of a slide scanned one region at a time) the mosaic is mostly a way to see them side by side.

### Fields

A mosaic can hold several separate **fields**, for example two samples or two regions imaged in one acquisition. Tiles whose boxes overlap or touch (within one voxel) form one field: a connected component. When a mosaic is loaded, every tile gets a `field` label, `field0`, `field1`, ... numbered by position (by the `y`, then `x`, then `z` start of the field). A reader can set `Tile.field` itself; those labels are kept.

```python
mosaic.fields                      # ['field0', 'field1']
mosaic.field_tiles("field1")       # the tiles of one field
mosaic.select(field="field1", channel="cFos-647")
```

Fields are fused **one at a time**. `mosaic.fuse(out)` fuses the first field (`field0`) by default; pass `field="field1"` for another, and the output fits that field. Tiles from several fields are never fused together: `fuse`, `fuse_tiles` and the command line refuse with an error (`MultipleFieldsError`) before anything is read or written. Skipped tiles count, since they still set the output geometry. `plan_fusion` still returns a plan for such tiles, with `plan.error` set and the error in `plan.summary()`.

`visualize()` gives all tiles of a channel the same contrast, starting at the whole range of the data type (0 to 65535 for uint16), so nothing is read before the tiles appear. The layers of a channel are linked, so changing the contrast or gamma of one tile changes all of them. Pass `contrast_limits={"cFos-647": (100, 2000)}` to set them yourself, or `contrast_limits="auto"` to estimate them from a small sample: a 64³-voxel block from the centre of up to 6 tiles near the middle of each group, about 3 MB of reads per channel (`mosaic.contrast_limits()`), which can be slow on a network drive.

### Timepoints

A mosaic can hold several **timepoints**: `mosaic.tiles` then has the tiles of all of them, and `mosaic.timepoints` lists them. For Luxendo data a timepoint is the JSON `time_point` (or, without one, the order of the numbered acquisitions of a stack, `Cam_bottom_00000`, `Cam_bottom_00001`, ...); for Opera data it is the `TimepointID` of the index.

```python
mosaic.timepoints                  # [0, 1, 2, 3]
mosaic.select(timepoint=2)         # the tiles of one timepoint
mosaic.positions                   # one tile per position, the earliest of each

zm = mosaic.fuse("acq_t.ome.zarr", ds=(4, 8, 8), reference_timepoint=0)
zm.metadata["axes"]                # 'tczyx'

mosaic.fuse("part.ome.zarr", timepoints=[10, 11, 12])   # some timepoints, on the same grid
```

Every timepoint is fused with the geometry of one **reference timepoint**: the output grid, the offset of every tile and the transitions between tiles and groups are computed once from its tiles (the first timepoint by default) and applied unchanged to all timepoints. Positions reported at other timepoints are not used, so stage drift and changes of autofocus do not move a tile within the output. Parts of a timelapse fused in separate runs line up, since `reference_timepoint` does not have to be among `timepoints`.

- **The output** has a leading `t` axis: `tczyx`, or `tcyx` for projections, with the timepoints in increasing order. It is not downsampled. Fusing a single timepoint gives no `t` axis. The fused timepoints and the reference are recorded in the root attribute `zarrsmith_fusion`, because step `i` of the `t` axis is the `i`-th fused timepoint and not necessarily timepoint `i`. The metadata does not give the time between timepoints: the output has 1 second per timepoint.
- **Matching tiles.** A tile at another timepoint belongs to the reference tile with the same channel, group and stack name (`attrs["stack"]`); tiles without a stack name are matched by their order.
- **A tile missing at some timepoint** (e.g. an interrupted acquisition) stays blank there, with a warning. A tile without a counterpart at the reference timepoint is not fused, also with a warning, so choose as reference a timepoint with all positions.
- **A tile with another shape, voxel size or unit** than its reference tile cannot be placed the same way: the fusion stops with an error naming it. Leave that timepoint out with `timepoints`.
- **Fields** are labelled once per position, where it is first seen, so drift over time neither joins nor splits them. `field`, `tiles` and tile ids name the tiles of every timepoint. In `skip`, an id blanks that position at every timepoint and a `Tile` object only at its own timepoint.

`visualize()` shows one layer per position with a time slider, and every tile sits at its stage position of the current timepoint, see [Napari](#napari). This is what the file reports: a fusion with a reference timepoint puts a tile in the same place at every timepoint, and `reference_timepoint="all"` [follows the positions shown](#own-positions-per-timepoint).

#### Own positions per timepoint

When the positions recorded at every timepoint should be used, for example because the stage really moved, pass `reference_timepoint="all"` instead of a timepoint:

```python
zm = mosaic.fuse("acq_t.ome.zarr", ds=(4, 8, 8), reference_timepoint="all")
zm.root.attrs["zarrsmith_fusion"]      # {'timepoints': [0, 1, 2, 3], 'reference_timepoint': 'all'}
```

- **One output grid.** Every timepoint has the same shape, so the grid covers the tiles of all timepoints of the mosaic, slightly larger than with a reference timepoint. Voxels of a timepoint that its tiles do not reach stay 0.
- **Positions.** Every tile of every timepoint is placed at its own reported position, rounded to an output voxel, and the transitions between tiles and groups are computed for each timepoint. A tile therefore moves within the output when its reported position changes.
- **Parts line up.** The grid does not depend on `timepoints`, so parts fused in separate runs still line up, and a part has the size of the whole timelapse. A `crop` is given on this grid.
- **A tile missing at some timepoint** stays blank there, with a warning. Tiles may have another shape at another timepoint, but voxel size and unit stay the same for all tiles.

Reported positions are not registered. Whether they place the tiles better than one reference timepoint depends on how accurately the microscope reports them, so check the overlaps of the result.

## 3D fusion

```python
zm = mosaic.fuse(
    "acq_3D.ome.zarr",
    ds=(4, 8, 8),          # downsampling (z, y, x) applied while reading the tiles
    blend="sigmoid",       # default: smooth transitions between tiles and illumination sides
    levels=3,              # pyramid levels
    workers=4,             # tiles read in parallel processes
)
zm.metadata["axes"]        # 'czyx'
```

## 2D maximum projection (MIP)

```python
mip = mosaic.fuse(
    "acq_MIP.ome.zarr",
    projection="max",      # or "sum"
    ds=(1, 8, 8),          # only y/x matter for a projection
    workers=4,
)
mip.metadata["axes"]       # 'cyx'
```

The projection is computed at full resolution along z and then downsampled in y/x, so the output is small even for a large acquisition. A `crop` in `z` limits the planes that are projected.

## Position of the fused image

The fused image records where it is: its NGFF `translation` (`zm.metadata["translations"]`) is the corner of the fused tiles (the field, or the given tiles; moved to the `crop` when there is one), in the frame the reader places the tiles in, plus half an output voxel of `ds` (an output voxel averages `ds` input voxels). A projection has no `z` position. Fields fused separately therefore open side by side in a viewer, and an image stitched by the microscope software and read with a microscope manager (`ZeissManager`, `OperaManager`) lands at the same place as the fusion of its raw tiles. Per-timepoint positions (`reference_timepoint="all"`) stay in the placement of the data: NGFF has one translation per image.

## Fusion options

| Option | Values | Meaning |
|---|---|---|
| `ds` | `(z, y, x)` integers | downsampling applied while reading: each output voxel is the mean of its block (default `(1, 1, 1)`) |
| `projection` | `None`, `"max"`, `"sum"` | 3D volume (default) or a 2D projection along z |
| `blend` | `"sigmoid"`, `"max"`, `"sum"`, `"midline"`, `"none"` | how overlapping tiles are merged (default `"sigmoid"`), see below |
| `sigmoid_steepness` | number > 0 | steepness of the `sigmoid` transition, higher is sharper (default 4) |
| `channels` | list of names | tile channels to fuse, in output order (default: all) |
| `channel_names`, `channel_colors` | lists | names and colours (hex or matplotlib names) of the output channels |
| `crop` | `{"z": slice, "y": slice, "x": slice}` | part of the output to write, in output voxels (after `ds`) |
| `field` | field name | `MosaicManager.fuse` only: the field to fuse (default: the first one), see [Fields](#fields) |
| `tiles` | tiles or tile ids | `MosaicManager.fuse` only: the only tiles to fuse, the output fits them |
| `skip` | tiles or tile ids | tiles to leave blank, see below |
| `levels`, `downscale_factor` | integer, integer or `(z, y, x)` | pyramid levels (default 1; `None`: until no axis of the coarsest level is above 2048 voxels, the default of `zarrsmith fuse` and of the napari widget) and factor between them (default 2) |
| `pyramid_method` | `"mean"`, `"nearest"`, `"mode"` | downsampling of the pyramid levels (default: `"mean"`, `"nearest"` for labels) |
| `workers` | integer | shards fused in parallel (default 1; `0`: half of the cores, at most 16, no more than there are regions, as many as fit in half of the free memory, the default of `zarrsmith fuse` and of the napari widget). Each worker holds one shard of level 0, about twice its size: fewer workers are used, with a warning, when they would not fit in half of the free memory |
| `out_dtype` | dtype | default: input dtype, `float32` for `sum` |
| `data_type` | `"intensity"`, `"label"` | write a label image; needs `blend="none"` (the default for labels) and an integer dtype. Default: `"label"` when every tile is label data (tiles of label stores), else `"intensity"` |
| `midline_axis` | `"x"`, `"y"`, `"z"` | axis along which `sigmoid` and `midline` separate the groups or cameras (default: `z` for several cameras in 3D, `x` otherwise) |
| `transforms_path` | path, `True`, `False` | where the [transforms file](#transforms-file) is written before fusing (default `True`: next to the output) |
| `timepoints` | list of timepoints | timepoints to fuse (default: all), see [Timepoints](#timepoints) |
| `reference_timepoint` | timepoint or `"all"` | timepoint whose tiles set the geometry of every timepoint (default: the first); `"all"` places every timepoint at [its own positions](#own-positions-per-timepoint) |
| `overwrite` | bool | replace an existing output, once the fusion has succeeded (see [Existing outputs](advanced.md#existing-outputs)) |
| `temp_dir` | path | deprecated and ignored: level 0 is fused directly into the output |

These `to_zarr` options set the output layout, as for `zarrsmith convert`: `chunks` (in output axis order, `c, z, y, x` or `c, y, x`, after a leading `t` for several timepoints), `shards`, `shard_target_mb`, `shard_exclude_axes`, `zarr_format`, `ngff_version`, `compressor`, `compressor_level`, `drop_singleton` and `num_workers` (pyramid threads). See [Advanced writing options](advanced.md). Chunks and shards must be 1 along `t` and `c`. As with `zarrsmith convert`, a single fused channel is written without its channel axis unless `drop_singleton=False`.

```python
mosaic.fuse(
    "acq_cfos.ome.zarr",
    ds=(2, 4, 4),
    channels=["cFos-647"], channel_names=["cfos"], channel_colors=["magenta"],
    crop={"z": slice(100, 400), "y": slice(0, 1500)},
    levels=4, downscale_factor=(1, 2, 2),
    chunks=(1, 32, 512, 512), shards="auto", shard_target_mb=512, zarr_format=3,
    workers=4, num_workers=8,
)
```

Skipping tiles: `skip` lists tiles that are not read, for example tiles outside the sample or a failed stack. The output keeps the size and position it has with them, and their area stays 0 where no other tile covers it. Tiles are given as `Tile` objects or as ids: `"cFos-647/1-x00-y00"` (`channel/stack`, see `mosaic.tile_id(tile)`) for one tile, or `"1-x00-y00"` for that position in every channel.

```python
mosaic.fuse("acq_MIP.ome.zarr", projection="max", ds=(1, 8, 8), skip=["1-x00-y00", "cFos-647/2-x05-y03"])
```

Blend modes:

- **`sigmoid`** (default for images): a smooth transition across every overlap, so no seam is visible. Each voxel is a weighted mean of the tiles that cover it, with a weight that falls to 0 at the tile's border. Across an overlap of two tiles, the share of one tile follows a sigmoid: 0 at its border, 1/2 in the middle of the overlap, 1 at the other tile's border, whatever the overlap width. The tiles of each group are fused this way first; then, where two groups overlap (for example the left and right illumination sides), the image moves from one group to the other with the same sigmoid, centred where `midline` would cut. `sigmoid_steepness` sets how sharp the transition is: the share of a tile goes from 10% to 90% over the central 50% of the overlap for 2, 27% for the default 4 and 14% for 8.
- **`max`**: keeps the brighter value.
- **`sum`**: adds the values, so overlaps show up as brighter bands.
- **`midline`**: uses `max` within each tile group. Where two groups overlap (for example the left and right illumination sides), the image switches sharply from one group to the other at the middle of their overlap, along `midline_axis`. Each side is then shown where its light sheet is sharpest.
- **`none`** (default for labels): no blending. Every voxel is copied unchanged from exactly one tile: the one whose border is farthest from it, so two tiles of the same size meet in the middle of their overlap (on a tie the earlier tile wins). Values keep the tile dtype, and `ds` keeps one voxel per block instead of the mean, so no value is ever mixed or rounded. Groups and cameras switch sharply as with `midline`. Use it for label images, with `data_type="label"`.

Fusing labels: tiles of a segmentation whose label IDs already agree across tiles (for example after the labels of neighbouring tiles have been matched) are fused with `blend="none", data_type="label"`; tiles of label stores (see [OME-Zarr stores](#ome-zarr-stores-any-microscope)) are marked as labels, so both are then the defaults. The output is a label image, its pyramid levels sample voxels instead of averaging them, and no display window is written. Labels with any other blend are refused, since mixing IDs gives meaningless values.

```python
fuse_tiles(label_tiles, "labels.ome.zarr", blend="none", data_type="label", levels=4)
```

#### Renumbering label tiles

A segmentation run tile by tile numbers every tile from 1, so the same id means different objects in different tiles, and an object cut by a tile edge has a different id on each side. `RelabeledArray` gives the tiles one numbering as they are read: every non-zero id first gets the tile's `offset` added (e.g. `tile_index * step`, so the tiles never clash), then the ids listed in `mapping` are replaced (e.g. the objects a label matcher found to be the same across an edge):

```python
from zarrsmith.mosaic_manager import RelabeledArray, fuse_tiles, store_tiles

tiles = []
for index, store in enumerate(tile_stores, start=1):
    (tile,), _ = store_tiles(store)
    tile.data = RelabeledArray(tile.data, offset=index * 100_000, mapping={200_001: 100_002})
    tiles.append(tile)
fuse_tiles(tiles, "merged.ome.zarr", levels=4)  # label tiles: blend="none", data_type="label"
```

From the command line, give the offsets as a CSV (`store,offset`, one row per tile store) and the mapping as a JSON (`{"id": new_id}`):

```console
zarrsmith fuse-labels -i tiles/ -z merged.ome.zarr --label_offsets offsets.csv --label_mapping mapping.json -nl 4 -df 1 2 2
```

`zarrsmith fuse-labels` ([command line](cli.md#stitch-label-tiles)) fuses them as label data; `--infer_downscale_factors IMAGE --start_level K` makes the pyramid follow the segmented image. (`zarrsmith fuse` still takes both options, with a note.) The tiles are read from the folder whatever their stores say they hold (a segmentation written by another tool may not mark its stores as labels), unless `--data_type label` is given to read only label stores. Each tile is given only the mapping entries between its offset and the next larger one, the ids it can hold, so the ids of a tile must stay below the next tile's offset.

A **time-lapse** segmented tile by tile, in batches of timepoints, gives several stores per tile, each with a `t` axis. In Python, set each tile's `timepoint` (the store's first timepoint plus its `t` index) and the same `attrs["stack"]` for the stores of one tile, so they are matched as one position over time, and give each tile the mapping of its own timepoint: objects are merged across tile edges within a timepoint. From the command line: `t_min` (and `tile`) columns in the offsets CSV and `-lm T=JSON` per timepoint, see [Time-lapses](cli.md#time-lapses).

**Parallel jobs.** Any fusion, of image or label tiles, one timepoint or many, can be split over jobs: `fuse_tiles(..., allocate_only=True)` creates the output with every level and its metadata but no data; jobs given the same tiles and options then call `fuse_tiles(..., timepoints=..., write_regions=(k, n))`, each writing its share of the level-0 regions of its timepoints (`(1, 1)`: all of them) (whole write blocks, so no two jobs write the same file); `populate_pyramid` (`zarrsmith pyramid`) builds the levels and display windows once all are done; `fusion_status(out)` lists the timepoints and shares still missing. See [Parallel jobs](cli.md#parallel-jobs).

Fusion workers are separate processes, started with `forkserver` on Linux (`spawn` on macOS and Windows): they import their code afresh, so a Python script that fuses must protect its entry point with `if __name__ == "__main__":` (notebooks need nothing).

`plan_fusion(mosaic.tiles, ...)` takes the fusion arguments (`ds`, `projection`, `blend`, `channels`, `crop`, `skip`, `out_dtype`, `midline_axis`, `timepoints`, `reference_timepoint`) and returns the level-0 geometry without reading anything: `plan.summary()`, `plan.shape`, `plan.scale`, `plan.nbytes`.

## Transforms file

Every fusion first works out where each tile goes, then applies it. Those positions are written **before anything is fused**, to a JSON file next to the output: `fused.ome.zarr` → `fused.transforms.json`. The file lists every fused tile at every fused timepoint. It is the hand-off between computing the placement (the stage positions, or an image-based [camera registration](#registering-the-camera-views)) and applying it.

```python
mosaic.fuse("fused.ome.zarr", field="field0")                  # also writes fused.transforms.json

# compute only (no fusion), e.g. to inspect or edit the positions
from zarrsmith.mosaic_manager import plan_fusion, transforms_document, write_transforms
plan = plan_fusion(mosaic.field_tiles("field0"))
write_transforms("fused.transforms.json", transforms_document(plan, tile_id=mosaic.tile_id))

# apply: place the tiles with the file instead of the stage positions, then fuse
mosaic.apply_transforms("fused.transforms.json")
mosaic.fuse("fused_v2.ome.zarr", field="field0")
mosaic.reset_transforms()                                      # back to the stage positions
```

On the command line, `-tfo/--transforms_only` writes the file and stops, and `-tf/--transforms FILE` fuses with a file instead of the stage positions (it also takes the file's reference timepoint, unless `-rtp` is given).

Content (positions are `(z, y, x)` in `units`, in the frame of the tile origins, for Luxendo the stage frame):

| Key | Meaning |
|---|---|
| `format`, `version` | `"zarrsmith-fusion-transforms"`, `1` |
| `source`, `method` | the mosaic, and how the positions were obtained (`"stage"`) |
| `reference_timepoint`, `timepoints` | as in the fusion, see [Timepoints](#timepoints) |
| `blend_by` | `"camera"` (opposing views) or `"group"` |
| `output` | the fused grid: `origin` (position of voxel `[0, 0, 0]`), `voxel_size`, `shape`, `downsampling` |
| `tiles[]` | one entry per tile and timepoint: |
| &nbsp;&nbsp;`id`, `timepoint` | identify the tile (`mosaic.tile_id(tile)`, e.g. `DAPI/0-x00-y00/right`); `apply_transforms` matches on them |
| &nbsp;&nbsp;`channel`, `camera`, `group`, `stack`, `field`, `path`, `shape`, `voxel_size` | describe the tile |
| &nbsp;&nbsp;`flip` | `(z, y, x)` axes mirrored before placement |
| &nbsp;&nbsp;`translation` | position of voxel `[0, 0, 0]` of the flipped tile: **what `apply_transforms` reads**; edit it to move a tile |
| &nbsp;&nbsp;`stage_translation`, `method` | the position given by the reader, and how `translation` was obtained |
| &nbsp;&nbsp;`offset`, `placed_at` | output voxel where the tile starts and its position (with a reference timepoint, a tile at every timepoint is placed where its reference tile is) |
| &nbsp;&nbsp;`affine` | 4 × 4 matrix from a raw voxel index `(z, y, x, 1)` to its fused position, flips (and a registration's rotation) included |
| &nbsp;&nbsp;`registration` | tiles registered on the images ([camera registration](#registering-the-camera-views)): `matrix` (4 × 4, reference position → stage-placed tile) and, for a rotation, `grid` (`origin`, `voxel_size`, `shape`, `flip` of the grid the raw data is resampled on; `translation`, `shape` and `flip` are then those of the resampled tile, `source_shape` the raw one) |

Tiles that are not in the file keep their stage positions, and entries without a matching tile are ignored, with a warning. Since positions are rounded to output voxels when they are placed, a translation edit smaller than one output voxel (`ds` × voxel size) has no effect.

## Use cases

| Goal | Command line | Python |
|---|---|---|
| Stitch tiles (any microscope) | `zarrsmith fuse -i ACQ -z out.ome.zarr -rds 4 8 8` | `mosaic.fuse(out, ds=(4, 8, 8))` |
| Fuse the two MuVi cameras of one sample | `zarrsmith fuse -i ACQ -z s0.ome.zarr -fi field0 -rds 1 4 4` | `mosaic.fuse(out, field="field0", ds=(1, 4, 4))` |
| Fuse the two MuVi cameras, registered on the images | `... -fi field0 -rc -rch DAPI` | `mosaic.register_cameras(field="field0", reference_channel="DAPI")`, then `mosaic.fuse(...)` |
| One camera only | `... -fi field0 -cam left` | `mosaic.fuse(out, tiles=[t for t in mosaic.field_tiles("field0") if t.camera == "left"])` |
| Quick look (MIP, cameras merged by max) | `... -fi field0 -p max -rds 1 4 4` | `mosaic.fuse(out, field="field0", projection="max")` |
| Every sample of a MuVi experiment | one `--batch` row per field (`fields` column) | loop over `mosaic.fields` |
| Timelapse, one geometry for all | `... -rtp 0` | `reference_timepoint=0` |
| Timelapse, each timepoint at its own positions | `... -rtp all` | `reference_timepoint="all"` |
| Compute positions only, inspect or edit them | `... -tfo` | `write_transforms(..., transforms_document(plan))` |
| Fuse with edited (or, later, registered) positions | `... -tf s0.transforms.json` | `mosaic.apply_transforms(path)` then `fuse` |
| Split a long timelapse into runs on one grid | `... -tp 0 1 2 -rtp 0`, `... -tp 3 4 5 -rtp 0` | `timepoints=[...]`, same `reference_timepoint` |

The fused output stores a **display window** for every channel (OMERO `window` metadata): the 0.5th to 99.9th percentile of the fused values of all timepoints, ignoring blank areas. Viewers that read it (napari-ome-zarr, Fiji, the *Open result* option of the napari widget) show the result with a usable contrast instead of the whole 0 to 65535 range. Read it with `zarrsmith.mosaic_manager.display_windows(path)`.

## How fusion works

1. The output is created empty, with every pyramid level and its metadata, as [`zarrsmith allocate`](cli.md) does. Its geometry is the plan's (`plan_fusion`): the tile positions, flips and any camera registration or transforms file applied to the tiles.
2. **Level 0** is fused straight into it, one shard at a time (one or more whole chunks without shards), at every timepoint. Workers never write the same file, so no locks are needed. A shard is merged in pieces (256 × 256 output voxels in y/x for 3D, or more to cover whole source chunks, and 1024 × 1024 for projections, over the full z range), then written in one go. For each piece, only the tile voxels that fall inside it are read, downsampled and merged. Every full-resolution voxel is read once and level 0 is written once; a worker holds one shard (in the output dtype) plus the canvases of one piece.
3. The coarser levels are built in place from level 0 on disk, as [`zarrsmith pyramid`](cli.md) does, with `pyramid_method` (mean for images, nearest for labels by default).

An existing output (with `overwrite=True`) is fused next to it, in a hidden `.NAME.partial.zarr`, and replaces it only once the fusion has succeeded.

With `workers > 1`, shards are fused in **worker processes** when the tiles allow it (as Luxendo and Opera tiles do). h5py serialises reads within one process, so threads would not speed up reading HDF5 files. If worker processes cannot be started, fusion falls back to threads with a warning. If a worker process dies while fusing, most often killed for using more memory than the job may, the fusion stops with an error that says what to lower (`-rw`, the shard size, `--memory_fraction`) rather than redoing every region on threads; a pipeline retries the task, with more memory if it is set up to. One shard is one task, so an output that fits in a few shards is fused with little parallelism; that is why fusion targets shards of about 256 MB by default (`shard_target_mb`), smaller than the 512 MB of `zarrsmith convert`. Lower it further to split a small output into more tasks, or raise it for fewer files. Each worker holds its shard in memory (in the output dtype, plus its encoded copy while it is written), so memory is about `workers × 2 × shard size`: with the default 256 MB shards, 8 workers need about 4 GB. When that does not fit in half of the free memory, fewer workers are used, with a warning; smaller shards let more workers run. While fusing, the free memory is read again and no more regions run at once than fit, with the estimate corrected by the memory the workers are measured to use (the write engine every writer shares, see [Parallel writing](advanced.md#parallel-writing)).

Raw tiles usually have no pyramid, so every fusion reads the full-resolution data, whatever `ds` is. On a network drive the read speed sets the run time.

## Command line

`zarrsmith fuse` fuses one mosaic, or many from a CSV file with `--batch`. Every output option of `zarrsmith convert` is available with the same flags. See [Command line](cli.md#fuse-a-mosaic).

```console
zarrsmith fuse -i /path/to/2026-10-14_103957 -z acq_3D.ome.zarr -rds 4 8 8 -nl 3
zarrsmith fuse -i /path/to/2026-10-14_103957 -z acq_MIP.ome.zarr -rds 1 8 8 -p max -b midline
zarrsmith fuse -i /path/to/2026-10-14_103957 -z acq_field1_MIP.ome.zarr -rds 1 8 8 -p max -fi field1
zarrsmith fuse -i "/path/to/plate-Measurement 1" -z A3_MIP.ome.zarr -p max -fi A3_field1        # Opera
zarrsmith fuse -i "/path/to/plate-Measurement 1" -z A3_raw.ome.zarr -p max -fi A3_field1 -nff   # without flat-field
zarrsmith fuse -i /path/to/timelapse -z acq_t.ome.zarr -rds 4 8 8 -rtp 0                        # every timepoint, reference 0
zarrsmith fuse -i /path/to/timelapse -z part.ome.zarr -rds 4 8 8 -tp 10 11 12 -rtp 0            # some timepoints
zarrsmith fuse -i tile_scan.czi -z acq_t.ome.zarr -rds 1 2 2 -rtp all                            # own positions per timepoint
zarrsmith fuse -i /path/to/muvi_acq -z sample0.ome.zarr -fi field0 -rds 1 4 4                    # MuVi: both cameras
zarrsmith fuse -i /path/to/muvi_acq -z sample0_left.ome.zarr -fi field0 -cam left                # one camera
zarrsmith fuse -i /path/to/muvi_acq -z sample0.ome.zarr -fi field0 -tfo                          # transforms only
zarrsmith fuse -i /path/to/muvi_acq -z sample0.ome.zarr -fi field0 -tf sample0.transforms.json   # apply a file
```

The fields are listed when the mosaic is loaded. Without `-f/--fields` (or `-t/--tiles`) the first field is fused. Asking for tiles from several fields prints an error and nothing is fused; in a `--batch` run that row is not done, the other rows still run, and the rows that were not fused are listed at the end.

## Napari

![mosaic-demo](mosaic-demo.png)

`Plugins > ZarrSmith > Mosaic Fusion` opens a widget with three boxes:

1. **Mosaic loading**: choose the microscope and the acquisition folder (browse, or drag and drop it, or any file inside it, from the file explorer), then *Load tiles*. The microscope starts on `micro-reader`, which reads Zeiss, Harmony and Luxendo acquisitions as their own readers place them (see [Other formats](#other-formats-micro-reader)) and every other tiled format micro-reader reads; a folder of OME-Zarr stores needs `zarr` (the widget switches to it, then click *Load tiles* again). *Flat-field correction (Opera)* (on by default) corrects Opera tiles as Harmony does; other microscopes ignore it. This reads metadata only and adds a **tile map**: a `tile map` shapes layer with one rectangle per stack position, labelled with its stack id, all picked (green). Click a rectangle in the 2D view to unpick it (grey) or pick it again; dragging still pans. *Shift* + drag picks, and *Ctrl* + drag unpicks, every tile that lies even partially in the box shown while you drag (a temporary `tile map box` layer, removed on release) (*Shift* or *Ctrl* + click: one tile). A rectangle stands for that position in every channel and illumination side. Only picked tiles are shown and fused. When the mosaic has several [fields](#fields), each rectangle also shows its field, the log lists the stack positions of every field, and the *fields* selectors of *Show tiles* and *Fuse to OME-Zarr* start on the first field.
2. **Show tiles**: show the picked tiles of the selected channels, groups and fields as one layer per tile at its stage position, with one linked contrast per channel. A channel starts at the whole range of its data type, so nothing is read before the tiles appear: set the contrast of one tile and the others follow. Every displayed plane reads data from all shown tiles, so show only a few channels or groups at a time. Change the picks on the tile map and click *Show tiles in napari* again to update the view; the contrast you set is kept, and *Remove existing layers* keeps the tile map. A mosaic with several timepoints opens on the first timepoint, and the **T slider** at the bottom of the image scrolls through time, each tile at its stage position of that timepoint, rounded to a voxel, so a tile moves when its position changes. The tile map stays at the position of the first timepoint. Only the planes displayed at the current timepoint are read. A timepoint without that tile shows as blank.
3. **Fuse to OME-Zarr**: the main fusion options, with a live estimate of the output size. For a mosaic with several timepoints, *Timepoints* selects those to fuse (all by default) and *Reference timepoint* the one whose geometry they all use (the first by default), or `all` to place every timepoint at [its own positions](#own-positions-per-timepoint). Only the picked tiles of the selected field are fused, and the output fits them. Selecting several fields shows an error in the size estimate, and *Fuse to OME-Zarr* and *Append to batch CSV* then print an error and do nothing. With several fields, the default output name ends with the field, e.g. `<acquisition>_3D_ds4-8-8_field1.ome.zarr`. *Tiles to fuse* can be set to *visible layers only* or *selected layers only*: tiles whose layer is hidden (eye icon off) or not selected in the layer list are then left blank (the output keeps its size), and *Blank in all channels* also blanks that position in the other channels. Picked tiles that are not shown in napari are fused normally. The output path follows the parameters (for example `<acquisition>_3D_ds4-8-8.ome.zarr`) until you type your own; dropping a folder on the output field writes the result inside that folder. When fusion finishes, the result can be opened directly, on its first timepoint (the tile map is then hidden, since the result is not placed at the stage position).

   For a mosaic with several **cameras** (MuVi SPIM), *Show tiles* and *Fuse to OME-Zarr* get a *cameras* selector (all by default: the views are blended into one image), the log says how they are blended, and the tile map still has one rectangle per stack position. *Transforms (optional)* takes a `.transforms.json` (written by an earlier fusion, possibly edited): the tiles are then shown and fused at its positions, and clearing the field puts them back at the stage positions. *Only write transforms* writes `<output>.transforms.json` and fuses nothing. Every fusion writes that file before it starts. *Register cameras* (shown with several cameras) aligns the camera views on the images before fusing ([camera registration](#registering-the-camera-views)), with *Registration model* (rigid or translation) and *Registration channel* (the reference channel, measured and applied to every channel, or `all` to register every channel on its own; timepoints follow the *Reference timepoint*). It runs in the background with the fusion (about a minute per stack and channel measured); with *Only write transforms* it registers and writes the transforms, so the registered positions can be checked, or reused as *Transforms*, before fusing. The registration holds for that fusion only: the tiles go back to their stage positions (or the transforms file) afterwards, and *Append to batch CSV* writes the options to the `register_cameras`, `register_model` and `register_channel` columns.

4. **Batch CSV export**: *Append to batch CSV* adds the current settings, including the picked tiles (`tiles` column), the timepoints and the tiles left blank, as a row of a CSV file. The CSV field starts empty: *Choose file* opens a save dialog to pick a folder and type a name. A row whose output the CSV already has is added only if you say so in the question that pops up, under the next free name (`_1`, `_2`, ...). *Append each selected field* adds one row per field selected under *Fields*, each with its own output (the field is added to the automatic name, or to the path you typed), instead of selecting and appending the fields one at a time. Run the file later, for example on a workstation close to the data, with `zarrsmith fuse --batch mosaic_batch.csv`.

Loading and fusion run in the background, and their progress is shown in the log at the bottom.

## Adding a mosaic reader

A new tile format only needs a `MosaicManager` subclass that implements `_scan()`, returning one `Tile` per acquired tile; `visualize()`, `fuse()`, `zarrsmith fuse` and the napari widget then work unchanged. See [Adding a mosaic manager](contributing.md#adding-a-mosaic-manager) for the `Tile` fields, how to keep loading fast and fusion parallel, and where to register the reader.
