# Command line

The `zarrsmith` commands, grouped by the stage of a pipeline they belong to (`zarrsmith -h` lists them the same way):

| Stage | Command | Does |
|---|---|---|
| Check an OME-Zarr | `zarrsmith check` | can an OME-Zarr image be read as it is? Its layout, from the metadata only (pipelines use it to skip converting usable inputs) |
| Make an OME-Zarr | `zarrsmith convert` | convert a dataset to OME-Zarr, or every dataset listed in a CSV file with `--batch` |
| | `zarrsmith fuse` | fuse the raw tiles of a microscope mosaic into one OME-Zarr image, or every mosaic listed in a CSV file with `--batch` |
| Correct an OME-Zarr | `zarrsmith resample` | change the pixel size of an OME-Zarr image, or of every image listed in a CSV file with `--batch` |
| | `zarrsmith chromatic-shift` | measure and correct the Z chromatic shift between the channels of an OME-Zarr image, or of every image listed in a CSV file with `--batch` |
| Process an OME-Zarr in tiles | `zarrsmith plan-tiles` | cut one level of an image into overlapping tiles: a CSV of tile bounds and neighbours, for parallel jobs (with `--objects`, only where the objects are) |
| | `zarrsmith allocate` | create an empty OME-Zarr image from a template image, or from an explicit size, to fill tile by tile |
| | `zarrsmith fuse-labels` | stitch the label stores of a segmentation run tile by tile into one label image |
| | `zarrsmith pyramid` | build or rebuild the pyramid levels of an OME-Zarr image in place, from level 0 |
| Segment and measure | `zarrsmith project` | max (or sum, mean) projection along a spatial axis, on every pyramid level |
| | `zarrsmith object-mask` | where the objects are (all channels, a coarse level, per timepoint): a mask to tile a segmentation on |
| | `zarrsmith threshold` | label the objects of one channel: Otsu threshold and connected components |
| | `zarrsmith mask` | zero one channel outside the objects of a label image, and add it as a new channel |
| | `zarrsmith measure` | regionprops of every label against the channels of an image, to a CSV |
| | `zarrsmith filter-labels` | keep the labels whose measurements are within limits, renumbered 1..N |
| | `zarrsmith embed` | PCA + UMAP of features tables, each on its own or all of them in one space |
| Share an OME-Zarr | `zarrsmith plate` | arrange the fields fused from a plate (Opera) into one OME-Zarr plate, or one OME-Zarr well per store |
| | `zarrsmith zip` | pack an OME-Zarr into one zipped OME-Zarr file (`.ozx`, RFC-9) |
| | `zarrsmith bioimage-archive-zip` | pack an OME-Zarr into the `.ome.zarr.zip` the BioImage Archive asks submitters for |

`zarrsmith <command> -h` shows the options of a command, with examples and the batch CSV columns, and `zarrsmith <command> --help-all` every option. `zarrsmith --version` prints the installed version.

Every command lists its options in the same sections, in the same order, so an option reads the same wherever it appears:

| Section | Holds |
|---|---|
| Input and output | `-i`, `-z`, `--batch` |
| What to read | the reader and the part of the input: `-m`, `--scene_index`, `--subset`; for `fuse` the channels, groups, cameras, fields, tiles and timepoints |
| the command's own sections | e.g. *Fusion* and *Tile positions* for `fuse`, *Estimate* and *Corrected image* for `chromatic-shift`, *Tiles* for `plan-tiles` |
| Pyramid | `-nl`, `-df`, `-me`, and for `fuse`/`fuse-labels` `--infer_downscale_factors` |
| Storage layout | `-zf`, `-cs`, `-ms`, shards, compression, `-ds` |
| Channel metadata | `-cn`, `-cc` |
| Performance | `-nw`, `-mf`, `-rw` |
| Run | `-dr`, `-ow` |

`-h` leaves out the options most runs do not need (most of *Storage layout*, *Channel metadata*, *Performance*, and a few fine-tuning options) and says how many there are; they work all the same, and `--help-all` shows them. A short flag means the same option in every command.

Each command that writes an image runs either one dataset (`-i INPUT -z OUTPUT`) or a CSV file (`--batch FILE.csv`), never both (`chromatic-shift` can also run with `-i` alone, to only measure). In a batch file, one row is one run and the columns take the place of the options.

## Check an OME-Zarr

`check` says whether an OME-Zarr image can be read as it is, and describes it, from its metadata only: it never reads the pixels, so it takes seconds whatever the image's size, local or remote. Pipelines use it to skip converting inputs that are already usable.

```console
zarrsmith check -i image.ome.zarr
zarrsmith check -i image.ome.zarr -lv 0 1 -ch DAPI 2 -ts "y=512;x=512" -r check.json
```

| Option | Does | Default |
|---|---|---|
| `-i`, `--input_path` | the OME-Zarr image, local or remote | required |
| `-r`, `--report` | save the verdict, its reasons, the warnings and the layout as JSON | not saved |
| `-lv`, `--level` | resolution levels that will be read: one the image does not have is refused; the chunks are checked at the first | 0 |
| `-ch`, `--channels` | channels that will be read, by index or name (a number is always an index): one the image does not have is refused | none checked |
| `-ts`, `--tile_size` | size of the tiles that will read it, in voxels, one value or per axis (`"y=512;x=512"`): larger y/x chunks are a warning | chunks over 2048 voxels are |

The verdict is printed and is also the exit status:

| Verdict | Status | Means |
|---|---|---|
| `use` | 0 | ZarrSmith reads it as it is. Warnings (e.g. chunks larger than the tiles, slower to read) are printed but do not change it |
| `convert` | 3 | not an OME-Zarr image ZarrSmith reads: not a Zarr store, no OME-NGFF multiscales metadata, or metadata it cannot read. `zarrsmith convert` writes a copy it reads |
| `refuse` | 4 | converting would not help: a plate, well or bioformats2raw root instead of an image (it names an image inside to give instead), a label image, or a level or channel the image does not have |

Any other status is an error of the command itself. The report holds the verdict, the reasons, the warnings and the layout: OME-Zarr and Zarr versions, axes, number of levels, the shape and chunks of every level, shards, data type, `intensity` or `label`, and channel names. From Python: `zarrsmith.utils.check.check_image(path, levels=..., channels=..., tile_size=...)`.

## Convert a dataset

```console
zarrsmith convert -i INPUT_PATH -m MICROSCOPE -z OUTPUT_ZARR
zarrsmith convert --batch datasets.csv
```

`-m` is one of `luxendo`, `opera`, `viventis`, `zeiss`, `evident`, `zarr`, `zarrv04`, `scape`; leave it out to detect it from the input path. The options (`-h` shows the common ones, `--help-all` all of them):

| Flag | Meaning | Default |
|---|---|---|
| `-cs`, `--chunk_size` | chunk size, one value per axis of the dataset | chosen from `-ms` |
| `-ms`, `--max_size` | max chunk size in MB, uncompressed (ignored with `-cs`). A chunk is what a reader fetches: t and c are 1, and the chunk is about cubic in micrometers, from the voxel size, with at most 32 z planes so that viewing one plane reads at most 32 (32 × 256 × 256 for uint16; 16 × 256 × 512 when the z step is 16 times the pixel size). A voxel size the file does not record counts as unknown: the chunk is then cubic in voxels, up to 32 planes; the shards group them into files of at most 512 MB | about 4 |
| `-si`, `--scene_index` | scene of a `.czi` or `.vsi` file | the first scene |
| `-cn`, `--channel_names` / `-cc`, `--channel_colors` | names and colours (hex or matplotlib names) of the channels | those of the input |
| `-zf`, `--zarr_format` | 2 (NGFF 0.4) or 3 (NGFF 0.5) | 3 |
| `-df`, `--downscale_factor` | pyramid factor: one value, or `Z Y X`. Each level averages blocks of the level above (intensity data) or keeps one pixel per block (labels), as `zarrsmith pyramid` does | 2 on every spatial axis |
| `-nl`, `--num_levels` | number of pyramid levels | until no spatial axis of the coarsest level is over 2048 pixels |
| `-me`, `--method` | downsampling of the pyramid levels: `mean`, `nearest` or `mode` (`mean` is refused for labels); batch column `method` | `mean` for intensity data, `nearest` for labels |
| `-s`, `--subset` | crop or select before writing, e.g. `"y=10:100:2;x=20:80;c=0,2"`; channels also by name, `"c=DAPI,GFP"` (a number is always an index) | everything |
| `-sh`, `--shards` / `-stm`, `--shard_target_mb` / `-sea`, `--shard_exclude_axes` | sharding (see [Advanced writing options](advanced.md)) | `auto`, 512 MB (256 MB for `fuse`), `t c` |
| `-cp`, `--compressor` | `blosc`, `gzip` (zarr v2 only) or `none`; see [Compression](advanced.md#compression) | `blosc` |
| `-cpl`, `--compressor_level` | compression level, 0 to 9 | 1 |
| `-ds`, `--drop_singleton` | drop size-1 `t`/`c`/`z` axes | true |
| `-nw`, `--num_workers` | write threads | half the cores, at most 8 |
| `-mf`, `--memory_fraction` | share of the free memory (within a Slurm job's `--mem`, or `ZARRSMITH_MEMORY_LIMIT`) the writes in flight may use, from 0 to 1 | 0.5, or `ZARRSMITH_MEMORY_FRACTION` |
| `-ow`, `--overwrite` | replace an existing output (see [Existing outputs](advanced.md#existing-outputs)) | off |
| `-dr`, `--dry_run` | print the output (axes, size, voxel), its chunks and shards (size and count) and the pyramid levels, the recap the napari converter shows, and stop: nothing is written. With `--batch`, for every row. Also for `fuse`, with the fusion workers (camera registration is skipped) | off |

The batch CSV has the columns `input`, `microscope`, `output`, plus any of `chunk_size`, `max_size(MB)`, `scene_index`, `zarr_format`, `downscale_factor`, `subset`, `channel_colors`, `channel_names`, `num_levels`, `shards`, `shard_target_mb`, `shard_exclude_axes`, `compressor`, `compressor_level`, `drop_singleton`, `num_workers`, `overwrite`. The napari converter writes such rows with *Append to batch CSV*.

An existing non-empty output is refused unless `--overwrite` is given, and only a Zarr store is ever replaced. With `--batch`, overwriting is set per row in the `overwrite` column (`--overwrite` is not accepted); a row whose output is in the way is skipped with a warning, the other rows still run, and the skipped rows are listed at the end. This also applies to `fuse`, `chromatic-shift` and `resample`.

## Fuse a mosaic

`fuse` fuses the raw tiles of a mosaic (see [Mosaics](mosaic.md)) into one OME-Zarr image. Label tiles of a segmentation run tile by tile are stitched with [`fuse-labels`](#stitch-label-tiles) instead:

```console
# 3D, downsampled 4 (z) x 8 (y) x 8 (x), smooth (sigmoid) transitions between tiles and illumination sides
zarrsmith fuse -i /path/to/2026-10-14_103957 -z acq_3D.ome.zarr -rds 4 8 8 -nl 3

# 2D maximum projection, downsampled 8 x 8 in y/x, sharp cut between illumination sides
zarrsmith fuse -i /path/to/2026-10-14_103957 -z acq_MIP.ome.zarr -rds 1 8 8 -p max -b midline

# where are the tiles? (overlaps are brighter)
zarrsmith fuse -i /path/to/2026-10-14_103957 -z acq_tiles.ome.zarr -rds 1 8 8 -p max -b sum

# many mosaics from a CSV file
zarrsmith fuse --batch mosaics.csv
```

The fusion options:

| Flag | Meaning | Default |
|---|---|---|
| `-m`, `--microscope` | `luxendo`, `opera`, `zeiss`, `zarr` (a folder of OME-Zarr stores placed at their NGFF translation) | auto-detected for raw Luxendo acquisitions, Opera Harmony exports (`Images/Index.xml`), Zeiss `.czi` files and folders of OME-Zarr stores |
| `-rds`, `--downsample` | downsampling while reading (block mean): one value or `Z Y X` | 1 (full resolution) |
| `-p`, `--projection` | `none` (3D), `max` or `sum` | `none` |
| `-b`, `--blend` | `sigmoid`, `max`, `sum`, `midline` or `none` (no blending, for labels; see [Fusion options](mosaic.md#fusion-options)) | `sigmoid` |
| `-ss`, `--sigmoid_steepness` | steepness of the `sigmoid` transition, higher is sharper | 4 |
| `-ch`, `--channels` / `-gr`, `--groups` | tile channels and groups (e.g. `L R`) to fuse. Quote a name with spaces: `-ch "Alexa 488"` on the command line, `"Alexa 488" Brightfield` in a `--batch` CSV cell (double quotes: Excel drops a leading `'` when it saves) | all |
| `-cam`, `--cameras` | cameras to fuse (MuVi SPIM: `left right`); several are blended into one image, see [MuVi SPIM](mosaic.md#muvi-spim-two-opposing-cameras) | all |
| `-fi`, `--fields` | the field to fuse (groups of touching tiles, `field0`, `field1`, ... listed when the mosaic is loaded). Tiles from several fields are not fused: an error is printed (see [Fields](mosaic.md#fields)) | the first field, unless `-tl` is given |
| `-tl`, `--tiles` | only fuse these tiles, and fit the output to them: stacks such as `1-x00-y00` (every channel), or `channel/stack` ids | all |
| `-st`, `--skip_tiles` | tiles to leave blank (the output keeps its size): `channel/stack` ids such as `cFos-647/1-x00-y00`, or a stack such as `1-x00-y00` for every channel | none |
| `-tp`, `--timepoints` | timepoints to fuse; more than one gives an output with a `t` axis, see [Timepoints](mosaic.md#timepoints) | all |
| `-rtp`, `--reference_timepoint` | timepoint whose tiles set the geometry of every timepoint, or `all` to place every timepoint at [its own positions](mosaic.md#own-positions-per-timepoint) | the first timepoint |
| `-nff`, `--no_flatfield` | Opera: do not apply Harmony's flat-field correction (see [Opera](mosaic.md#opera-harmony-exports)) | off (the correction is applied) |
| `-ma`, `--midline_axis` | axis along which `sigmoid`/`midline` separate the tile groups (or cameras): `x`, `y` or `z` | `z` for several cameras in 3D, `x` otherwise |
| `-tf`, `--transforms` | a [transforms file](mosaic.md#transforms-file) giving the tile positions to use instead of the stage positions | the stage positions |
| `-tfo`, `--transforms_only` | only write `<output>.transforms.json` (every fusion writes it first), fuse nothing | off |
| `-rc`, `--register_cameras` | MuVi SPIM: register the right camera view onto the left one on the images, at the camera handover (z centre of the stack), instead of the stage position alone; see [mosaic.md](mosaic.md#registering-the-camera-views) | off |
| `-rm`, `--register_model` | `rigid` (translation and rotation; the right view is resampled) or `translation` (only moved) | `rigid` |
| `-rch`, `--register_channel` | reference channel of `--register_cameras` (e.g. a nuclear stain): the transform is measured on it and applied to every channel; `all` registers every channel on its own images. Timepoints follow `-rtp`: measured at the reference timepoint and applied to all, or at every timepoint with `-rtp all` | the first channel |
| `-dt`, `--dtype` | output dtype | the input dtype (`float32` with `-b sum`) |
| `-dty`, `--data_type` | `intensity` or `label` (a label image; needs `-b none`, the default for labels, and an integer dtype). For a folder of OME-Zarr stores it also picks which stores are read | `label` when every tile is label data (a folder of label stores), else `intensity` |
| `-idf`, `--infer_downscale_factors` / `-sl`, `--start_level` | make the pyramid follow another OME-Zarr image from a level on: its number of levels below that level and its factor (see [Stitch label tiles](#stitch-label-tiles)); `-nl`/`-df` override it | the convert defaults |
| `-rw`, `--read_workers` | regions fused in parallel processes; 0 chooses from the cores (half of them, at most 16), the number of regions and the free memory, as the napari widget does. Not to be confused with `-nw` (write threads) | 0 |
| `-td`, `--temp_dir` | deprecated and ignored: level 0 is fused directly into the output | |
| `-ow`, `--overwrite` | replace an existing output, once the fusion has succeeded | off |

Every output option of `convert` is available too, applied to the fused output, with the same defaults. Two read differently for a mosaic: `-cs` is given in `C Z Y X` order (`C Y X` for projections, after `T` for several timepoints), and `-s/--subset` crops the fused output (`z`/`y`/`x` in output voxels, after `-rds`) and selects channels (`c`), e.g. `"z=0:100;y=200:900;c=1"`; timepoints are chosen with `-tp`. `-si` loads one scene of a Zeiss mosaic (default: every scene, one field each), ignored for the others.

The batch CSV has the columns `input`, `microscope`, `output`, plus any of the output columns of `convert --batch` and of the fusion columns `downsample`, `projection`, `blend`, `sigmoid_steepness`, `channels`, `groups`, `cameras`, `fields`, `tiles`, `skip_tiles`, `timepoints`, `reference_timepoint`, `midline_axis`, `out_dtype`, `read_workers`, `temp_dir`, `transforms`, `transforms_only`, `register_cameras`, `register_model`, `register_channel`, `overwrite`. Leave a cell empty for the default; lists are space separated. (`label_offsets` and `label_mapping` columns still work; `fuse-labels` is the command for label tiles.) A row asking for tiles from several fields is not fused; the other rows still run, and the rows that were not fused are listed at the end. The napari *Mosaic Fusion* widget writes such rows with *Append to batch CSV*.

```text
input,microscope,output,downsample,projection,blend,num_levels,shards
/path/to/acquisition_1,luxendo,/path/to/acq1_3D.ome.zarr,4 8 8,none,sigmoid,3,auto
/path/to/acquisition_1,luxendo,/path/to/acq1_MIP.ome.zarr,1 8 8,max,midline,,none
```

### Parallel jobs

A large output, or a long time-lapse, can be fused by several jobs at once, for example a cluster job array. `fuse` and `fuse-labels` do it in three steps, each given the same input and options; only `-tp` and `--write_regions` differ between the jobs:

```console
# 1. the output, with every pyramid level and its metadata, empty
zarrsmith fuse -i /path/to/acquisition -z out.ome.zarr -rds 2 4 4 --allocate_only

# 2. one job per share of the level-0 regions (here job K of 8), and/or per set of timepoints (-tp)
zarrsmith fuse -i /path/to/acquisition -z out.ome.zarr -rds 2 4 4 --write_regions K/8

# 3. once every job is done: the coarser levels and the display windows
zarrsmith pyramid -z out.ome.zarr
```

| Option | Does | Default |
|---|---|---|
| `-ao`, `--allocate_only` | create the output, with every pyramid level and its metadata, and the transforms file; write no data | off |
| `-wr`, `--write_regions` | fuse into the output of `--allocate_only` instead of creating it: write share `K/N` of its level-0 regions (`K` from 1 to `N`, e.g. `${SLURM_ARRAY_TASK_ID}/8` in a job array) for `-tp` (any of the output's timepoints), nothing else. Without `K/N` it writes every region, for jobs split by timepoint only | off: create the output |

Level 0 is cut into regions of whole write blocks (shards, or chunks without shards), the same in every job, so jobs never write the same file; shares `1/N` ... `N/N` have no region in common and together cover the timepoints they are given. The output records what it was allocated for (grid, voxel size, origin, dtype, data type, blending, downsampling and region size) and the timepoints it holds: a job with other tiles or options is refused before it writes anything. `zarrsmith pyramid` then builds the allocated levels with the recorded downsampling method and sets the display windows from the coarsest level. The result is the image a single `fuse` writes, except that its display windows are estimated from the coarsest level rather than from the fused values.

Shares hold about the same work, not the same number of regions: a region's work is estimated as its volume times the number of tiles that overlap it, so the jobs take about as long. Every job leaves a small record next to the output when it finishes (`out.ome.zarr` -> `out.write_regions/`). `zarrsmith pyramid` reads them first: while a timepoint or share is missing it warns, listing them, builds the pyramid from the incomplete level 0, records the missing parts in its [provenance](#provenance) step and keeps the records, so a failed job is never hidden. Rerun only the jobs it lists, then build the pyramid again. Once every job is recorded, the pyramid removes the records (and the allocation), which were needed only until then. A new `--allocate_only` clears the records. [`examples/nextflow_parallel_fuse`](https://github.com/embl-mif/zarrsmith/tree/main/examples/nextflow_parallel_fuse) runs the three steps with Nextflow.

## Change the pixel size

`resample` writes a copy of an OME-Zarr image with a new pixel size, and rescales the data accordingly. Other formats go through `convert` first:

```bash
zarrsmith resample -i INPUT_ZARR -z OUTPUT_ZARR -ps 1              # the same size on every spatial axis
zarrsmith resample -i INPUT_ZARR -z OUTPUT_ZARR -ps 1 0.5 0.5      # Z Y X
zarrsmith resample --batch images.csv
```

The output has the compression and number of pyramid levels of the input. Its chunks and shards start from those of the input and are adjusted to divide each new level evenly, so they are never larger than the input's and store almost no padding. Image groups and labels are resampled too, unless `-ig false` or `-il false` is given. Images use linear interpolation, with anti-aliasing on the axes that shrink; labels use nearest neighbour.

| Option | Does | Default |
|---|---|---|
| `-ps`, `--pixel_size` | the new pixel size in the units of the dataset: one value, or three in `Z Y X` order | none, required |
| `-f`, `--fast` | read images from the coarsest pyramid level still fine enough, instead of level 0 | off (level 0) |
| `-ig`, `--include_groups` / `-il`, `--include_labels` | also resample image groups and labels (`true` or `false`) | true |
| `-nw`, `--num_workers` | number of write threads | half the cores, at most 8, fewer if memory requires it |
| `-mf`, `--memory_fraction` | share of the free memory (within a Slurm job's `--mem`, or `ZARRSMITH_MEMORY_LIMIT`) the writes in flight may use, from 0 to 1 | 0.5, or `ZARRSMITH_MEMORY_FRACTION` |
| `-ow`, `--overwrite` | replace an existing output | off |

`--fast` reads much less data when shrinking, but the input's pyramid levels may have been built by skipping pixels, so the result keeps their aliasing. Leave it out for data you will measure. Labels always read the coarsest suitable level, because they have no intensities to average.

Level 0 is resampled in slabs of whole output blocks (shards, or chunks without shards), each slab as large as the free memory allows (within the job's limit under Slurm). A slab reads only the input under it, plus the overlap the interpolation needs, so every input chunk is read once except at slab borders. Memory use therefore depends on the free memory rather than on the number of timepoints or the size of the volume. With little memory the slabs shrink down to single blocks, and very large shards run on fewer threads. The coarser levels are then built from level 0, with the factors between the input's levels and the image's downsampling method (`mean` for images, `nearest` for labels), as `zarrsmith pyramid` builds them.

The batch CSV has the columns `input`, `output`, `pixel_size`, plus any of `fast`, `include_groups`, `include_labels`, `overwrite`, `num_workers`.

## Correct the chromatic shift

`chromatic-shift` measures the Z offset between the channels of an OME-Zarr image on the sample itself and writes a corrected copy with the same chunks, shards, compression and metadata as the input (see [Chromatic shift correction](chromatic-shift.md)):

```console
# measure, save the report and write the corrected image
zarrsmith chromatic-shift -i brain.ome.zarr -z brain_csc.ome.zarr -r shift.json

# only measure
zarrsmith chromatic-shift -i brain.ome.zarr -r shift.json

# apply known shifts (one per channel), or the shifts of an earlier report
zarrsmith chromatic-shift -i brain.ome.zarr -z brain_csc.ome.zarr -sf 0 104.4
zarrsmith chromatic-shift -i other.ome.zarr -z other_csc.ome.zarr -sf shift.json

# many images from a CSV file
zarrsmith chromatic-shift --batch images.csv
```

| Flag | Meaning | Default |
|---|---|---|
| `-i`, `--input_path` | input OME-Zarr image | none, required (or `--batch`) |
| `-z`, `--zarr_path` | corrected OME-Zarr image | none: only measure |
| `-r`, `--report` | save the estimate report (JSON) | no report |
| `-sf`, `--shifts` | skip the estimate: one shift per channel in the Z unit, or a JSON report | none: the shift is measured |
| `-ref`, `--reference_channel` | reference channel, as an index or a name | 0 |
| `-tp`, `--timepoints` | timepoint the shift is measured on, an index along the `t` axis; every timepoint gets the same shift | 0 |
| `-mxs`, `--max_shift` | largest shift searched, in the Z unit | 10% of the stack depth |
| `-cl`, `--coarse_level` | pyramid level of the coarse estimate | the coarsest level with at least 16 Z planes and 32 pixels in Y and X |
| `-rl`, `--refine_level` | pyramid level of the refinement crops; `none` skips refinement | 0 |
| `-nr`, `--n_regions` | number of refinement crops | 32 |
| `-cy`, `--crop_yx` | crop width in Y and X, in pixels | 64 |
| `-mzn`, `--min_z_normal` | how flat a surface must be to count as Z-facing (1 = flat) | 0.7 |
| `-mc`, `--min_correlation` | crops with a lower correlation peak are left out | 0.2 |
| `-th`, `--threshold` | sample mask threshold on the 0–1 rescaled coarse image | Otsu |
| `-fw`, `--fail_on_warning` | exit with an error, writing only the report, when the estimate has warnings | off |
| `-e`, `--extent` | `union`, `same` or `intersection` | `union` |
| `-o`, `--order` | `1` (linear) or `0` (whole planes, values untouched) | 1 |
| `-ig`, `-il` | also write image subgroups / labels (`true` or `false`) | true |
| `-ow`, `--overwrite` | replace an existing output and report | off |
| `-nw`, `--num_workers` | write threads | half the cores, at most 8 |
| `-mf`, `--memory_fraction` | share of the free memory (within a Slurm job's `--mem`, or `ZARRSMITH_MEMORY_LIMIT`) the writes in flight may use, from 0 to 1 | 0.5, or `ZARRSMITH_MEMORY_FRACTION` |

In a pipeline (e.g. a Nextflow process), use `-r` to keep the report next to the output and `--fail_on_warning` so that a doubtful estimate (search limit reached, no usable crop) fails the step instead of producing a wrongly corrected image.

The batch CSV has the columns `input`, `output` (empty: only measure), plus any of `report`, `shifts`, `reference_channel`, `timepoint`, `max_shift`, `coarse_level`, `refine_level`, `n_regions`, `crop_yx`, `min_z_normal`, `min_correlation`, `threshold`, `extent`, `order`, `include_groups`, `include_labels`, `overwrite`, `num_workers`, `fail_on_warning`. Leave a cell empty for the default; shifts are space separated.

```text
input,output,report,reference_channel,max_shift
/path/to/a.ome.zarr,/path/to/a_csc.ome.zarr,/path/to/a_csc.json,cFos-647,150
/path/to/b.ome.zarr,,/path/to/b_shift.json,0,
```

## Plan tiles

`plan-tiles` cuts one level of an OME-Zarr image into overlapping tiles for parallel jobs (e.g. a segmentation on a GPU) and writes them to a CSV, one row per tile:

```console
# 512-voxel tiles along every axis, overlapping by 32, each job reading 16 more voxels around its tile
zarrsmith plan-tiles -i image.ome.zarr -oc tiles.csv -ts 512 -ov 32 -ha 16

# tiles of level 1, only cut in y and x
zarrsmith plan-tiles -i image.ome.zarr -oc tiles.csv -ts "y=1024;x=1024" -ov 32 -lv 1

# as large as fit a memory budget: at most 300 M voxels read per tile, halo included
zarrsmith plan-tiles -i image.ome.zarr -oc tiles.csv -mtv 300000000 -ov 16 -ha 20
```

| Option | Does | Default |
|---|---|---|
| `-i`, `--input_path` / `-oc`, `--output_csv` | the image, and the tiles CSV | none, required |
| `-id`, `--source_id` | `source_dataset_id` of the rows; `dataset_id` is `<id>__<tile_id>` | the store name without `.ome.zarr` |
| `-lv`, `--level` | pyramid level to tile; the bounds are in its voxels | 0 |
| `-ts`, `--tile_size` | one value for every spatial axis, or per axis, e.g. `"y=1024;x=1024"` | an axis is left whole |
| `-ov`, `--overlap` / `-ha`, `--halo` | overlap between neighbouring tiles, and the context a job reads around its tile (one value, or per axis) | 0 |
| `-mtv`, `--max_tile_voxels` | most voxels one tile may read, halo included: axes without a tile size are cut to fit it, choosing the tile counts with the least cut area | no limit |
| `-rs`, `--resize` | linear factor by which the job enlarges each tile (e.g. `30 / diameter` for Cellpose): the budget is checked on `voxels * resize ** ndim` | 1 |
| `-roi`, `--roi` | part of the level to tile, e.g. `"z=0:40;y=100:900"` | the whole level |
| `-pu`, `--physical` | sizes, overlap, halo and ROI in physical units (the NGFF translation is the centre of the first voxel) | voxels of `--level` |
| `--objects` | tile only where the objects are: `auto` finds them (as [`object-mask`](#find-the-objects) with its defaults), or give a mask: one written by `object-mask`, or [made with another tool](#a-mask-made-with-another-tool) | everything is tiled |
| `--per_object` | with `--objects`: tile each object in its own box | one box around all objects |
| `--object_margin` | with a `--objects` mask: voxels of the level it is read at by which it is widened | 1 (0 for a mask from `object-mask`, already widened) |
| `-dr`, `--dry_run` | print the plan, write nothing | off |

A last tile smaller than the halo (at least 2 voxels) is merged into the one before it. Tiles are numbered from 1, `x` fastest, then `y`, then `z`. The CSV has the columns `dataset_id`, `source_dataset_id`, `tile_id`, `tile_index`, `input_uri`, `x_min` ... `z_max` (half-open), `resolution_level`, `tile_overlap_<ax>` and `tile_size_<ax>` (the planned values: an axis left whole reports its ROI length and overlap 0), and the forward neighbours of each tile, `right_*` (next along `x`), `bottom_*` (along `y`) and `behind_*` (along `z`), as `dataset_id` and `tile_index`, blank at the end of an axis, so each pair of touching tiles is listed once.

### Tile only where the objects are

In a screen most of a field is often empty background, and a segmentation run on every tile spends most of its GPU time there. With `--objects`, the tiled region is cut down to the box around the objects (of every timepoint), and the tiles whose core holds no objects are left out:

```console
zarrsmith object-mask -i field.ome.zarr -z field_objects.ome.zarr      # look at it in napari, then
zarrsmith plan-tiles -i field.ome.zarr -oc tiles.csv -ts 1024 -ov 32 --objects field_objects.ome.zarr
zarrsmith plan-tiles -i field.ome.zarr -oc tiles.csv -ts 1024 -ov 32 --objects auto   # in one step
```

The tiles keep their number in the grid (`tile_index`), so the label offsets of `fuse-labels` stay apart; a neighbour left out is blank in `right_*`, `bottom_*` and `behind_*`, and the fused labels are 0 where no tile ran. The column `object_timepoints` lists the timepoints with objects of each tile (space separated; blank without `--objects` or a `t` axis), so the timepoints of a time-lapse without objects can be skipped too. An image without any objects gives a CSV without rows. The mask is made on a coarse level and widened by a voxel of it, so an object finer than that level may be missed: check the mask in napari (`Plugins > ZarrSmith > Object Mask`) on a few images first.

#### A mask made with another tool

A mask of the objects detected with any tool works as `--objects`, e.g. large objects found first, whose cells are segmented next; every non-zero voxel is an object. It may be:

- **a label OME-Zarr** (local or remote), read at its coarsest level with at least 128 voxels along y and x. It must cover the image: the physical extent of its level 0 (from the NGFF scales and translations) must match the image's within a voxel, otherwise it is refused (a mask of another image, or of a crop of it, would put the tiles in the wrong place). Convert a mask from another format with `zarrsmith convert`, giving it the image's voxel size;
- **a TIFF** (`.tif`, `.tiff`) of the whole image, with its spatial axes (and its `t` axis first, when it has one), at any size: read whole, so keep it small.

It is widened by `--object_margin` voxels of the level read (default 1), so what lies at the edge of an object stays inside the tiles. Its label ids are kept:

```console
# each object in its own box: the background between objects is not tiled either
zarrsmith plan-tiles -i well.ome.zarr -oc tiles.csv -ts 1024 -ov 32 --objects objects.ome.zarr --per_object
```

For one tile per object (e.g. many objects spread over a well), give the GPU budget instead of a tile size: each box stays one tile, the size of the object, and only an object too large for the budget is cut:

```console
zarrsmith plan-tiles -i well.ome.zarr -oc tiles.csv -mtv 300000000 -ov 32 --objects objects.ome.zarr --per_object
```

With `--per_object`, each object is tiled on its own in the box around it, and objects whose boxes come closer than the overlap are tiled together (so no two boxes overlap, and the cells between them are not cut). The tiles are numbered on from one box to the next (`tile_index` stays unique); neighbours are listed within a box only, and `object_ids` names the objects (the label ids of the mask, or the connected components of a mask found with `auto`) of each tile, to link what is segmented there back to the object it lies in.

From Python, `ObjectMask.region(bounds, shape)` gives the mask of a tile at the voxels of its level, e.g. to set a tile to 0 outside the objects before segmenting it, or to drop the labels found outside them.

## Create an empty image and build its pyramid

`allocate` and `pyramid` split writing an image into three steps, for pipelines where several jobs write tiles of the same output (e.g. a pixel classifier writing probabilities):

```bash
# 1. an empty image with the geometry and pyramid levels of raw.ome.zarr, float32, 3 channels
zarrsmith allocate -t raw.ome.zarr -z prob.ome.zarr --dtype float32 --num_channels 3

# 2. jobs write tiles of level 0, e.g. with ZarrManager(..., mode="r+").write_image_region(tile, ..., aligned=True, update_pyramid=False)

# 3. fill the other levels from level 0 on disk (same levels and factors as raw.ome.zarr)
zarrsmith pyramid -z prob.ome.zarr
```

From a template, the output keeps its axes, level-0 size, dtype, pixel size, units, origin (`translation`), channels, chunks, shards, pyramid levels and zarr format, unless an option changes them. `--start_level 1` makes level 1 of the template the output's level 0 (e.g. to segment at a coarser resolution); `--crop` is then in level-1 pixels. Without a template, `--axes`, `--size` and optionally `--scale`, `--units` and `--time_increment` describe it:

```bash
zarrsmith allocate -z new.ome.zarr --axes tczyx --size 5 2 100 2048 2048 --scale 2 0.5 0.5
```

| Option | Does | Default |
|---|---|---|
| `-t`, `--template` | OME-Zarr image whose root image gives the geometry | none |
| `-z`, `--zarr_path` | the new store | none, required |
| `-dt`, `--dtype` / `-dty`, `--data_type` | dtype, and `intensity` or `label`; a label output drops the template's channel axis unless channels are given | the template's |
| `-cn`, `--channel_names` / `-nc`, `--num_channels` / `-cc`, `--channel_colors` | the channels of the output (adds a `c` axis if needed) | the template's |
| `-cr`, `--crop` | the part of the template to keep, e.g. `"t=0:10;y=512:1536"`; it moves the origin, so the output gets a translation | the whole template |
| `-cs`, `--chunk_size` / `-sh`, `--shards` | level-0 chunks and shards, one value per output axis (`--shards auto` or `none` also work) | the template's; `auto` shards without a template |
| `-sl`, `--start_level` | level of the template (index or path) that becomes the output's level 0; `--crop` is in its pixels | 0 |
| `-nl`, `--num_levels` / `-df`, `--downscale_factor` | levels to create, and the factor between them | the template's levels from `--start_level` on; 1 level without a template |
| `-tr`, `--translation` | without a value: keep the template's origin (moved by `--crop`); with one value per spatial axis: the level-0 origin. An all-zero origin is not written, which NGFF reads the same way | written when the template has one, the crop moves the origin, or the coarser levels are averaged (intensity data with more than one level), from an origin of 0 when the template has none |
| `-zf`, `--zarr_format` | 2 (NGFF 0.4) or 3 (NGFF 0.5) | the template's, else 3 |
| `-at`, `--attrs` | custom group attributes, as JSON or a `.json` file, e.g. `'{"t_range": [0, 10]}'` | none |
| `-cp`, `--compressor` / `-cpl`, `--compressor_level` | codec | blosc, level 1 |
| `-ow`, `--overwrite` | replace an existing output | off |
| `--track_writes [T ...]` | the image will be written by parallel jobs that record what they write; `pyramid` waits for all of it (see [Writing from parallel jobs](#writing-from-parallel-jobs)). Without a value: every timepoint | off |

Zarr v2 has no shards: an explicit `--shards` shape is refused, `--shards auto` is dropped with a warning, and a v3 template's shards are not carried over. Parallel jobs must write tiles that start and end on the shard grid (the chunk grid on zarr v2 or without shards), so no two jobs write the same file; `aligned=True` raises an error for any other tile.

`pyramid` creates or replaces the levels after `--start_level` (default 0) of the root image (or of `--group labels/nuclei`, or of every image with `--group all`). The start level and the levels above it are kept as they are. Each new level is computed from the level above it, one task per output shard (chunk on zarr v2), with the zarr format, codecs and chunk layout of level 0, and the `multiscales` metadata is updated. Running it again replaces the levels cleanly. `zarrsmith pyramid -z img.ome.zarr --start_level 2 --num_levels 6` keeps levels 0-2 and rebuilds 3-5 from level 2.

| Option | Does | Default |
|---|---|---|
| `-z`, `--zarr_path` | the store to update | none, required |
| `-g`, `--group` | image(s) to process: group paths, or `all` | the root image |
| `-nl`, `--num_levels` | total number of levels, level 0 included | the levels the image already has (e.g. allocated from a template); with one level, until no spatial axis is above 2048 pixels |
| `-df`, `--downscale_factor` | one value, or one per spatial axis (`1 2 2` keeps Z) | the factor between the existing levels, else 2 |
| `-me`, `--method` | `mean` (average), `nearest` (one pixel per block) or `mode` (most frequent value, smoother label pyramids) | `mean` for intensity data, `nearest` for labels |
| `-sl`, `--start_level` | level to build from, by index or path; it and the levels above it are kept | 0 |
| `-nw`, `--num_workers` | number of threads | half the cores, at most 8 |
| `-mf`, `--memory_fraction` | share of the free memory (within a Slurm job's `--mem`, or `ZARRSMITH_MEMORY_LIMIT`) the writes in flight may use, from 0 to 1 | 0.5, or `ZARRSMITH_MEMORY_FRACTION` |

Translations follow the NGFF 0.6 convention, where a pixel's position is its centre: with `mean` and `mode` a coarse pixel sits at the centre of the block it summarizes, so level `k` is at `t_s + (s_k - s_s) / 2` (`s_k` its pixel size, `s` the start level); with `nearest` it keeps the origin of the start level.

### Writing from parallel jobs

An image written by many jobs at once (one per tile, or per batch of timepoints) is allocated with `--track_writes`: every job then records each region of level 0 it writes, one small file per region next to the image (`prob.ome.zarr` -> `prob.write_regions/`, the folder `fuse --write_regions` jobs also use). `zarrsmith pyramid` reads them first: until every write block of level 0 (shard, or chunk without shards) is recorded for every expected timepoint, it warns, listing what is missing, records it in its provenance step and keeps the records, so a failed job never ends up hidden. Run the missing jobs, then build the pyramid again; once level 0 is complete, the records and the tracking are removed.

```bash
zarrsmith allocate -t raw.ome.zarr -z prob.ome.zarr --dtype float32 --num_channels 3 --track_writes
# jobs write their tiles: ZarrManager(...).write_image_region(...) records the region by itself
zarrsmith pyramid -z prob.ome.zarr
#   UserWarning: prob.ome.zarr: level 0 is not complete, so its pyramid is built from an incomplete level 0. Still missing:
#     timepoint 4: 1 of 16 write blocks missing: z=0:40, y=1024:2048, x=0:1024
```

ZarrSmith's region writers (`write_image_region`, `write_label_region`) record what they write to level 0. A job that writes the zarr array itself records its region once the data is on disk:

```python
from zarrsmith.utils.write_records import record_region

out["0"][t0:t1, :, y0:y1, x0:x1] = probabilities
record_region("prob.ome.zarr", {"t": (t0, t1), "y": (y0, y1), "x": (x0, x1)})  # axes left out: all of them
```

`--track_writes 0 1 2` expects only those timepoints (indices along `t`), e.g. when the jobs process part of a time-lapse. A region counts for the write blocks it covers whole, so jobs must write whole write blocks, as they must anyway to never share a file. Writing a region again replaces its record, so a retried job leaves no duplicate. `zarrsmith.utils.write_records.write_status` lists what is missing without building anything.

## Stitch label tiles

`fuse-labels` stitches the label stores of a segmentation run tile by tile (one OME-Zarr store per tile, each at its own NGFF translation) into one label image:

```console
zarrsmith fuse-labels -i tiles/ -z merged.ome.zarr -lo offsets.csv -lm mapping.json

# the pyramid of the labels follows the segmented image from level 1 on (it was segmented at level 1)
zarrsmith fuse-labels -i tiles/ -z merged.ome.zarr -lo offsets.csv -lm mapping.json \
    --infer_downscale_factors image.ome.zarr --start_level 1
```

| Option | Does | Default |
|---|---|---|
| `-i`, `--input_path` / `-z`, `--zarr_path` | the folder of tile stores, and the merged image | none, required |
| `-lo`, `--label_offsets` | CSV with the columns `store` (store name, with or without `.ome.zarr`) and `offset`, added to every non-zero id of that store; every store needs one | none |
| `-lo` optional columns | `t_min`: the timepoint of the store's first `t` index (its timepoints are `t_min`, `t_min + 1`, ...); `tile`: the tile the store holds, shared by the stores of one tile at different timepoints | timepoints from 0, the store name |
| `-lm`, `--label_mapping` | JSON `{"id": new_id}` applied after the offsets, e.g. the objects a tile edge cut in two, merged by a label solver; ids not listed are kept. One JSON for every timepoint, or one per timepoint as `T=JSON` | none |
| `-dt`, `--dtype` | output dtype, an integer type | `uint32` |
| `--tiles_csv` / `--label_offset_step` | instead of `-lo`: a CSV with the columns `tile_index` and `segmented_tile_path` (or `store`) of every tile store, e.g. the tiles CSV of `plan-tiles` with the segmented store of each tile; each store gets the offset `tile_index * step` (written next to the output as `<name>.label_offsets.csv`). Optional column `t_min` as for `-lo`; the stores of one `tile_index` are one tile over time | |
| `-tp`, `--timepoints` | the timepoints to fuse (with `t_min`, those of the time-lapse) | all of the stores |
| `-ao`, `-wr` | fuse in parallel jobs, see [Parallel jobs](#parallel-jobs) | |
| `-idf`, `--infer_downscale_factors` / `-sl`, `--start_level` | make the pyramid follow this image from that level on: the same number of levels below it and the same factor, so level `k` of the labels matches level `start + k` of the image; `-nl`/`-df` override it | the convert defaults |

### Time-lapses

A time-lapse segmented tile by tile gives tile stores with a `t` axis, often one store per tile and batch of timepoints. Give every store its first timepoint (`t_min`) and objects are merged across tile edges within each timepoint, with one mapping per timepoint (an object at timepoint 0 is not the same as one with the same ids at timepoint 1). Only the mappings of the fused timepoints (`-tp`) are needed. To fuse a long time-lapse in [parallel jobs](#parallel-jobs), put every store in one folder and give every step the same arguments:

```console
# 1. the merged image, every timepoint, empty
zarrsmith fuse-labels -i tiles/ -z merged.ome.zarr --tiles_csv tiles.csv --label_offset_step 100000 \
    -lm 0=mapping_t0.json ... 99=mapping_t99.json --allocate_only

# 2. one job per batch of timepoints (here 40-49), all its regions; --write_regions K/N would split a batch further
zarrsmith fuse-labels -i tiles/ -z merged.ome.zarr --tiles_csv tiles.csv --label_offset_step 100000 \
    -lm 40=mapping_t40.json ... 49=mapping_t49.json --write_regions -tp 40 41 42 43 44 45 46 47 48 49

# 3. once every job is done (labels: nearest, as recorded)
zarrsmith pyramid -z merged.ome.zarr
```

Every job reads the metadata of every store, so all of them compute the same grid; each reads the pixels of its own timepoints only.

The storage, performance and run options of `fuse` apply too (`--help-all`). Labels are never blended: every voxel is copied from one tile, overlaps are cut in their middle, and the pyramid levels sample voxels instead of averaging them. Each tile is given only the mapping entries between its offset and the next larger one, so the ids of a tile must stay below the next tile's offset (see [Renumbering label tiles](mosaic.md#renumbering-label-tiles)). Without `--label_offsets` and `--label_mapping` the ids must already agree across tiles, and only stores marked as labels are read.

## Find the objects

`object-mask` finds where the objects of an image are, on a coarse pyramid level, so fast on an image of any size, and writes that mask (1 for objects) as a label image with the image's pyramid from that level on: to look at in napari, and for [`plan-tiles --objects`](#tile-only-where-the-objects-are).

```console
zarrsmith object-mask -i field.ome.zarr -z field_objects.ome.zarr
zarrsmith object-mask -i field.ome.zarr -z objects.ome.zarr -ch DAPI GFP -lv 2
zarrsmith object-mask -i field.ome.zarr -z objects.ome.zarr -dr      # only print what it finds
```

Per timepoint:

1. every channel is scaled to its background noise (`(x - median) / (1.4826 MAD)`), so a bright channel does not outweigh a dim one, and a channel without objects adds only noise;
2. the channels are added up and blurred (Gaussian, `--sigma` voxels of the level along y and x, the same physical length along z);
3. Otsu splits the sum into objects and background. Otsu always splits, even pure noise, so the split counts only when the objects stand `--min_contrast` noise widths above the background (the *contrast* printed). Otherwise the objects are the voxels `--outlier_contrast` noise widths above the median, which finds a few small objects in a large empty field and nothing in noise alone (the timepoint is then `empty`);
4. the mask is widened by `--margin` voxels of the level.

| Option | Does | Default |
|---|---|---|
| `-i`, `--input_path` / `-z`, `--zarr_path` | the intensity image, and the mask | required |
| `-lv`, `--level` | pyramid level the mask is made at (read in memory, at most 100 M voxels per timepoint) | the coarsest with at least 128 voxels along y and x |
| `-ch`, `--channels` | channels to add up, by index or name | every channel |
| `--sigma` | blur, in voxels of the level | 1 |
| `--min_contrast` | noise widths the objects must stand above the background for the Otsu split to count; lower it for dim objects | 4 |
| `--outlier_contrast` | without a clear split, noise widths above the median that make a voxel an object | 6 |
| `--margin` | voxels of the level the mask is widened by | 1 |
| `-zf`, `--zarr_format` / `-ow`, `--overwrite` / `-dr`, `--dry_run` | as for the other commands | as the input / off / off |

How each timepoint was found (`otsu`, `outliers` or `empty`), its contrast, threshold and the part of it the objects cover are printed and recorded in the output's provenance.

## Segment and measure

These commands derive images and tables from an OME-Zarr image, keeping its pyramid level for level, so their outputs line up with it and with each other, and embed the objects of the tables. An output is written in the format of its input (`-zf` changes it) and is not replaced without `--overwrite`.

```console
zarrsmith project -i stack.ome.zarr -z mip.ome.zarr                              # max over z, every level
zarrsmith threshold -i mip.ome.zarr -z nuclei.ome.zarr -c DAPI -lv 1 -fa 1.1     # Otsu x 1.1 at level 1
zarrsmith measure -i mip.ome.zarr -l nuclei.ome.zarr -oc features.csv
zarrsmith filter-labels -l nuclei.ome.zarr -tb features.csv -z kept.ome.zarr -oc kept.csv --min_area 50 \
    --filters "solidity:0.8:"
zarrsmith mask -i mip.ome.zarr -l kept.ome.zarr -c DAPI -z mip_clean.ome.zarr    # adds DAPI_clean
zarrsmith embed -i features.csv                                                  # -> features_umap.csv
```

| Command | Options | Default |
|---|---|---|
| `project` | `-p`, `--projection` `max`, `sum` or `mean`; `--axis` the spatial axis to remove (also from the scales, units and translations) | `max`, `z` |
| `threshold` | `-c`, `--channel` (index or name; not needed for an image with one channel, or without a channel axis, which is one channel); `-lv`, `--level` where the threshold and the labelling are made, the other levels being that labelling resized with nearest neighbour, so an object keeps its id on every level; `-fa`, `--factor` on the Otsu threshold; `--otsu_level` the level the Otsu value is computed at; `--threshold` the threshold itself (one value, or one per timepoint) instead of Otsu x factor; `-roi`, `--roi "y=0:1024;x=0:1024"` labels only that region (`-pu` for physical units); `-dt`, `--dtype`; `--levels all` (every level of the image, the finer ones upsampled) or `from_level`; `-dr` prints the threshold and writes nothing | level 0, Otsu at `--level`, factor 1, the whole image, `uint32`, `all` |
| `mask` | `-l`, `--labels` (same pyramid as the image; a level rounded differently is cropped or padded); `-c`, `--channel` (not needed for one channel; an image without a channel axis gets one, holding the image and the masked copy); `--suffix` of the new channel's name; `--masked_only` writes only the masked channel | `_clean`, every channel plus the masked one |
| `measure` | `-l`, `--labels`; `-oc`, `--output_csv`; `-ch`, `--channels` (indices or names); `-lv`/`-llv` the levels of the image and of the labels; `--properties` / `--intensity_properties` extra regionprops properties; `--dataset_id` a first column | every channel, level 0 |
| `filter-labels` | `-l`, `--labels`; `-tb`, `--table` (a CSV with a `label` column, and `timepoint` for labels with a `t` axis); `-z` and `-oc` the filtered labels and the kept rows (with `original_label`); `--min_area`/`--max_area`; `--filters "property:min:max;..."` on any column; `--keep_ids` keeps the ids instead of renumbering | renumbered 1..N per timepoint |
| `embed` | `-i`, `--input_path` tables or glob patterns; `--joint` one embedding of all of them; `-oc`, `--output_csv` (one table, or with `--joint` one table of all the objects); `--output_dir`, `--suffix`; `--features`, `--exclude`, `--log`, `--no_log` (names or patterns); `--min_area`, `--max_area_quantile`, `--min_z_slices`; `--clip`; `--pca_variance` or `--pca_components` or `--no_pca`; `--n_neighbors`, `--min_dist`, `--n_components`, `--metric`, `--random_state` (and with `--help-all` `--spread`, `--n_epochs`, `--learning_rate`, `--init`, `--densmap`, `--n_jobs`, `--no_low_memory`) | one embedding per table, `<table>_umap.csv` beside it; objects with an area under 100 or above its 0.995 quantile, or under 3 z-slices, left out; clip 10; PCA to 99% of the variance; 15 neighbours, min dist 0.01, spread 2, 2 dimensions, euclidean, not reproducible |

`threshold` computes the Otsu value over the whole level, chunk by chunk, so the image is never in memory at once (the value is the one `skimage.filters.threshold_otsu` gives for the whole level); only the labelling holds `--level` in memory. A coarser `--otsu_level` gives nearly the same value faster. With `--roi`, only the region is read and labelled, with the threshold of the whole image, so it is segmented as the whole image would be (objects are cut at its border); the output is the region, placed at its position, with the pyramid of the image from `--level` on. Every output records what was done in its [provenance](#provenance), as the `result` of its threshold step: the method, channel, levels, factor, the threshold per timepoint, the region and the number of objects.

```console
zarrsmith threshold -i big.ome.zarr -z x.ome.zarr -c DAPI --otsu_level 3 -dr            # only the threshold
zarrsmith threshold -i big.ome.zarr -z test.ome.zarr -c DAPI --otsu_level 3 -roi "y=0:2048;x=0:2048"
```

`measure` writes one row per label (and timepoint): `label`, `area`, `bbox-*`, `centroid-*`, `solidity`, `extent` (2D also `perimeter`, `orientation`, `eccentricity`, axis lengths and `form_factor`), and per channel `mean_intensity`, `min_intensity`, `max_intensity` as `<property>_ch<i>_<name>`. A `t` of 1 on the image alone is dropped.

### Embed the objects (PCA + UMAP)

`embed` places the objects of features tables (one row per object, e.g. from `measure`) in a PCA and a UMAP space, so that objects that look alike sit together. It does what the Embed section of the [Objects Explorer](napari-plugin.md#embed-pca--umap) does, with the same settings (the section gives its command, to copy).

```console
zarrsmith embed -i B3_F1_features.csv                                    # -> B3_F1_features_umap.csv
zarrsmith embed -i "results/*_features.csv"                              # one UMAP per table
zarrsmith embed -i "results/*_features.csv" --joint                      # one UMAP space for all the tables
zarrsmith embed -i "results/**/*_features.csv" --joint -oc all_umap.csv \
    --exclude "*_ch2_*" --n_neighbors 50 --min_dist 0.05 --random_state 0
```

1. **Features.** By default the shape (`area`, `solidity`, `extent`, `bg_area`, and for 2D tables `perimeter`, `eccentricity`, the axis lengths and `form_factor`) and, per channel, the `mean`, `std`, `cv`, `p25`, `p75`, `sbr` and `snr` intensity (`<statistic>_intensity_<channel>`), plus `bgsub_mean_intensity_<channel>` (the mean minus `bg_median_intensity_<channel>`) where the table has a background. The channels are found from the `mean_intensity_<channel>` columns, so tables with any number of channels work. Ids, positions (`centroid*`, `bbox-*`), time, paths and the outputs of an earlier run are never features. `--features` chooses others, `--exclude` leaves some out: names or patterns such as `"*_ch1_*"`.
2. **Objects left out**: those with a feature that is not a number, an `area` under `--min_area` or above its `--max_area_quantile` (likely merges), or fewer than `--min_z_slices` z-slices (3D tables, from the `bbox-*` columns).
3. **Scaling.** The skewed features (sizes, and the mean, std, p25, p75, median, min and max intensities) are taken as signed `log1p` (`--log`, `--no_log` change which), then every feature is robust-scaled (median and interquartile range) and clipped to ±`--clip`.
4. **PCA** keeps the components explaining `--pca_variance` of the variance (or `--pca_components`, or none with `--no_pca`), and **UMAP** embeds their scores in `--n_components` dimensions.

Each table is embedded on its own, unless `--joint` embeds the objects of all of them together, in one space, to compare them. The output is the table with all its columns unchanged, plus `umap_included` (True for the objects embedded), `PC1`..`PCk` and `UMAP1`..`UMAPn` (empty for the objects left out), written to `<table>_umap.csv` beside it (`--output_dir`, `--suffix` change where), with what was done in `<table>_umap.json`: the features, the settings, the objects left out, the variance kept and the versions. With `--joint`, `-oc` writes instead one table of all the objects, with `source_table` and the `image_path` and `labels_path` of their images, found beside the tables as the Objects Explorer finds them: the Explorer loads it as a [table from several images](napari-plugin.md#a-table-from-several-images). Tables named like an output (`*_umap.csv`) are not inputs, an input is never replaced, and an existing output only with `--overwrite` (without it, that table is skipped; with `--joint`, nothing is written).

`--random_state` makes the embedding reproducible, at the cost of running UMAP on one thread. `embed` needs scikit-learn and umap-learn, which come with `pip install zarrsmith[napari]`; the first run compiles UMAP (up to a minute).

## Remote inputs

Every command that reads OME-Zarr also reads it at a remote address: `https://…`, `s3://…` and `gs://…`. Public S3 buckets are read anonymously when no AWS credentials are configured (environment or `~/.aws`); the endpoint of another S3 service is set with `AWS_ENDPOINT_URL`. Outputs are always local paths: a remote `-z` is refused when the arguments are read, so write locally and copy the result up.

`--storage_options JSON` (in `--help-all`) gives the options of every remote read of a command, e.g. `'{"endpoint_url": "https://s3.example.org"}'` for an S3 service other than AWS, `'{"profile": "lab"}'` for an AWS profile or `'{"requester_pays": true}'`. Credentials are refused there (keys such as `key`, `secret` or `token`): the command line is kept in the shell history and shown in the process list, so set them in the environment (`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`) or in a profile.

`fuse` and `fuse-labels` read a remote folder of OME-Zarr tile stores, or one remote store:

```console
zarrsmith fuse -i s3://bucket/tiles/ -z fused.ome.zarr
zarrsmith fuse-labels -i https://host/tiles/ -z merged.ome.zarr --tiles_csv tiles.csv --label_offset_step 100000
```

The stores of an `s3://` or `gs://` folder are found by listing it. Object storage served over plain `https://` cannot list folders: `fuse-labels` then reads the stores named by `--tiles_csv`, and `fuse` reads the stores named by `--stores FILE` (one store name per line), or needs the `s3://` or `gs://` address of the folder. Raw microscope acquisitions (Luxendo, Opera, Zeiss) are read from local or mounted folders only. Read small levels when trying a command on a large public store: one full-resolution level can be hundreds of GB.

## Arrange fields into a plate

`zarrsmith fuse` writes one OME-Zarr image per field (`expt_A1_field0.ome.zarr`, `expt_A1_field1.ome.zarr`, `expt_B1_field0.ome.zarr`, ...), and that stays the default output. Each field fused from a plate (Opera) records where it sits, in the root attribute `zarrsmith_hcs`:

```json
"zarrsmith_hcs": {"plate": "plate-Measurement 1", "plate_format": [8, 12], "well": "A1", "row": 1, "column": 1, "field": "A1_field0", "field_index": 0}
```

`plate` arranges those fields into the layouts other tools read as a screen:

```bash
# one OME-Zarr plate: expt.ome.zarr/A/01/0, A/01/1, B/01/0
zarrsmith plate -i results/ -z expt.ome.zarr

# one OME-Zarr well per store: wells/expt_A01.ome.zarr/0, /1 and wells/expt_B01.ome.zarr/0
zarrsmith plate -i results/ -z wells/ --layout well
```

| Option | Does | Default |
|---|---|---|
| `-i`, `--input_path` | fused field images, or folders of them (their `*.zarr` entries) | required |
| `-z`, `--zarr_path` | the plate store (`--layout plate`), or the folder of the well stores (`--layout well`) | required |
| `--layout` | `plate`: one OME-Zarr plate; `well`: one OME-Zarr well per store | `plate` |
| `--name` | plate name, in the metadata and the well store names | metadata: the plate the fields record (the Harmony export folder); well stores: the name the fields were fused under |
| `--labels` | where label stores named after a field go: `separate`, parallel stores of the same layout; `nested`, inside the field (see below) | `separate` |
| `--move` | move the field images (and label stores) instead of copying them: instant on one filesystem, no extra space, but they are no longer where they were | copy |
| `-ow`, `--overwrite` | replace existing outputs | off |

Each field image is placed unchanged (its pyramid, labels and translation) at `<row>/<column>/<k>` of the plate, or `<k>` of its well store, where `k` is the field's number within its well. Rows are named `A`, `B`, ...; columns `01`, `02`, ..., zero-padded so wells sort in order. The plate lists every row and column of its format (8 × 12 for a 96-well plate) and the wells that have fields. No pixel data is rewritten: only the well and plate metadata are written. Fields fused by older versions, without `zarrsmith_hcs`, are placed from their names (`..._A1_field0.ome.zarr`); the plate format is then unknown, and the plate lists only the rows and columns used. The fields must come from one plate and share one OME-Zarr version (NGFF 0.4 or 0.5).

### Labels

Label images are kept in two ways, and `plate` handles both:

- **In their own store**, named after the image: `expt_A1_field0_labels.ome.zarr`, `expt_A1_field0_mask.ome.zarr`, ... (`<image>_<suffix>.ome.zarr`, holding label data). This is how ZarrSmith pipelines write them, so an image is never edited in place. A label store goes with the field it is named after, whether it is in the input folder or next to a field given on its own; label stores named after no field are left out, with a warning.
- **Inside the image**, as `<image>/labels/<name>`, as many tools write them. These are copied with their field.

`--labels separate` (the default) keeps label stores apart: one parallel store per suffix, with the same layout and the same paths, holding the fields that have that label:

```
expt.ome.zarr/A/01/0          expt_labels.ome.zarr/A/01/0          expt_mask.ome.zarr/A/01/0
wells/expt_A01.ome.zarr/0     wells/expt_A01_labels.ome.zarr/0     wells/expt_A01_mask.ome.zarr/0
```

`--labels nested` puts them inside their field instead (`expt.ome.zarr/A/01/0/labels/labels`, `.../labels/mask`), listed in the field's `labels` metadata, each pointing back to its image (`image-label.source.image: ../../`): the layout napari-ome-zarr, vizarr and OMERO look for. A field that already holds labels with the same name is refused. In both modes the label stores are copied (or moved with `--move`), never edited, and the field images in the output are new copies.

What viewers show:

| Viewer | Plate | Well store | Field image (`.../A/01/0`) |
|---|---|---|---|
| napari-ome-zarr | the first field of each well, side by side | not opened | yes |
| vizarr | wells in a grid | fields in a grid | yes |
| Fiji (OME-Zarr plugin) | no | no | yes |

napari-ome-zarr and ome-zarr-py place fields side by side as if they all had the same size: they cannot show a plate whose wells' first fields differ in size, or a well whose fields differ. `plate` warns when that is the case; every field image still opens on its own, and the ZarrSmith [Plate View](napari-plugin.md#plate-view) shows every field whatever its size.

## Zip an OME-Zarr

`zip` packs an OME-Zarr into one zipped OME-Zarr file, following RFC-9 of OME-NGFF ("Zipped OME-Zarr", a proposal under review):

```console
zarrsmith zip -i image.ome.zarr -z image.ozx
```

| Option | Does | Default |
|---|---|---|
| `-i`, `--input_path` | the local OME-Zarr store to pack: Zarr v3 (NGFF 0.5 or later); Zarr v2 is refused, convert it first with `zarrsmith convert -zf 3` | required |
| `-z`, `--zarr_path` | the `.ozx` file to write (local) | required |
| `--verify` | after writing, read every byte back against its CRC (reads the whole zip) | off: the zip's entries are read back |
| `-ow`, `--overwrite` | replace an existing file | off |

As RFC-9 asks: the zip's root is the image's root; entries are stored without zip compression (the chunks are already compressed), with ZIP64 throughout; the root `zarr.json` comes first, then every other `zarr.json` breadth-first, then the chunks and shards; the archive comment is `{"ome": {"version": …, "zipFile": {"centralDirectory": {"jsonFirst": true}}}}`. Sharded arrays are recommended, so that a shard, not every chunk, is a zip entry: an input without shards is packed with a warning. The input is kept, so the disk needs room for both. Files whose name starts with `.` (e.g. `.DS_Store`) are left out.

### For the BioImage Archive

The [BioImage Archive](https://www.ebi.ac.uk/bioimage-archive/help-zarr/) (EMBL-EBI) asks for one zip per OME-Zarr, named `<name>.ome.zarr.zip`, holding the image folder: unzipping it gives `<name>.ome.zarr/` back. That is a different layout from RFC-9, whose zip holds the image's contents at its root. `bioimage-archive-zip` writes it:

```console
zarrsmith bioimage-archive-zip -i image.ome.zarr            # image.ome.zarr.zip, next to the input
zarrsmith bioimage-archive-zip -i image.ome.zarr -z /upload/image.ome.zarr.zip --verify
```

| Option | Does | Default |
|---|---|---|
| `-i`, `--input_path` | the local OME-Zarr store to pack, Zarr v2 or v3 | required |
| `-z`, `--zarr_path` | the zip to write, ending with `.ome.zarr.zip` (lower case) | next to the input: `image.ome.zarr` -> `image.ome.zarr.zip` |
| `--verify` | after writing, read every byte back against its CRC (reads the whole zip) | off: the zip's entries are read back |
| `-ow`, `--overwrite` | replace an existing zip | off |

The Archive accepts no file larger than 2 TB: a larger image is refused before anything is written. It recommends zips below 100 GB for reliable uploads (the web upload tool: below 20 GB per file and 50 GB in total; FTP up to 1 TB; Aspera above): a larger zip is written with a warning. Entries are stored without zip compression and with ZIP64, metadata first, as for `zip`. The Archive's OME-Zarr support is in alpha and its guidance may change.

## Provenance

Every command, napari widget or function that writes or changes an OME-Zarr image records what it did in
the image itself, as
`provenance:steps` in its attributes (`zarr.json` on zarr v3, next to `ome`; `.zattrs` on zarr v2),
following the [Zarr provenance convention v0.1.0](https://github.com/BioImageTools/zarr-convention-provenance).
One step per command:

```json
{
  "name": "Resample", "category": "Resampling",
  "software": {"name": "zarrsmith", "version": "0.7.1.dev12+g09d8f4e", "entry_point": "zarrsmith resample",
               "uri": "https://github.com/embl-mif/zarrsmith"},
  "parameters": {"zarr_path": "res.ome.zarr", "pixel_size": "1", "fast": false, "num_workers": null},
  "inputs": [{"uri": "file:///data/conv.ome.zarr", "name": "image"}],
  "ended": "2026-12-04T15:02:14+01:00",
  "zarrsmith:step_id": "5f0c…"
}
```

- **When:** `ended` is the date and time the step was done.
- **What ran:** `software.entry_point` is the command (`zarrsmith fuse-labels`), the napari widget
  (`napari: Mosaic Fusion`, `napari: Converter Plugin`, `napari: Object Mask`, `napari: Objects
  Explorer`) or, from Python, the function (`zarrsmith.mosaic_manager.fuse_tiles`).
- **Parameters** are those the command ran with, defaults included. Other files a command writes (e.g.
  the kept rows of `filter-labels`) are listed as `outputs`; what a command found (e.g. the threshold of
  `threshold`) is its `result`.
- **History.** An image made from one other image (`convert` of an OME-Zarr, `resample`, `chromatic-shift`,
  `project`, `threshold`, `mask`, `filter-labels`, `allocate` from a template) starts with that image's
  steps, so it carries its whole history; `pyramid` appends to the image it changes. A fusion (`fuse`,
  `fuse-labels`) lists its tiles as `inputs` (their common folder when there are more than 20) without
  copying their steps, and records the timepoints its `t` axis holds and the reference timepoint. Steps are only appended, never
  replaced, and a failed command records nothing.
- **Working state is not history.** What ZarrSmith reads back to work (`zarrsmith_fusion`,
  `zarrsmith_sources`, `zarrsmith_write_records`) is never copied to the images made from an image. The
  state of parallel jobs (the allocation, and the job and region records in `<name>.write_regions/`) is
  needed only until level 0 is complete: `zarrsmith pyramid` then sums it up in its step
  (`parallel_fusion`, `parallel_writes`) and removes it. While some of level 0 is missing, `zarrsmith
  pyramid` warns, the step lists the missing parts (`incomplete_level0`) and the state stays, so the missing
  jobs can still run.
- **Workflow managers** add their own details (container, repository commit, task) to the steps of the
  work they run, rather than a second step for the same work: set `ZARRSMITH_PROVENANCE_EXTRA` to a JSON
  object of prefixed keys, and every step written gets them, e.g.

  ```bash
  export ZARRSMITH_PROVENANCE_EXTRA='{"nextflow:process": "ZARRSMITH_PYRAMID", "nextflow:container": "ghcr.io/org/zarrsmith:1.0"}'
  ```

  Keys must have a prefix (`tool:key`), as the convention asks, and never replace the step's own. Each step
  also has a `zarrsmith:step_id`, for a tool that adds its details later.
- **Your own functions** can record steps with `zarrsmith.utils.provenance.records` (a decorator) or
  `recording` (a context manager).

## Old command names and flags

The commands used to have other names. They still work, with their original options, and print a one-line notice with the new name:

| Old | New |
|---|---|
| `zarrsmith 2zarr` | `zarrsmith convert` |
| `zarrsmith batch2zarr -i FILE.csv` | `zarrsmith convert --batch FILE.csv` |
| `zarrsmith mosaic2zarr` (`-ow true`) | `zarrsmith fuse` (`--overwrite`) |
| `zarrsmith batch-mosaic2zarr -i FILE.csv` | `zarrsmith fuse --batch FILE.csv` |

Batch CSV files written before the rename (with a `read_downsample` column) still run.

Some short flags changed so that each means the same option in every command. The old spellings still work for now and print a note with the new one:

| Command | Old | New |
|---|---|---|
| `fuse` | `-t` (tiles), `-f` (fields), `-g` (groups) | `-tl`, `-fi`, `-gr` |
| `fuse` | `-od`, `--out_dtype` | `-dt`, `--dtype` (`-dt label` / `-dt intensity` still set the data type) |
| `fuse` | `-dt`, `--data_type` | `-dty`, `--data_type` |
| `fuse` | `-lo`, `-lm` | `zarrsmith fuse-labels -lo ... -lm ...` |
| `chromatic-shift` | `-rc`, `--timepoint` | `-ref`, `--timepoints` |
| `allocate` | `-o`, `--out` | `-z`, `--zarr_path` |

Long option names did not change, so batch CSV columns are the same.
