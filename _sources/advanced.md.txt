# Advanced writing options

These options control how the OME-Zarr output is laid out and how fast it is written. They are available in the Python API (`to_zarr(...)` keyword arguments), the CLI (flags and batch CSV columns) and the napari converter (the *Additional parameters* panel).

## Existing outputs

ZarrSmith does not replace existing data unless you ask for it. The same rules apply to `to_zarr`, `fuse`, the chromatic shift correction, the CLI and the napari widgets:

| What is at the output path | Default | With `overwrite=True` |
|---|---|---|
| nothing, or an empty folder | written | written |
| a Zarr store | refused (`FileExistsError`) | deleted and replaced, with a warning |
| a file, or a non-empty folder that is not a Zarr store | refused | refused |
| the input of this write, or a folder containing it | refused | refused |

```python
dataset.to_zarr("out.zarr")                   # FileExistsError if out.zarr already holds data
dataset.to_zarr("out.zarr", overwrite=True)   # replaces the store, with a warning
```

Replacing a store deletes everything in that folder. The input can never be the output because reading is lazy: `ZarrManager("a.zarr").to_zarr("a.zarr")` would delete the data it is about to read. To change a store in place, use `write_image_region`, `write_label_region` or `create_empty_group` instead.

A warning is also given when the output name does not end in `.zarr` or `.ome.zarr`. The napari widgets refuse such a name.

| Python / CSV column | CLI flag | napari control | Default |
|---|---|---|---|
| `shards` | `-sh`, `--shards` | Sharding (zarr v3 only) | `auto` |
| `shard_target_mb` | `-stm`, `--shard_target_mb` | Shard target (MB) | 1024 |
| `shard_exclude_axes` | `-sea`, `--shard_exclude_axes` | Never merge axes | `t c` |
| `drop_singleton` | `-ds`, `--drop_singleton` | Drop singleton axes | `true` |
| `num_workers` | `-nw`, `--num_workers` | Write threads (0 = auto) | auto |

In the batch CSV, leave a cell empty to use the default (so an empty `shards` cell means `auto`; write `none` to disable sharding).

## Sharding (zarr v3 only)

Sharding is on by default (`shards="auto"`). Without it every chunk is its own file; with sharding, many chunks are packed into one larger file (a *shard*), which greatly reduces the number of files on disk while each chunk stays individually readable. Sharding needs zarr v3 / NGFF 0.5: with zarr v2 ZarrSmith issues a warning and sets sharding to none.

```python
# Let ZarrSmith choose shard sizes (about shard_target_mb of uncompressed data per shard)
dataset.to_zarr("out.zarr", shards="auto", shard_target_mb=256)

# Disable sharding: one file per chunk
dataset.to_zarr("out.zarr", shards=None)

# Or give an explicit shard shape (one value per axis); it is snapped to a
# multiple of the chunk shape and clipped to each level's extent
dataset.to_zarr("out.zarr", shards=(1, 1, 8, 2160, 4096))
```

```console
zarrsmith convert -i INPUT -m opera -z OUT.zarr -sh auto -stm 256 -sea t c   # or: -sh none to disable
```

- `shards="auto"` picks a shard shape per pyramid level and leaves small levels unsharded. For a pyramid made by `build_pyramid` (always the case with `zarrsmith convert` and the napari converter), this applies to level 0; each coarser level takes level 0's chunk and shard layout, with the chunks adjusted to divide the level evenly (e.g. 255 instead of 256 pixels) and shards of at most as many chunks as level 0's, as `zarrsmith pyramid` and `fuse` do (see [Parallel writing](#parallel-writing)).
- `chunks` (or `--chunk_size`) is likewise exact on level 0 of such a pyramid and adjusted on the coarser levels.
- `shard_exclude_axes` lists axes that `"auto"` never merges chunks along. It defaults to `t c`, so each timepoint and channel stays in its own shard. Use `none` (CLI/CSV) or `()` (Python) to allow every axis to merge. An explicit shard shape is always used exactly as given.
- `shard_target_mb` is the largest uncompressed size of a shard: `"auto"` groups as many whole chunks as fit within it, so a shard is never larger (e.g. 500 MB for a 512 MB target with 4 MB chunks). The default is 512 MB (256 MB for fusion). Larger shards mean fewer files but more memory per write thread (see below).

## Compression

Chunks are compressed by default with Blosc, using zstd and byte shuffle at level 1. This was the best compromise between size and speed in a benchmark on `uint16` light-sheet, mosaic and organoid data: about 2.5 to 2.9 times smaller on most of them, and about 1.5 times smaller on a noisy mosaic.

| Python / CSV column | CLI flag | Values | Default |
|---|---|---|---|
| `compressor` | `-cp`, `--compressor` | `blosc`, `gzip` (zarr v2 only), or no compression | `blosc` |
| `compressor_level` | `-cpl`, `--compressor_level` | 0 to 9 | 1 |

```python
dataset.to_zarr("out.zarr")                                   # Blosc-zstd, level 1
dataset.to_zarr("out.zarr", compressor="blosc", compressor_level=5)
dataset.to_zarr("out.zarr", compressor=None)                  # uncompressed
```

On the command line and in the batch CSV, write `none` in lowercase for uncompressed chunks. An empty CSV cell means the default.

- Higher levels write much more slowly and rarely help. Level 5 only made the noisy mosaic smaller (by about 7%), and it wrote about 6 times more slowly than level 2 there. Level 3 was usually slightly larger than level 1.
- An unusable combination, such as `gzip` with zarr v3 or a level above 9, is refused before anything is written or replaced.
- Existing stores are not changed. `chromatic-shift` keeps the codec of its input, and `create_empty_dataset` and `create_empty_group` keep their own default: with `compressor=None` they use zarr's default codec on zarr v3 and no compression on zarr v2.

## Singleton axes

With `drop_singleton=True` (the default) any `t`, `c` or `z` axis of size 1 is removed from the written dataset, so a single-timepoint, single-channel stack is stored as a plain `zyx` array. The axes list, scales, units and any `chunks`/`shards` you gave for the full axis set are adjusted accordingly. `y` and `x` are never dropped. Pass `drop_singleton=False` (`-ds false` in the CLI, `false` in the CSV, or untick the napari checkbox) to keep every axis.

```python
dataset.to_zarr("out.zarr", drop_singleton=False)   # keep size-1 t/c/z axes
```

Note that, because this is on by default, existing code that writes datasets with size-1 `t`, `c` or `z` axes now produces arrays with fewer dimensions.

## Parallel writing

Blocks of the dataset are compressed and written by several threads at once. `num_workers` sets the thread count; by default ZarrSmith uses **half of the available cores, capped at 8**, because writing stops getting faster beyond roughly 8 threads while memory use keeps growing.

```python
dataset.to_zarr("out.zarr", num_workers=4)
```

```console
zarrsmith convert -i INPUT -m opera -z OUT.zarr -nw 4
```

The share of the free memory the writes may use is half by default. Change it for every write of a run with `--memory_fraction` (`-mf`), or of a Python session with `zarrsmith.utils.ngff.set_memory_fraction(0.8)` or the `ZARRSMITH_MEMORY_FRACTION` environment variable (worker processes inherit it):

```console
zarrsmith convert -i INPUT -m opera -z OUT.zarr -mf 0.8
```

How it works. Every writer (convert and `to_zarr`, `write_image_region` / `write_label_region`, fuse and fuse-labels, `zarrsmith pyramid`, resample, chromatic shift) writes through the same engine, `zarrsmith.utils.block_writer`, with the same rules:

- **Whole blocks**: a *write block* is the part of an array stored as one file: a shard, or a chunk when the array has no shards. A task of the engine stores one *task block*: a shard or, without shards, whole chunks grouped up to `shard_target_mb`, so one or more whole write blocks. Threads and processes therefore never touch the same file and no locking is needed. A region off the task-block grid is cut along it.
- **One memory budget**: the work in flight may use half of the free memory (`--memory_fraction` / `ZARRSMITH_MEMORY_FRACTION` change the share), within the job's limit when it runs under Slurm (`--mem`) or in a container. Where nothing enforces a limit (Nextflow's local executor, a cluster that does not confine jobs to their `--mem`), set one with the `ZARRSMITH_MEMORY_LIMIT` environment variable (`16GB`, `512 MB` or bytes): the writes then keep within it, counting what the process and its workers already hold. The free memory is read again as the work goes on, counting what the running work already holds as its own (so it is not taken off the budget twice), and the estimate of what the work holds is corrected by the memory it is measured to use (not counting the start-up memory of fusion's worker processes).
- **Level 0** is written through the region writer, from its source, in slabs (below). Fusion writes it region by region instead: each region is one task, and as many run at once, in worker processes, as fit in the budget.
- **The coarser levels** are built from the level above them on disk, one shard (or chunk) per task, as many at once as fit in the budget, as [`zarrsmith pyramid`](cli.md) does. Resample and chromatic shift build them this way too, from their new level 0, with the input's factors and the image's downsampling method.

Slabs:

- **Level 0 is written in slabs as large as the free memory allows**: a slab is a box of whole task blocks, written in one dask pass on all threads. Each task assembles one task block from the source and writes its whole files, so threads never touch the same file and no locking is needed. Within a slab every source chunk is read once, even if it straddles several task blocks; only chunks crossing a slab border are read again. A level that fits in memory is a single slab, unless it has more than 2048 task blocks or 16384 source chunks: a slab is one dask graph, so larger ones are split to keep it quick to schedule.
- **Memory is checked before every slab**: one dask pass reads source chunks ahead of the blocks that need them and, when the chunks do not line up with the blocks, holds them until every such block is written. Over a whole level of a few TB this would exceed the RAM of even a large server. So before each slab ZarrSmith reads the free RAM again, within the job's limit when it runs under Slurm (`--mem`) or in a container. A slab whose estimated peak (the source it reads, plus the blocks being assembled and encoded) is more than the budget is halved, z first, then y and x, down to one block. The first slab of a level gets half of the budget (a quarter of the free RAM by default), and the memory it actually used corrects the estimate for the next slabs. If a slab still runs out of memory it is halved and written again. With little memory, slabs shrink to single blocks, and a warning is shown if even one block does not fit: use smaller shards (a lower `shard_target_mb`).
- **A pyramid made by `build_pyramid` is written as the fusion writes one**: level 0 first, then each coarser level from the level above it on disk. The source is read for level 0 only, which matters most for slow sources such as files on a network drive.
- **Levels supplied by the reader** (a file that already holds a pyramid, read without `build_pyramid`) and levels given one `chunks` or `shards` shape each are written as given, each from its own source, in slabs.
- With `compute=False`, `to_zarr` returns the unevaluated dask tasks instead of writing, and `num_workers` does not apply: you run them with your own scheduler.

Writing speed is also bounded by how fast the source can be read and decoded, which `num_workers` does not change.

## Progress bar

`to_zarr` shows a [tqdm](https://tqdm.github.io/) progress bar (in a terminal or a notebook) while the arrays are written, labelled with the dataset being written (`raw`, a group or a label). The CLI shows it too. It shows the share of the level written, so it moves while a slab is computed. When the output goes to a log file rather than a terminal (a Nextflow `.command.err`, a Slurm log), the bar writes a line at most once a minute. A pyramid made by `build_pyramid` shows one bar for level 0, then one per coarser level; levels written as given share one bar.

```python
dataset.to_zarr("out.zarr")                    # progress bar on (default)
dataset.to_zarr("out.zarr", progress=False)    # silent, e.g. for batch jobs and tests
