# Parallel fusion with Nextflow

`main.nf` fuses one large OME-Zarr in parallel jobs, in the three steps of `zarrsmith fuse` (and `fuse-labels`) "Parallel jobs":

1. **ALLOCATE**: `--allocate_only` creates the output, with every pyramid level, empty.
2. **FUSE_SHARE**: one job per share of the level-0 regions (`--write_regions K/N`), and per timepoint batch when `timepoint_batches` is set. Jobs never write the same file.
3. **PYRAMID**: `zarrsmith pyramid` once every share is written. It refuses, listing what is missing, if a share was not written.

## Before the first run

Fill in the resources marked `TODO` in `nextflow.config` (CPUs, memory, time, queue, Apptainer cache) from your cluster's documentation, and pin the container version. Every share is sized the same: start with a few shares on a small dataset and measure (`sacct -j <jobid> --format=JobID,State,Elapsed,MaxRSS`) before scaling up.

## Run

```console
nextflow run main.nf -profile slurm \
    --input /data/acquisition --output /scratch/me/fused.ome.zarr \
    --options '-rds 2 4 4 -nl 5' --shares 16
```

```console
# a time-lapse of label tiles: 2 batches of timepoints x 4 shares = 8 jobs
nextflow run main.nf -profile slurm --command fuse-labels \
    --input /data/tiles --output /scratch/me/merged.ome.zarr \
    --options '--tiles_csv /data/tiles.csv --label_offset_step 100000 -lm /data/mapping.json' \
    --shares 4 --timepoint_batches '["0 1 2 3", "4 5 6 7"]'
```

`--output` must be an absolute path on a filesystem every job sees: it is passed to the jobs as a value, not staged, so they all write into the same image. Give every step the same `--options`; only the share and the timepoints change between jobs.
