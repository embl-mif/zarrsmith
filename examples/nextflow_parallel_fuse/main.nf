#!/usr/bin/env nextflow
/*
 * Fuse one large OME-Zarr in parallel jobs with zarrsmith (see `zarrsmith fuse -h`, "Parallel jobs"):
 *   1. ALLOCATE    zarrsmith <command> ... --allocate_only               once
 *   2. FUSE_SHARE  zarrsmith <command> ... --write_regions K/N [-tp ...] one job per share (and timepoint batch)
 *   3. PYRAMID     zarrsmith pyramid -z <output>                         once every share is written
 *
 * Every job gets the same input and options (params.options); only the timepoints and the share differ.
 * The output is a plain path on a filesystem every job sees: it is passed as a value, never staged,
 * so all jobs write into the same image. Jobs rewrite whole shards, so a retried job is safe.
 * Resources (cpus, memory, time, queue) are set per label in nextflow.config.
 */
nextflow.enable.dsl = 2

params.command    = 'fuse'      // 'fuse' (raw or OME-Zarr tiles) or 'fuse-labels' (label tile stores)
params.input      = null        // acquisition folder or folder of tile stores (local path, or s3:// / gs:// URL)
params.output     = null        // absolute path of the .ome.zarr to write, on the shared filesystem
params.options    = ''          // every other fuse option, identical for all steps, e.g. '-rds 2 4 4 -nl 5'
params.shares     = 8           // N: level 0 is split into N shares of regions per timepoint batch
params.timepoint_batches = []   // e.g. ['0 1 2 3', '4 5 6 7']: also split by timepoints; [] = all in each job

process ALLOCATE {
    label 'zarrsmith_light'

    output:
    val true

    script:
    """
    zarrsmith ${params.command} -i '${params.input}' -z '${params.output}' ${params.options} --allocate_only
    """
}

process FUSE_SHARE {
    label 'zarrsmith_fuse'
    tag "${timepoints ?: 'all timepoints'}, share ${k}/${params.shares}"

    input:
    tuple val(ready), val(timepoints), val(k)

    output:
    val true

    script:
    def tp = timepoints ? "-tp ${timepoints}" : ''
    """
    zarrsmith ${params.command} -i '${params.input}' -z '${params.output}' ${params.options} \\
        --write_regions ${k}/${params.shares} ${tp} -rw ${task.cpus}
    """
}

process PYRAMID {
    label 'zarrsmith_light'

    input:
    val done

    script:
    """
    zarrsmith pyramid -z '${params.output}'
    """
}

workflow {
    if (!params.input || !params.output) {
        error "Give --input and --output (an absolute path on a filesystem every job sees)."
    }
    if (!params.container) {
        error "Set params.container in nextflow.config (or --container): a pinned zarrsmith image."
    }
    batches = params.timepoint_batches ? Channel.fromList(params.timepoint_batches) : Channel.of('')
    jobs = ALLOCATE().combine(batches).combine(Channel.of(1..params.shares))
    PYRAMID(FUSE_SHARE(jobs).collect())   // waits for every share; refuses if one is missing
}
