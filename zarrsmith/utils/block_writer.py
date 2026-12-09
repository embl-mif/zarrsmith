"""The write engine of zarrsmith: how every writer fills the arrays of an OME-Zarr image.

convert / ``to_zarr``, the region writers (``write_image_region``, ``write_label_region``),
fuse, fuse-labels, the pyramid (``populate_pyramid``), resample and chromatic shift all write
through here, so they follow the same rules.

Two words for the parts of an array:

- A **write block** is the part of an array stored as one file: a shard, or a chunk when the
  array has no shards. Writers that run at the same time are safe when each writes whole write
  blocks, so no two of them write one file (``aligned=True``, the tiling, the fusion regions and
  the write records of :mod:`zarrsmith.utils.write_records` all count write blocks).
- A **task block** is the part of an array one task of this engine stores: a shard, or, without
  shards, whole chunks grouped up to the shard target, as ``shards="auto"`` would group them
  (:func:`task_block`), so a task is neither a tiny chunk nor larger than a shard would be. A
  task block is one or more whole write blocks.

The rules:

- **Whole blocks.** A task stores one task block. A region that is not on the task-block grid is
  cut along it, so a task writes the part of one task block the region holds. No two tasks write
  the same file, so no lock is needed. Every write goes through :func:`write_task_block`.
- **One memory budget.** The work in flight may hold :func:`zarrsmith.utils.ngff.memory_fraction`
  (half by default) of the free memory, within the process's cgroup limit (a Slurm job's
  ``--mem``, a container's limit). The budget is read again as the work goes on, and the
  estimate of what the work holds is corrected by the peak memory it is measured to use.
- **In parallel.** On threads, or on worker processes for work that holds the GIL (fusion).

Two ways to run, for two kinds of work:

- :func:`write_slabs`: the source is an array (dask or NumPy) or a function of a region, and
  neighbouring task blocks may read the same source chunks (planes of a reader, the kernel of a
  resampling). The region is written in slabs, boxes of whole task blocks as large as the budget
  allows, each computed in one dask pass, so inside a slab every source chunk is read once.
- :func:`run_tasks`: independent tasks that each compute and write their own whole write blocks
  (a fusion region, a write block of a pyramid level read from the level above on disk). As many
  run at once as fit in the budget.
"""
from __future__ import annotations

import gc
import itertools
import math
import sys
import threading
import time
import warnings
from collections import deque
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from concurrent.futures.process import BrokenProcessPool
from typing import Any, Callable, Iterable, Optional, Sequence

import dask.array as da
import numpy as np
import zarr

#: Seconds between two readings of the free memory while tasks run.
MEMORY_CHECK_INTERVAL = 0.5
#: Most task blocks in one slab, and most source chunks one slab reads: a slab is one dask graph,
#: so on a machine with much memory and small task blocks (or a source chunked plane by plane) a slab
#: sized by memory alone would make a graph of hundreds of thousands of tasks, slow to build and to
#: schedule. Slabs this large already keep every thread busy.
MAX_SLAB_BLOCKS = 2048
MAX_SLAB_CHUNKS = 16384
#: Seconds between two lines of a progress bar written to a log file (stderr not a terminal, e.g.
#: a Nextflow ``.command.err`` or a Slurm log): a bar redrawn ten times a second there would
#: write a line every tenth of a second for the hours a large write takes.
LOG_PROGRESS_INTERVAL = 60.0


def _ngff():
    from . import ngff  # imported late: ngff imports this module

    return ngff


def memory_budget() -> float:
    """Bytes the work in flight may hold now: :func:`~zarrsmith.utils.ngff.memory_fraction` of
    the free memory, within the cgroup limit (:func:`~zarrsmith.utils.ngff._available_memory_mb`)."""
    ngff = _ngff()
    return ngff._available_memory_mb() * ngff.memory_fraction() * 1024 * 1024


def resolve_workers(num_workers: int | None = None) -> int:
    """Threads to use: ``num_workers``, or half of the cores, at most 8 (as ``ZarrWriteConfig``)."""
    ngff = _ngff()
    return ngff._resolve_num_workers(ngff.ZarrWriteConfig(num_workers=num_workers))


def task_block(target: zarr.Array, axes: Sequence[str] | None = None, cfg: Any = None) -> tuple[int, ...]:
    """The shape of the task blocks of ``target`` (see the module docstring): its shard, or, without
    shards, its chunks grouped up to the shard target of ``cfg`` (a
    :class:`~zarrsmith.utils.ngff.ZarrWriteConfig`, default settings when ``None``)."""
    ngff = _ngff()
    cfg = cfg or ngff.ZarrWriteConfig()
    if axes is None:
        names = getattr(target.metadata, "dimension_names", None)
        axes = list(names) if names and all(isinstance(n, str) for n in names) else None
    if axes is None:  # without axis names no axis can be kept out of the grouping
        cfg = ngff.ZarrWriteConfig(shard_target_mb=cfg.shard_target_mb, shard_exclude_axes=())
    return ngff._task_block_shape(target.shape, target.chunks, getattr(target, "shards", None),
                                   np.dtype(target.dtype).itemsize, cfg, axes)


def write_task_block(target: zarr.Array, region: tuple[slice, ...], data: np.ndarray) -> None:
    """Write ``data``, the values of ``region`` of ``target``, in one go. ``region`` is one task
    block, or the part of one that a region off the grid holds; either way, the write blocks
    (files) it touches are written by no other task. Every write of the engine goes through here."""
    target[region] = data


# ---- the grid of a block shape (task blocks or write blocks) --------------------------------------------------------------------------

def full_region(shape: Sequence[int]) -> tuple[slice, ...]:
    return tuple(slice(0, int(n)) for n in shape)


def region_pixels(region: Sequence[slice]) -> int:
    return math.prod(max(0, r.stop - r.start) for r in region)


def count_blocks(region: Sequence[slice], block: Sequence[int]) -> int:
    """Number of blocks of the grid ``block`` (which starts at 0) that ``region`` touches."""
    if any(r.stop <= r.start for r in region):
        return 0
    return math.prod(-(-r.stop // int(b)) - r.start // int(b) for r, b in zip(region, block))


def blocks_of(region: Sequence[slice], block: Sequence[int]):
    """The part of ``region`` in each block of the grid ``block`` it touches, in C order."""
    ranges = [range(r.start // int(b) * int(b), r.stop, int(b)) for r, b in zip(region, block)]
    for starts in itertools.product(*ranges):
        yield tuple(slice(max(s, r.start), min(s + int(b), r.stop)) for s, b, r in zip(starts, block, region))


def _grid_chunks(region: Sequence[slice], block: Sequence[int]) -> tuple[tuple[int, ...], ...]:
    """Dask chunks of ``region`` that follow the grid ``block``: each is the part of one block."""
    chunks = []
    for r, b in zip(region, block):
        bounds = [r.start, *range(r.start // int(b) * int(b) + int(b), r.stop, int(b)), r.stop]
        chunks.append(tuple(y - x for x, y in zip(bounds, bounds[1:])))
    return tuple(chunks)


def halve(region: tuple[slice, ...], block: Sequence[int]):
    """Split ``region`` in two on a line of the grid ``block``, along its outermost axis that
    crosses one, or ``None`` if it lies in a single block. Cutting the outer axes first keeps a
    slab whole in the inner ones (planes of z-slabs), so few source chunks straddle two slabs."""
    for axis, (r, b) in enumerate(zip(region, block)):
        lines = range(r.start // int(b) * int(b) + int(b), r.stop, int(b))
        if len(lines):
            cut = lines[len(lines) // 2]
            first, second = list(region), list(region)
            first[axis], second[axis] = slice(r.start, cut), slice(cut, r.stop)
            return tuple(first), tuple(second)
    return None


def _local(region: Sequence[slice], within: Sequence[slice]) -> tuple[slice, ...]:
    """``region`` in the coordinates of ``within`` (which holds it)."""
    return tuple(slice(r.start - w.start, r.stop - w.start) for r, w in zip(region, within))


# ---- measuring memory and showing progress ----------------------------------------------------

class PeakMemory:
    """Highest resident memory of this process (and of its worker processes, with ``children``)
    while the ``with`` block runs, sampled by a thread; :attr:`used` is the growth over the start
    (``None`` without psutil)."""

    def __init__(self, interval: float = 0.05, children: bool = False):
        self.interval, self.children = interval, children
        self.start = self.peak = None

    def _rss(self) -> int:
        rss = self._process.memory_info().rss
        if self.children:
            for child in self._process.children(recursive=True):
                try:
                    rss += child.memory_info().rss
                except Exception:  # it ended meanwhile
                    pass
        return rss

    def __enter__(self):
        try:
            import psutil

            self._process = psutil.Process()
            self.start = self.peak = self._rss()
        except Exception:
            return self
        self._stop = threading.Event()

        def sample():
            while not self._stop.wait(self.interval):
                try:
                    self.peak = max(self.peak, self._rss())
                except Exception:
                    return

        self._thread = threading.Thread(target=sample, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *exc):
        if self.start is not None:
            self._stop.set()
            self._thread.join()
            try:
                self.peak = max(self.peak, self._rss())
            except Exception:
                pass
        return False

    @property
    def used(self) -> int | None:
        return None if self.start is None else self.peak - self.start

    def current(self) -> int | None:
        """Memory held now over the start (``None`` without psutil): with the free memory read at
        the same moment, it gives what the work may hold in all, whatever its tasks hold yet."""
        if self.start is None:
            return None
        try:
            return max(0, self._rss() - self.start)
        except Exception:
            return None


def _log_interval(bar_class) -> float | None:
    """:data:`LOG_PROGRESS_INTERVAL` when the bar goes to a log file, ``None`` (tqdm's default)
    in a terminal or a notebook (whose widget does not write lines)."""
    if bar_class.__module__.startswith("tqdm.notebook"):
        return None
    try:
        interactive = sys.stderr.isatty()
    except Exception:  # a replaced stderr without isatty
        interactive = False
    return None if interactive else LOG_PROGRESS_INTERVAL


def new_bar(total: float, desc: str | None, unit: str | None = None):
    """A tqdm bar (terminal or notebook), or ``None`` without tqdm. Without ``unit`` it shows the
    share done, not a count (slabs advance it by fractions). In a log file it writes a line at most
    every :data:`LOG_PROGRESS_INTERVAL` seconds."""
    try:
        from tqdm.auto import tqdm
    except ImportError:  # tqdm is optional at runtime
        return None
    options = {"total": total, "desc": desc or "Writing zarr"}
    interval = _log_interval(tqdm)
    if interval is not None:
        options["mininterval"] = interval
    if unit is None:
        return tqdm(bar_format="{desc}: {percentage:3.0f}%|{bar}| [{elapsed}<{remaining}]", **options)
    return tqdm(unit=unit, **options)


class _SlabProgress:
    """Moves ``bar`` by ``share`` over the tasks of the dask computations run inside the ``with``
    block, or by hand with :meth:`advance` (nothing without a bar)."""

    def __init__(self, bar, share: float):
        self.bar, self.share, self.done = bar, float(share), 0.0
        self._callback = None
        if bar is not None:
            from dask.callbacks import Callback

            outer = self

            class _Callback(Callback):
                def _start_state(self, dsk, state):
                    self.step = outer.share / max(1, len(dsk))

                def _posttask(self, key, result, dsk, state, worker_id):
                    outer.advance(min(self.step, outer.share - outer.done))

            self._callback = _Callback()

    def advance(self, amount: float) -> None:
        if self.bar is None:
            return
        amount = min(amount, self.bar.total - self.bar.n)
        if amount > 0:
            self.done += amount
            self.bar.update(amount)

    def __enter__(self):
        if self._callback is not None:
            self._callback.__enter__()
        return self

    def __exit__(self, *exc):
        if self._callback is not None:
            self._callback.__exit__(*exc)
        return False

    def undo(self) -> None:
        """Take back what was shown, for a slab computed again in halves."""
        if self.bar is not None and self.done:
            self.bar.update(-self.done)
            self.done = 0.0


class _BlockTarget:
    """Where dask stores a slab: each computed task block goes to :func:`write_task_block`, at its place in
    ``target`` (the slab is ``region`` of it)."""

    def __init__(self, target: zarr.Array, region: tuple[slice, ...]):
        self.target = target
        self.offset = tuple(r.start for r in region)
        self.shape = tuple(r.stop - r.start for r in region)
        self.dtype = target.dtype
        self.ndim = len(self.shape)

    def __setitem__(self, index, value) -> None:
        where = tuple(slice(o + i.start, o + i.stop) for o, i in zip(self.offset, index))
        write_task_block(self.target, where, np.asarray(value))


# ---- slabs: sources whose neighbouring task blocks share input -------------------------------------

def write_slabs(target: zarr.Array, source, region: Sequence[slice] | None = None, *,
                block: Sequence[int] | None = None, num_workers: int | None = None,
                progress: bool = False, desc: str | None = None, bar=None,
                pixel_bytes: float | None = None) -> None:
    """Write ``source`` into ``region`` of ``target`` (default: all of it), slab by slab, each slab
    as large as the free memory allows.

    ``source`` is a dask or NumPy array of the region's shape, or a function returning the data of
    a part of the region (given in the coordinates of ``target``; a dask or NumPy array of that
    part's shape). ``block`` is the shape of the task blocks (default :func:`task_block`; see the
    module docstring). ``pixel_bytes`` is the memory a pixel holds while it is computed (per pixel
    of the source chunks a dask source reads, per output pixel for a function), when the caller
    knows it better than the default estimate (the source chunk and the pieces cut from it).
    ``bar`` is a progress bar to advance by one per task block (``progress`` and ``desc`` make one
    otherwise).

    A slab is a box of whole task blocks (cut at the region's border), written in one dask pass on
    all threads: its source is rechunked to the task blocks, so each dask task assembles one task
    block and writes it. Inside a slab every source chunk is read once and shared by the task
    blocks it feeds; only the chunks crossing a slab border are read again. A region that fits in
    memory is one slab.

    The slab size follows the memory, not the image. One dask pass reads source chunks ahead of the
    task blocks they feed and, when they do not line up with them, holds them until every such task
    block is written: over a whole level of a few TB that outgrows the RAM of a large server. So
    before each slab the free memory is read again (:func:`memory_budget`), and a slab whose
    estimated peak (the source it reads, and the task blocks being assembled and encoded) exceeds
    the budget is halved, outer axes first, down to one task block. The first slab gets half of the
    budget, and the peak it measures corrects the estimate for the next ones. A slab that still
    raises ``MemoryError`` is halved and written again. A NumPy source is already in memory: only
    the task blocks being encoded count. A slab is also halved while it holds more than
    :data:`MAX_SLAB_BLOCKS` task blocks or reads more than :data:`MAX_SLAB_CHUNKS` source chunks,
    so its dask graph stays small with much memory.
    """
    region = full_region(target.shape) if region is None else tuple(region)
    if any(r.stop <= r.start for r in region):
        return
    block = task_block(target) if block is None else block
    block = tuple(max(1, min(int(b), int(n))) for b, n in zip(block, target.shape))
    workers = resolve_workers(num_workers)
    own = bar is None and progress
    if own:
        bar = new_bar(count_blocks(region, block), desc)
    try:
        _write_slabs(target, source, region, block, workers, bar, pixel_bytes)
    finally:
        if own and bar is not None:
            bar.close()


def _write_slabs(target, source, region, block, workers, bar, pixel_bytes) -> None:
    out_size = np.dtype(target.dtype).itemsize
    block_bytes = math.prod(block) * out_size
    function = callable(source) and not isinstance(source, (np.ndarray, da.Array))
    in_memory = isinstance(source, np.ndarray)
    if pixel_bytes is not None:
        base = float(pixel_bytes)
    elif in_memory:
        base = 0.0  # read already
    else:  # the source chunks read and the pieces cut from them, in flight
        base = 2.0 * max(out_size, out_size if function else np.dtype(source.dtype).itemsize)
    # the chunk edges of a dask source along each axis: a slab reads the chunks it touches whole
    edges = None
    if isinstance(source, da.Array):
        edges = [np.cumsum((0, *c)) for c in source.chunks]
    per_pixel = base  # raised by what the slabs written so far measured
    first = True
    warned = False
    start_n = None if bar is None else bar.n
    completed = 0  # task blocks written, to keep the bar exact despite its fractional steps

    def read_pixels(slab):
        if edges is None:
            return region_pixels(slab)
        local = _local(slab, region)
        return math.prod(int(e[np.searchsorted(e, r.stop, "left")] - e[np.searchsorted(e, r.start, "right") - 1])
                         for r, e in zip(local, edges))

    def read_chunks(slab):
        """Source chunks a slab of a dask source reads (0 for other sources)."""
        if edges is None:
            return 0
        local = _local(slab, region)
        return math.prod(int(np.searchsorted(e, r.stop, "left") - np.searchsorted(e, r.start, "right") + 1)
                         for r, e in zip(local, edges))

    def too_many_tasks(slab):
        return count_blocks(slab, block) > MAX_SLAB_BLOCKS or read_chunks(slab) > MAX_SLAB_CHUNKS

    def cost(slab, threads):
        # each thread assembles a task block and holds its encoded copy
        return read_pixels(slab) * per_pixel + threads * 2 * block_bytes

    pending = [region]
    while pending:
        slab = pending.pop()
        budget = memory_budget()
        threads = max(1, min(workers, int(budget / 2 // (2 * block_bytes))))
        limit = budget / 2 if first else budget  # a smaller first slab measures the cost
        halves = halve(slab, block)
        if halves is not None and (cost(slab, threads) > limit or too_many_tasks(slab)):
            pending.extend(reversed(halves))  # C order: the first half next
            continue
        if halves is None and cost(slab, threads) > budget and not warned:
            warned = True
            warnings.warn(
                f"One task block ({block_bytes / 1024**2:.0f} MB: a shard, or chunks grouped up to the "
                f"shard target) needs about "
                f"{cost(slab, threads) / 1024**2:.0f} MB, more than the {budget / 1024**2:.0f} MB this "
                "write may use. Use smaller shards (shard_target_mb / shards) or chunks.",
                stacklevel=4,
            )
        n_blocks = count_blocks(slab, block)
        progress = _SlabProgress(bar, n_blocks)
        try:
            with PeakMemory() as peak:
                if function:
                    data = source(slab)
                else:
                    data = source[_local(slab, region)]
                if isinstance(data, da.Array):
                    with progress:
                        da.store(data.rechunk(_grid_chunks(slab, block)), _BlockTarget(target, slab),
                                 lock=False, scheduler="threads", num_workers=threads)
                else:
                    _write_cells(target, np.asarray(data), slab, block, threads, progress)
                del data
        except MemoryError:
            data = None
            progress.undo()
            gc.collect()
            if halves is None:
                raise
            pending.extend(reversed(halves))
            first = False
            continue
        if peak.used is not None and peak.used > 0 and not in_memory:
            per_pixel = max(base, 1.25 * peak.used / read_pixels(slab))
        first = False
        completed += n_blocks
        if bar is not None:
            bar.n = start_n + completed
            bar.update(0)  # redrawn as often as the bar allows (not forced: see LOG_PROGRESS_INTERVAL)


def _write_cells(target, data: np.ndarray, slab, block, threads: int, progress: _SlabProgress) -> None:
    """Write ``data`` (the values of ``slab``) one task block at a time, on ``threads`` threads."""
    cells = list(blocks_of(slab, block))

    def one(cell):
        write_task_block(target, cell, data[_local(cell, slab)])
        progress.advance(1)

    if threads > 1 and len(cells) > 1:
        with ThreadPoolExecutor(max_workers=min(threads, len(cells))) as pool:
            list(pool.map(one, cells))
    else:
        for cell in cells:
            one(cell)


# ---- tasks: independent write blocks -----------------------------------------------------------------

def run_tasks(tasks: Iterable, fn: Callable[[Any], Any], *, task_bytes: float,
              num_workers: int | None = None, workers: int | None = None,
              executor: str = "thread", mp_context=None, progress: bool = False,
              desc: str | None = None, unit: str = "block", total: int | None = None,
              on_result: Optional[Callable[[Any, Any], None]] = None) -> None:
    """Run ``fn(task)`` for every task of ``tasks`` in parallel; each computes and writes its own
    whole write blocks (shards, or chunks without shards), so no two tasks write one file. ``on_result(task, result)`` receives what a task returned, as tasks finish.

    ``executor`` is ``"thread"`` or ``"process"`` (``fn`` and the tasks must then pickle; with
    ``mp_context``). At most ``workers`` (default :func:`resolve_workers` of ``num_workers``) run at
    once, and no more than fit in the memory budget at ``task_bytes`` each. The budget is the share
    of the free memory (:func:`memory_budget`) plus the same share of what the tasks hold already
    (see :func:`_memory_for_tasks`), read again every :data:`MEMORY_CHECK_INTERVAL` seconds. The
    estimate ``task_bytes`` is corrected by the peak memory measured (of the worker processes too,
    which are started before the measure, so their own start-up memory is not counted). A task that
    raises ``MemoryError`` is run again later with half as many tasks at once; it raises if it fails
    while it runs alone.
    """
    workers = resolve_workers(num_workers) if workers is None else max(1, int(workers))
    if total is None and hasattr(tasks, "__len__"):
        total = len(tasks)
    bar = new_bar(total, desc, unit) if progress else None
    try:
        if workers == 1:
            for task in tasks:
                result = fn(task)
                if on_result is not None:
                    on_result(task, result)
                if bar is not None:
                    bar.update(1)
            return
        _run_parallel(iter(tasks), fn, float(max(1.0, task_bytes)), workers, executor, mp_context, bar, on_result)
    finally:
        if bar is not None:
            bar.close()


class WorkersUnavailable(RuntimeError):
    """Worker processes could not be started (e.g. from some GUI launchers): the work can run on
    threads instead, since nothing was written yet."""


class WorkerProcessDied(RuntimeError):
    """A worker process ended while it ran a task, most often killed for using more memory than
    the job may (the kernel or Slurm kills it; no ``MemoryError`` is raised). Retrying on threads
    would not help, so the run stops: run it again with fewer workers, smaller shards or more
    memory (a pipeline retries the task)."""


def _warm_up() -> None:
    """A task that does nothing, to start a worker process (see :func:`_start_workers`)."""


def _start_workers(pool: ProcessPoolExecutor, workers: int) -> None:
    """Start the ``workers`` processes of ``pool`` before the memory is measured, so the memory a
    worker holds once started (the interpreter and its imports, 100-250 MB) is not counted as
    memory its tasks use. A pool not yet started spawns one process per task submitted.
    :class:`WorkersUnavailable` if they cannot be started."""
    try:
        for future in [pool.submit(_warm_up) for _ in range(workers)]:
            future.result()
    except Exception as e:
        raise WorkersUnavailable(f"Worker processes could not be started: {e}") from e


def _memory_for_tasks(peak: PeakMemory) -> float:
    """Bytes the tasks of :func:`run_tasks` may hold in all: the budget of the free memory, plus
    the same share of what they hold already. The free memory excludes what the running tasks
    hold, so the budget alone would count it twice. Both are read now, so a task that has not
    allocated its memory yet is still in the free memory, and counted once."""
    held = peak.current()
    budget = memory_budget()
    if held:
        budget += held * _ngff().memory_fraction()
    return budget


def _run_parallel(tasks, fn, task_bytes: float, workers: int, executor: str, mp_context, bar, on_result) -> None:
    process = executor == "process"
    pool = (ProcessPoolExecutor(max_workers=workers, mp_context=mp_context) if process
            else ThreadPoolExecutor(max_workers=workers))
    per_task = task_bytes
    ceiling = workers  # lowered by a MemoryError
    retry: deque = deque()
    running: dict = {}
    most = 1  # most tasks running at once so far
    exhausted = False
    try:
        if process:
            _start_workers(pool, workers)
        with PeakMemory(interval=0.2 if process else 0.05, children=process) as peak:
            budget, checked = _memory_for_tasks(peak), time.monotonic()
            while True:
                now = time.monotonic()
                if now - checked >= MEMORY_CHECK_INTERVAL:
                    budget, checked = _memory_for_tasks(peak), now
                cap = max(1, min(ceiling, int(budget // per_task)))
                # queue a few more than run when every worker may run: they hold no memory yet
                window = 2 * workers if cap >= workers else cap
                while len(running) < window:
                    if retry:
                        task = retry.popleft()
                    elif not exhausted:
                        try:
                            task = next(tasks)
                        except StopIteration:
                            exhausted = True
                            continue
                    else:
                        break
                    alone = not running and cap == 1
                    running[pool.submit(fn, task)] = (task, alone)
                if not running:
                    break
                most = max(most, min(len(running), workers))
                done, _ = wait(running, return_when=FIRST_COMPLETED)
                for future in done:
                    task, alone = running.pop(future)
                    try:
                        result = future.result()
                    except BrokenProcessPool as e:
                        raise WorkerProcessDied(
                            f"A worker process ended while it ran a task, most likely killed for using more "
                            f"memory than this job may ({len(running) + 1} task(s) were running, about "
                            f"{per_task / 1024**2:.0f} MB each). Run it again with fewer workers (-rw), smaller "
                            "shards (shard_target_mb / shards), a lower --memory_fraction or more memory."
                        ) from e
                    except MemoryError:
                        if alone:  # no other task took its memory
                            raise
                        ceiling = max(1, min(ceiling, len(running) + 1) // 2)
                        gc.collect()
                        retry.append(task)
                        continue
                    if on_result is not None:
                        on_result(task, result)
                    if bar is not None:
                        bar.update(1)
                if peak.used is not None and peak.used > 0:
                    per_task = max(task_bytes, 1.25 * peak.used / most)
    finally:
        pool.shutdown(wait=True, cancel_futures=True)
