"""Tiles read with micro-reader (``pip install micro-reader``): a lazy, picklable array of one
tile, and the files open in this process.

micro-reader's ``File`` and ``Image`` objects cannot be pickled, so a tile holds only what
finds its image again (the path, the options the file was opened with and the index of the
image) and every process opens each file once, when it first reads it.

Worker processes (the fusion's) decode on their own thread (``set_decode_threads(1)``): the
processes are the parallelism. A forked worker never reads a file the parent opened: the
parent's micro-reader threads do not exist in the child, and reading through them hangs
(checked on Linux, 2026-12). It opens the file again, which also replaces micro-reader's
thread pool, so the platform's start method (fork on Linux) is kept and scripts need no
``if __name__ == "__main__"`` guard there.
"""
from __future__ import annotations

import multiprocessing
import os
import threading
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from .optional import require


def transform_plane(plane: np.ndarray, transform: Callable[[np.ndarray], np.ndarray], dtype) -> np.ndarray:
    """``transform(plane)`` (e.g. a flat-field correction, which returns floats) in ``dtype``:
    rounded and clipped to its range for an integer type."""
    dtype = np.dtype(dtype)
    out = transform(plane)
    if np.issubdtype(dtype, np.integer):
        info = np.iinfo(dtype)
        out = np.clip(np.rint(out), info.min, info.max)
    return out.astype(dtype)


#: Files kept open by this module in a process, the least recently read first out. A file
#: past the limit is let go, not closed: a reader that still holds it (a ``MicroscopeManager``,
#: a mosaic reader) reads on, and micro-reader closes its handles once nothing holds it. A file
#: keeps up to about a hundred member files open (the TIFFs of a Harmony plate), so a few files
#: stay well within the usual limit of 1024 open files a process has.
MAX_CACHED_FILES = 4

_lock = threading.Lock()
_files: "OrderedDict[tuple, Any]" = OrderedDict()  # (path, options) -> micro_reader.File
_images: Dict[tuple, Any] = {}  # (path, options, index) -> micro_reader.Image
_pid: Optional[int] = None


def _key(path, options: Mapping[str, Any]) -> tuple:
    return os.path.abspath(str(path)), tuple(sorted(options.items()))


def _forget_parent_files() -> None:
    """In a forked child, drop the files of the parent: their reads would wait forever on
    threads that did not come along with the fork."""
    global _pid
    if _pid != os.getpid():
        _files.clear()
        _images.clear()
        _pid = os.getpid()


def open_file(path: str | Path, options: Optional[Mapping[str, Any]] = None):
    """The micro-reader ``File`` of ``path`` opened with ``options``, opened once per process.

    In a worker process (e.g. of the fusion), micro-reader decodes on the calling thread:
    the processes are the parallelism, as micro-reader recommends. This also replaces the
    thread pool a forked worker inherits without its threads.
    """
    options = dict(options or {})
    with _lock:
        _forget_parent_files()
        key = _key(path, options)
        f = _files.get(key)
        if f is None:
            mr = require("micro_reader")
            if multiprocessing.parent_process() is not None:
                mr.set_decode_threads(1)
            f = _files[key] = mr.open(key[0], **options)
            _let_go_of_old_files()
        else:
            _files.move_to_end(key)
        return f


def _let_go_of_old_files() -> None:
    """Drop the least recently read files past :data:`MAX_CACHED_FILES` (``_lock`` held)."""
    while len(_files) > MAX_CACHED_FILES:
        old, _ = _files.popitem(last=False)
        for k in [k for k in _images if k[:2] == old]:
            del _images[k]


def image_of(path: str | Path, options: Optional[Mapping[str, Any]], index: Mapping[str, int]):
    """The image of ``path`` (opened with ``options``) whose micro-reader index is ``index``."""
    options = dict(options or {})
    file_key = _key(path, options)
    key = file_key + (tuple(sorted(index.items())),)
    with _lock:
        image = _images.get(key) if _pid == os.getpid() else None
        if image is not None and file_key in _files:
            _files.move_to_end(file_key)  # read: the file stays among the recent ones
    if image is None:
        found = open_file(path, options).select(**index)
        if len(found) != 1:
            raise ValueError(f"{path}: {len(found)} images have the index {dict(index)}, expected one.")
        image = found[0]
        with _lock:
            if (file_key in _files) and _pid == os.getpid():  # not let go meanwhile
                _images[key] = image
    return image


def close_file(path: str | Path, options: Optional[Mapping[str, Any]] = None) -> None:
    """Close the file of ``path`` opened with ``options`` in this process, if it is open."""
    key = _key(path, dict(options or {}))
    with _lock:
        f = _files.pop(key, None)
        for k in [k for k in _images if k[:2] == key]:
            del _images[k]
    if f is not None:
        f.close()


class OpenFile:
    """A file opened by a mosaic reader: :meth:`close` closes it (``MosaicManager.close``)."""

    def __init__(self, path: str | Path, options: Optional[Mapping[str, Any]] = None):
        self.path = str(path)
        self.options = dict(options or {})
        self.file = open_file(self.path, self.options)

    def close(self) -> None:
        close_file(self.path, self.options)


class MicroReaderArray:
    """Lazy, picklable view of one resolution level of a whole image read with micro-reader.

    The array of :class:`~zarrsmith.microscope_manager.MicroReaderManager`: ``t c z y x``,
    with numpy-style slicing (``dask.array.from_array`` accepts it). Like
    :class:`MicroReaderTileArray`, it holds no file, so any dask scheduler can use it.
    """

    picklable = True

    def __init__(self, path: str | Path, options: Optional[Mapping[str, Any]], index: Mapping[str, int],
                 level: int, shape, dtype):
        self.path = str(path)
        self.options = dict(options or {})
        self.index = {k: int(v) for k, v in index.items()}
        self.level = int(level)
        self.shape: Tuple[int, ...] = tuple(int(s) for s in shape)
        self.dtype = np.dtype(dtype)
        self.ndim = len(self.shape)

    @property
    def image(self):
        """The micro-reader ``Image`` of this level (the file is opened in this process if needed)."""
        return image_of(self.path, self.options, self.index).resolutions[self.level]

    def __getitem__(self, key) -> np.ndarray:
        return np.asarray(self.image[key]).astype(self.dtype, copy=False)

    def __len__(self) -> int:
        return self.shape[0]

    def __repr__(self) -> str:
        return (f"MicroReaderArray({self.path!r}, {self.index}, level={self.level}, shape={self.shape}, "
                f"dtype={self.dtype})")


class MicroReaderTileArray:
    """Lazy, picklable ``(z, y, x)`` view of one timepoint and channel of an image read with micro-reader.

    It behaves like a read-only array (``shape``, ``dtype``, ``ndim``, numpy-style slicing),
    so ``dask.array.from_array`` and the fusion accept it. A slice reads only the rectangle
    it asks for (micro-reader decodes the storage blocks it overlaps).

    Parameters
    ----------
    path, options
        The file, and the options of ``micro_reader.open`` (e.g. ``{"plates": False}``).
    index
        micro-reader index of the image, e.g. ``{"series": 0, "tile": 3}`` (``Image.index``).
    t, c
        Timepoint and channel of the image (its ``t c z y x`` axes).
    shape, dtype
        ``(z, y, x)`` shape and data type of this view (no file is opened).
    offset
        ``(z, y, x)`` of the first voxel of the view in the image (default ``(0, 0, 0)``):
        a view can be a part of the image, e.g. one timepoint of a tile that moved.
    planes
        ``z`` of the image for every plane of the view, in order, instead of the planes
        from ``offset[0]`` on; ``None`` marks a missing plane, read as zeros (e.g. a plane
        the microscope failed to write).
    transform
        Optional picklable callable applied to every whole plane after reading (e.g. a
        flat-field correction), as in :class:`~zarrsmith.mosaic_manager.TiffStackArray`:
        planes are then always read whole.
    """

    #: Tells ``fuse_tiles(executor="auto")`` that this data can be used in worker processes.
    picklable = True

    def __init__(self, path: str | Path, options: Optional[Mapping[str, Any]], index: Mapping[str, int],
                 t: int, c: int, shape, dtype, offset: Tuple[int, int, int] = (0, 0, 0),
                 planes: Optional[Sequence[Optional[int]]] = None,
                 transform: Optional[Callable[[np.ndarray], np.ndarray]] = None):
        self.path = str(path)
        self.options = dict(options or {})
        self.index = {k: int(v) for k, v in index.items()}
        self.t = int(t)
        self.c = int(c)
        self.shape: Tuple[int, ...] = tuple(int(s) for s in shape)
        if len(self.shape) != 3:
            raise ValueError(f"shape {self.shape} is not (z, y, x).")
        self.dtype = np.dtype(dtype)
        self.ndim = 3
        self.offset = tuple(int(o) for o in offset)
        if len(self.offset) != 3:
            raise ValueError(f"offset {self.offset} is not (z, y, x).")
        self.planes = None if planes is None else [None if p is None else int(p) for p in planes]
        if self.planes is not None and len(self.planes) != self.shape[0]:
            raise ValueError(f"shape {self.shape} does not match {len(self.planes)} plane(s).")
        self.transform = transform
        ny, nx = self.shape[1:]
        # whole planes when they are small (most camera tiles), else blocks of a plane
        whole = ny * nx <= 4096 * 4096 or transform is not None
        self.chunks = (1, ny, nx) if whole else (1, min(ny, 2048), min(nx, 2048))
        self._ready: Optional[Tuple[int, np.ndarray]] = None  # plane read ahead by prefetch()

    def prefetch(self, z: int) -> None:
        """Read plane ``z`` ahead, whole (e.g. in a thread, for many tiles at once, as napari's
        mosaic view does). The next read of this view uses it, or drops it if it asks for more."""
        self._ready = (z, self._read(z, z + 1, 0, self.shape[1], 0, self.shape[2])[0])

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_ready"] = None
        return state

    def _image_z(self, z: int) -> Optional[int]:
        return self.offset[0] + z if self.planes is None else self.planes[z]

    def _read(self, z0: int, z1: int, y0: int, y1: int, x0: int, x1: int) -> np.ndarray:
        """Planes ``z0:z1`` of the view, rows ``y0:y1`` and columns ``x0:x1``."""
        if self.transform is not None:  # whole planes, cropped once corrected
            ry, rx = (0, self.shape[1]), (0, self.shape[2])
        else:
            ry, rx = (y0, y1), (x0, x1)
        out = np.zeros((z1 - z0, ry[1] - ry[0], rx[1] - rx[0]), self.dtype)
        wanted = [self._image_z(z) for z in range(z0, z1)]
        read = [False] * len(wanted)
        start = 0
        while start < len(wanted):  # runs of consecutive planes of the image, one read each
            if wanted[start] is None:
                start += 1
                continue
            stop = start + 1
            while stop < len(wanted) and wanted[stop] is not None and wanted[stop] == wanted[stop - 1] + 1:
                stop += 1
            oy, ox = self.offset[1:]
            out[start:stop] = np.asarray(self.image.read(
                t=self.t, c=self.c, z=slice(wanted[start], wanted[start] + stop - start),
                y=slice(ry[0] + oy, ry[1] + oy), x=slice(rx[0] + ox, rx[1] + ox)))
            read[start:stop] = [True] * (stop - start)
            start = stop
        if self.transform is not None:
            for k, done in enumerate(read):
                if done:
                    out[k] = transform_plane(out[k], self.transform, self.dtype)
            out = out[:, y0:y1, x0:x1]
        return out

    @property
    def image(self):
        """The micro-reader ``Image`` (the file is opened in this process if needed)."""
        return image_of(self.path, self.options, self.index)

    def __getitem__(self, key) -> np.ndarray:
        key = key if isinstance(key, tuple) else (key,)
        if any(k is Ellipsis for k in key):
            i = key.index(Ellipsis)
            key = key[:i] + (slice(None),) * (3 - len(key) + 1) + key[i + 1:]
        if len(key) > 3:
            raise IndexError(f"too many indices for a (z, y, x) array: {key}")
        key = key + (slice(None),) * (3 - len(key))
        spans, picks, drop = [], [], []
        for axis, (k, n) in enumerate(zip(key, self.shape)):
            if isinstance(k, (int, np.integer)):
                i = range(n)[k]  # IndexError when out of range, as numpy
                spans.append((i, i + 1))
                picks.append(slice(None))
                drop.append(axis)
            elif isinstance(k, slice):
                r = range(n)[k]
                if len(r) == 0:
                    spans.append((0, 0))
                    picks.append(slice(None))
                else:
                    lo, hi = min(r[0], r[-1]), max(r[0], r[-1]) + 1
                    spans.append((lo, hi))
                    picks.append(slice(None) if r.step == 1 else np.asarray(r) - lo)
            else:
                values = np.arange(n)[k]
                if values.ndim != 1:
                    raise IndexError(f"only 1-D index arrays are supported, got {k!r}")
                lo, hi = (int(values.min()), int(values.max()) + 1) if values.size else (0, 0)
                spans.append((lo, hi))
                picks.append(values - lo)
        ready, self._ready = self._ready, None
        if any(hi <= lo for lo, hi in spans):
            block = np.empty(tuple(hi - lo for lo, hi in spans), self.dtype)
        elif ready is not None and spans[0] == (ready[0], ready[0] + 1):
            (y0, y1), (x0, x1) = spans[1:]
            block = ready[1][None, y0:y1, x0:x1]
        else:
            block = self._read(*spans[0], *spans[1], *spans[2])
        for axis, pick in enumerate(picks):
            if not (isinstance(pick, slice) and pick == slice(None)):
                block = block[(slice(None),) * axis + (pick,)]
        return block.reshape([s for a, s in enumerate(block.shape) if a not in drop]) if drop else block

    def __len__(self) -> int:
        return self.shape[0]

    def __repr__(self) -> str:
        return (f"MicroReaderTileArray({self.path!r}, {self.index}, t={self.t}, c={self.c}, shape={self.shape}, "
                f"dtype={self.dtype})")
