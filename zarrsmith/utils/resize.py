"""Resize an image or labels to the shape of another pyramid level, one timepoint at a time.

Used where an image made at one level is brought to the others: label pyramids
(:func:`zarrsmith.utils.labels.label_pyramid`) and scripts that write a result at every level
of their input. ``t`` is never resized.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def resize_nearest(array, shape: Sequence[int], axes: str) -> np.ndarray:
    """Nearest-neighbour resize of ``array`` (axes ``axes``) to ``shape``, by voxel centres: output
    voxel ``i`` takes input voxel ``floor((i + 0.5) * n_in / n_out)``. Labels keep their ids; only
    the output is allocated. ``t`` must have the same size in both."""
    array = np.asarray(array)
    shape = tuple(int(n) for n in shape)
    if array.shape == shape:
        return array
    if array.ndim != len(shape) or len(axes) != len(shape):
        raise ValueError(f"Cannot resize an array of shape {array.shape} (axes {axes!r}) to {shape}.")
    index = []
    for ax, n_in, n_out in zip(axes, array.shape, shape):
        if ax == "t":
            if n_in != n_out:
                raise ValueError(f"Different numbers of timepoints ({n_in} vs {n_out}).")
            index.append(np.arange(n_in))
        else:
            idx = np.floor((np.arange(n_out) + 0.5) * n_in / n_out).astype(np.int64)
            index.append(np.minimum(idx, n_in - 1))
    return array[np.ix_(*index)]


def resize_linear(array, shape: Sequence[int], axes: str) -> np.ndarray:
    """Linear resize of ``array`` (axes ``axes``) to ``shape`` as ``float32``, anti-aliased where it
    shrinks, one timepoint at a time."""
    from skimage.transform import resize

    array = np.asarray(array)
    shape = tuple(int(n) for n in shape)
    if array.shape == shape:
        return array.astype(np.float32, copy=False)
    kwargs = dict(order=1, preserve_range=True,
                  anti_aliasing=any(n_out < n_in for n_in, n_out in zip(array.shape, shape)))
    if "t" not in axes:
        return resize(array, shape, **kwargs).astype(np.float32)
    ti = axes.index("t")
    if array.shape[ti] != shape[ti]:
        raise ValueError(f"Different numbers of timepoints ({array.shape[ti]} vs {shape[ti]}).")
    frame_shape = tuple(n for i, n in enumerate(shape) if i != ti)
    return np.stack([resize(np.take(array, t, axis=ti), frame_shape, **kwargs).astype(np.float32)
                     for t in range(array.shape[ti])], axis=ti)
