from __future__ import annotations

from typing import Union

import dask.array as da
import numpy as np
import zarr

from .downsampling import SpatialFactor
from .write_image_region import _write_region


def write_label_region(
    root: zarr.Group,
    mode: str,
    data: Union[np.ndarray, da.Array, list[Union[np.ndarray, da.Array]]],
    t: int | slice = slice(None),
    z: int | slice = slice(None),
    y: int | slice = slice(None),
    x: int | slice = slice(None),
    level: int = 0,
    group_name: str = "labels/nuclei",
    downscale_factor: SpatialFactor | None = None,
    aligned: bool = False,
    update_pyramid: bool = True,
    c: int | slice = slice(None),
    num_workers: int | None = None,
    progress: bool = False,
):
    """
    Internal function that writes label data (pyramid or single array) to a zarr group.

    If a single array is provided, the function automatically generates
    the complete pyramid by upsampling and downsampling from the given level.

    Parameters
    ----------
    root : zarr.Group
        The root Zarr group.
    mode : str
        Zarr open mode ("r+", "a", or "w"). Must allow writing.
    data : np.ndarray, da.Array, or list thereof
        Array(s) to write. If a list, each entry corresponds to one resolution level.
        If a single array, pyramid levels will be generated automatically.
    t, z, y, x : int or slice
        Indices/slices for each dimension.
    c : int or slice
        Channels, for a label image that has a channel axis (e.g. labels fused
        one channel at a time); ignored without one.
    level : int
        Pyramid level of the provided `data` if `data` is a single array.
    group_name : str, optional
        Name of the label group inside the root (e.g. "labels/nuclei").
    aligned : bool
        Refuse regions off the shard/chunk grid; see
        :func:`zarrsmith.utils.write_image_region.check_region_aligned`.
    update_pyramid : bool
        ``False`` writes ``level`` only and leaves the other levels untouched (build
        them afterwards with :func:`~zarrsmith.utils.populate_pyramid.populate_pyramid`);
        ``aligned=True`` then checks that level alone. See
        :func:`zarrsmith.utils.write_image_region.write_image_region`.
    num_workers, progress : int or None, bool
        Write threads and progress bar, as in
        :func:`zarrsmith.utils.write_image_region.write_image_region`.
    """
    return _write_region(
        root=root,
        mode=mode,
        data=data,
        selectors={"t": t, "c": c, "z": z, "y": y, "x": x},
        level=level,
        group_name=group_name,
        downscale_factor=downscale_factor,
        expected_data_type="label",
        aligned=aligned,
        update_pyramid=update_pyramid,
        num_workers=num_workers,
        progress=progress,
    )
