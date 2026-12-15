"""Can an OME-Zarr image be read as it is, or must it be converted first?

:func:`check_image` reads the metadata only, never the pixels, with the reader every ZarrSmith
command uses (:class:`~zarrsmith.microscope_manager.ZarrManager`), so it takes seconds whatever the
image's size, local or remote. Its verdict:

- ``use``: ZarrSmith reads it as it is (with warnings, e.g. chunks larger than the tiles that will
  read them, which is slower);
- ``convert``: not an OME-Zarr image ZarrSmith reads (not a Zarr store, no OME-NGFF multiscales
  metadata, or metadata it cannot read): ``zarrsmith convert`` writes a copy it reads;
- ``refuse``: converting would not help: a plate, well or bioformats2raw root instead of an image
  (the reasons name an image inside to give instead), a label image, or a resolution level or
  channel that was asked for and that the image does not have.

Pipelines use it to skip the conversion of inputs that are already usable (``zarrsmith check``).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Union

USE, CONVERT, REFUSE = "use", "convert", "refuse"
VERDICTS = (USE, CONVERT, REFUSE)

#: Largest chunk along y or x (voxels) not reported as slow to read, when no tile size is given.
LARGE_CHUNK = 2048


@dataclass
class ImageCheck:
    """What :func:`check_image` found: the verdict, why, and the image's layout (empty unless it was read)."""

    path: str
    verdict: str
    reasons: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    layout: Dict[str, Any] = field(default_factory=dict)

    @property
    def usable(self) -> bool:
        return self.verdict == USE

    def to_dict(self) -> Dict[str, Any]:
        return {"path": self.path, "verdict": self.verdict, "reasons": list(self.reasons),
                "warnings": list(self.warnings), **self.layout}


def _inner_image(group, path: str) -> Optional[str]:
    """The path of the first image inside a plate or well, for the message (``.../A/1/0``)."""
    from .hcs import first_image

    image = first_image(group)
    return f"{str(path).rstrip('/')}/{image.path}" if image is not None and image.path else None


def check_image(path, *, levels: Sequence[int] = (), channels: Sequence[Union[int, str]] = (),
                tile_size: Union[None, float, Dict[str, float]] = None,
                storage_options: Optional[Dict[str, Any]] = None) -> ImageCheck:
    """Check the OME-Zarr image at ``path`` (local, or remote at https://, s3://, gs://).

    ``levels`` and ``channels`` are what a later step will read: resolution levels, and channels by
    index or name (a number is always an index). ``tile_size``, in voxels of the first of ``levels``
    (else level 0), one value or per axis (``{"y": 512, "x": 512}``), is the size of the tiles that
    will read it: y/x chunks larger than that are a warning. Never raises for a bad input: the
    verdict and its reasons say what is wrong.
    """
    from .labels import resolve_channel
    from .ngff import _get_group_ome_attrs
    from .remote import open_group

    path = str(path)
    try:
        group = open_group(path, storage_options=storage_options)
    except Exception as e:  # noqa: BLE001 - any failure to open: not a store ZarrSmith reads
        return ImageCheck(path, CONVERT, [f"not a Zarr store ZarrSmith can open ({type(e).__name__}: {e})"])

    ome = _get_group_ome_attrs(group)
    for kind in ("plate", "well"):
        if kind in ome:
            inner = _inner_image(group, path)
            return ImageCheck(path, REFUSE, [f"an OME-Zarr {kind}, not an image: give one of its images"
                                             + (f", e.g. {inner}" if inner else "")])
    if "bioformats2raw.layout" in ome or "bioformats2raw.layout" in dict(group.attrs):
        return ImageCheck(path, REFUSE, [f"a bioformats2raw folder of images, not an image: give one of them, "
                                         f"e.g. {path.rstrip('/')}/0"])
    if "multiscales" not in ome:
        return ImageCheck(path, CONVERT, ["no OME-NGFF multiscales metadata"])

    from zarrsmith.microscope_manager import ZarrManager

    try:
        md = ZarrManager(path, mode="r", storage_options=storage_options).metadata
    except Exception as e:  # noqa: BLE001
        return ImageCheck(path, CONVERT, [f"ZarrSmith cannot read its metadata ({type(e).__name__}: {e})"])

    axes = str(md["axes"])
    sizes = [tuple(int(v) for v in s) for s in md["size"]]
    chunks = [tuple(int(v) for v in c) for c in md["chunksize"]]
    names = list(md.get("channel_names") or [])
    n_channels = sizes[0][axes.index("c")] if "c" in axes else 1
    layout = {"ngff_version": md.get("ngff_version"), "zarr_format": md.get("zarr_format"), "axes": axes,
              "levels": len(sizes), "shapes": [list(s) for s in sizes], "chunks": [list(c) for c in chunks],
              "shards": md.get("shards"), "dtype": str(md.get("dtype")), "data_type": md.get("data_type"),
              "channel_names": names}
    check = ImageCheck(path, USE, layout=layout)

    if md.get("is_label"):
        check.verdict = REFUSE
        check.reasons.append("a label image, not an intensity image: give the image the labels belong to")
    for level in levels:
        if not 0 <= int(level) < len(sizes):
            check.verdict = REFUSE
            check.reasons.append(f"no resolution level {level}: the image has level"
                                 + (f"s 0 to {len(sizes) - 1}" if len(sizes) > 1 else " 0 only"))
    listed = ", ".join(f"{i}: {n}" for i, n in enumerate(names)) if names else f"0 to {n_channels - 1}"
    for spec in channels:
        try:
            resolve_channel(spec, names, n_channels)
        except ValueError as e:
            check.verdict = REFUSE
            check.reasons.append(f"{str(e).rstrip('.')} (the channels: {listed})")
    if check.verdict == REFUSE:
        return check

    level = int(levels[0]) if levels else 0
    for axis in ("y", "x"):
        if axis not in axes:
            continue
        chunk = chunks[level][axes.index(axis)]
        tile = tile_size.get(axis) if isinstance(tile_size, dict) else tile_size
        limit = int(tile) if tile else LARGE_CHUNK
        if chunk > limit:
            check.warnings.append(f"chunks of {chunk} voxels along {axis} at level {level}, larger than "
                                  + (f"the tiles ({limit})" if tile else f"{LARGE_CHUNK}")
                                  + ": every tile reads whole chunks, which is slower; convert it with smaller "
                                    "chunks (zarrsmith convert -cs) to read it faster")
    return check
