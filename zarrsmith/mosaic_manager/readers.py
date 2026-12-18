"""Mosaic readers by microscope, and detection of the microscope of an acquisition folder."""
from __future__ import annotations

import functools
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from .micro_reader_mosaic_manager import MicroReaderMosaicManager
from .opera_layout import INDEX_NAMES, find_index
from .zarr_mosaic_manager import ZarrMosaicManager, is_zarr_store, zarr_stores


def layout_reader(layout: str) -> Callable[..., MicroReaderMosaicManager]:
    """:class:`MicroReaderMosaicManager` for the acquisitions of one microscope
    (``layout="zeiss"``, ...), called as the reader classes are: ``reader(path, **options)``."""
    reader = functools.partial(MicroReaderMosaicManager, layout=layout)
    reader.__name__ = f"MicroReaderMosaicManager(layout={layout!r})"
    return reader


#: Mosaic readers by microscope name (``zarrsmith fuse --microscope``, napari widget): every
#: microscope is read by :class:`MicroReaderMosaicManager`, with its layout (``zeiss``,
#: ``opera``, ``luxendo``) or any (``micro-reader``); OME-Zarr stores by :class:`ZarrMosaicManager`.
MOSAIC_READERS: Dict[str, Any] = {
    "luxendo": layout_reader("luxendo"),
    "opera": layout_reader("opera"),
    "zeiss": layout_reader("zeiss"),
    "zarr": ZarrMosaicManager,
    "micro-reader": MicroReaderMosaicManager,
}

#: Files whose tiles :class:`MicroReaderMosaicManager` places (suffixes, lower case).
MICRO_READER_SUFFIXES = (
    ".lif", ".lof", ".lifext", ".xlef", ".xlif", ".xlcf",  # Leica
    ".nd2",  # Nikon
    ".ims",  # Imaris
    ".oir", ".omp2info",  # Olympus / Evident FluoView
    ".companion.ome", ".ome.tif", ".ome.tiff", ".ome.btf",  # OME
    ".wpi", ".mlf", ".mrf", ".flex", ".xdce", ".jdce", ".htd",  # plates
)


class WrongReaderError(ValueError):
    """The acquisition was recorded by another microscope than the reader's (``detected``)."""

    def __init__(self, message: str, detected: str):
        super().__init__(message)
        self.detected = detected


def detect_microscope(path: str | Path) -> Optional[str]:
    """Microscope of the acquisition at ``path``, from its layout, or ``None`` if not recognised.

    * ``"zeiss"``: a ``.czi`` file;
    * ``"opera"``: a Harmony export (``Images/Index.xml``), its ``Images`` folder or the index;
    * ``"luxendo"``: ``*.lux.h5`` files in ``raw/<stack>/``, in ``<stack>/`` or in the folder;
    * ``"zarr"``: an OME-Zarr store, or a folder holding OME-Zarr stores;
    * ``"micro-reader"``: a file of another format micro-reader reads with positions
      (:data:`MICRO_READER_SUFFIXES`: Leica, ND2, Imaris, FluoView, OME, plates).

    Opera is checked first: it takes a few file checks, Luxendo lists folders (slow
    for an Opera ``Images`` folder of thousands of files on a network drive). OME-Zarr
    comes last, so an acquisition folder that also holds converted or fused stores keeps
    its microscope.
    """
    from ..utils.remote import is_remote

    if is_remote(path):  # remote inputs: only OME-Zarr stores are read (raw formats are read locally)
        return "zarr"
    path = Path(path)
    if path.suffix.lower() == ".czi":
        return "zeiss"
    index = find_index(path)
    if index is not None and index.name.lower() in {n.lower() for n in INDEX_NAMES}:
        return "opera"
    if path.is_dir():
        raw = path / "raw" if (path / "raw").is_dir() else path
        if any(raw.glob("*.lux.h5")) or any(raw.glob("*/*.lux.h5")):
            return "luxendo"
        if is_zarr_store(path) or zarr_stores(path):
            return "zarr"
    elif path.name.lower().endswith(MICRO_READER_SUFFIXES):
        return "micro-reader"
    return None


def check_reader(reader: Any, path: str | Path) -> None:
    """Raise :class:`WrongReaderError` when ``path`` is recognised as the acquisition of
    another microscope than the one ``reader`` reads (unrecognised folders pass).

    ``reader`` is a reader class, a reader (a :class:`MicroReaderMosaicManager` knows its
    ``layout``) or one of :data:`MOSAIC_READERS`. A reader of one layout (``LAYOUT``) reads
    only that microscope; :class:`MicroReaderMosaicManager` without one reads them all,
    except those it cannot place (``unplaced_layouts``: OME-Zarr folders)."""
    found = detect_microscope(path)
    if found is None:
        return
    if isinstance(reader, functools.partial):
        layout = reader.keywords.get("layout")
        reader = reader.func
    else:
        layout = getattr(reader, "LAYOUT", None)
    if layout == found:
        return
    if layout is None:
        cls = reader if isinstance(reader, type) else type(reader)
        if not issubclass(cls, MicroReaderMosaicManager) or found not in cls.unplaced_layouts:
            return
        layout = "micro-reader"
    raise WrongReaderError(
        f"{path} looks like {found.capitalize()} data, not {layout.capitalize()}: read it with "
        f"{MOSAIC_READERS[found].__name__} (microscope '{found}').", found)
