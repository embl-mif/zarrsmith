"""Mosaic readers, and detection of the microscope (layout) of an acquisition."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

from .micro_reader_mosaic_manager import MicroReaderMosaicManager
from .opera_layout import INDEX_NAMES, find_index
from .zarr_mosaic_manager import ZarrMosaicManager, is_zarr_store, zarr_stores

#: Mosaic readers by name (``zarrsmith fuse --microscope``, napari widget): every microscope's
#: acquisition is read by :class:`MicroReaderMosaicManager`, with the layout of its microscope
#: (Zeiss, Harmony, Luxendo) found from the path (:func:`detect_microscope`); folders of
#: OME-Zarr stores by :class:`ZarrMosaicManager`.
MOSAIC_READERS: Dict[str, Any] = {
    "micro-reader": MicroReaderMosaicManager,
    "zarr": ZarrMosaicManager,
}


def mosaic_reader_name(microscope: Optional[str]) -> Optional[str]:
    """The :data:`MOSAIC_READERS` name of an acquisition of ``microscope`` (as
    :func:`detect_microscope` gives it): ``"zarr"`` for OME-Zarr stores, ``"micro-reader"``
    for the others, ``None`` when not recognised."""
    if microscope is None:
        return None
    return "zarr" if microscope == "zarr" else "micro-reader"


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
    """The acquisition was recorded by another microscope than the reader's; ``detected`` is the
    :data:`MOSAIC_READERS` name of its reader."""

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

    ``reader`` is a reader class or a reader (a :class:`MicroReaderMosaicManager` knows its
    ``layout``). A reader of one layout (``LAYOUT``: ``ZarrMosaicManager``, or a
    ``MicroReaderMosaicManager`` asked for one) reads only that microscope;
    :class:`MicroReaderMosaicManager` without one reads them all, except those it cannot place
    (``unplaced_layouts``: OME-Zarr folders). :attr:`WrongReaderError.detected` is the
    :data:`MOSAIC_READERS` name to read ``path`` with."""
    found = detect_microscope(path)
    if found is None:
        return
    layout = getattr(reader, "LAYOUT", None)
    if layout == found:
        return
    if layout is None:
        cls = reader if isinstance(reader, type) else type(reader)
        if not issubclass(cls, MicroReaderMosaicManager) or found not in cls.unplaced_layouts:
            return
        layout = "micro-reader"
    detected = mosaic_reader_name(found)
    raise WrongReaderError(
        f"{path} looks like {found.capitalize()} data, not {layout.capitalize()}: read it with "
        f"{MOSAIC_READERS[detected].__name__} (microscope '{detected}').", detected)
