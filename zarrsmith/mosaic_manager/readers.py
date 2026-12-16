"""Mosaic readers by microscope, and detection of the microscope of an acquisition folder."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Type

from .luxendo_mosaic_manager import LuxendoMicroReaderMosaicManager
from .micro_reader_mosaic_manager import MicroReaderMosaicManager
from .mosaic import MosaicManager
from .opera_mosaic_manager import INDEX_NAMES, OperaMosaicManager
from .zarr_mosaic_manager import ZarrMosaicManager, is_zarr_store, zarr_stores
from .zeiss_mosaic_manager import ZeissMosaicManager

#: Mosaic readers by microscope name (``zarrsmith fuse --microscope``, napari widget).
MOSAIC_READERS: Dict[str, Type[MosaicManager]] = {
    "luxendo": LuxendoMicroReaderMosaicManager,  # micro-reader, else LuxendoMosaicManager (h5py)
    "opera": OperaMosaicManager,
    "zeiss": ZeissMosaicManager,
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
    index = OperaMosaicManager.find_index(path)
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


def check_reader(reader: Type[MosaicManager], path: str | Path) -> None:
    """Raise :class:`WrongReaderError` when ``path`` is recognised as the acquisition of
    another microscope than ``reader``'s (unrecognised folders pass). A reader of any
    layout (``reads_any_layout``, :class:`MicroReaderMosaicManager`) reads them all, except
    those it cannot place (``unplaced_layouts``: Luxendo, OME-Zarr folders)."""
    found = detect_microscope(path)
    if getattr(reader, "reads_any_layout", False) and found not in getattr(reader, "unplaced_layouts", ()):
        return
    if found is None:
        return
    layout = getattr(reader, "LAYOUT", None)  # a reader of one layout reads only that one
    if layout == found or (layout is None and issubclass(reader, MOSAIC_READERS[found])):
        return
    name = layout or next((k for k, cls in MOSAIC_READERS.items() if issubclass(reader, cls)), reader.__name__)
    raise WrongReaderError(
        f"{path} looks like {found.capitalize()} data, not {name.capitalize()}: read it with "
        f"{MOSAIC_READERS[found].__name__} (microscope '{found}').", found)
