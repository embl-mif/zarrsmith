"""Dataset readers by microscope, and detection of the reader of a path (CLI and napari)."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from ..utils.remote import is_remote

from .micro_reader_manager import MicroReaderManager
from .scape_manager import ScapeManager
from .zarr_manager import ZarrManager
from .zarr_v04_manager import ZarrV04Manager

#: Readers by microscope name (``zarrsmith convert --microscope``, napari converter). Every
#: microscope is read by :class:`MicroReaderManager`, which adds what zarrsmith reads
#: differently from micro-reader (its ``FormatDetails``, from the path); a file micro-reader
#: cannot read is an error. SCAPE (its geometry is in the ``.xlif``) and Zarr keep their own.
READERS: Dict[str, Any] = {
    "luxendo": MicroReaderManager,
    "opera": MicroReaderManager,
    "viventis": MicroReaderManager,
    "zeiss": MicroReaderManager,
    "evident": MicroReaderManager,
    "zarrv04": ZarrV04Manager,
    "zarr": ZarrManager,
    "scape": ScapeManager,
    "micro-reader": MicroReaderManager,
}

#: Files of formats without their own reader that :class:`MicroReaderManager` reads (lower case).
MICRO_READER_SUFFIXES = (
    ".nd2", ".lif", ".lof", ".lifext", ".xlef", ".xlif", ".xlcf", ".ims", ".oir", ".omp2info", ".oib", ".oif",
    ".dv", ".r3d", ".mrc", ".ics", ".ids", ".klb", ".lsm", ".svs", ".ndpi", ".ndpis", ".scn", ".bif", ".qptiff",
    ".nd", ".companion.ome", ".wpi", ".mlf", ".mrf", ".flex", ".xdce", ".jdce", ".htd", ".c01",
)


def detect_reader(path: str | Path) -> Optional[Tuple[Any, str]]:
    """``(reader, microscope name)`` of the dataset at ``path``, from its layout, or ``None``. The
    reader is the one of :data:`READERS`.

    Zarr stores of both NGFF versions are read by :class:`ZarrManager` (``zarrv04`` names a
    store without ``zarr.json``). Files of other formats micro-reader reads
    (:data:`MICRO_READER_SUFFIXES`) go to :class:`MicroReaderManager`.
    """
    if is_remote(path):  # an OME-Zarr store at a remote address (only Zarr stores are read remotely)
        return ZarrManager, "zarr"
    path = Path(path)
    if path.is_dir():
        if (path / "zarr.json").exists():
            return ZarrManager, "zarr"
        if (path / ".zgroup").exists() or (path / ".zattrs").exists():
            return ZarrManager, "zarrv04"
        if any(path.glob("*.lux.h5")) and any(path.glob("*.xml")):
            return READERS["luxendo"], "luxendo"
        if any(path.glob("*.ome")) and any(path.glob("*.tif")):
            return READERS["viventis"], "viventis"

    suffixes = "".join(path.suffixes).lower()
    if suffixes.endswith(".czi"):
        return READERS["zeiss"], "zeiss"
    if suffixes.endswith(".vsi"):
        return READERS["evident"], "evident"
    if suffixes.endswith((".ome.tif", ".ome.tiff")) or path.suffix.lower() in {".tif", ".tiff"}:
        metadata_dir = path.parent / "Metadata"
        if metadata_dir.exists() and any(metadata_dir.glob("*.xlif")):
            return ScapeManager, "scape"
        return READERS["opera"], "opera"
    if path.name.lower().endswith(MICRO_READER_SUFFIXES):
        return MicroReaderManager, "micro-reader"
    return None
