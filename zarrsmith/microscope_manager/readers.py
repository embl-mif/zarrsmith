"""Dataset readers, and detection of the reader of a path (CLI and napari)."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

from ..utils.remote import is_remote

from .micro_reader_manager import MicroReaderManager
from .zarr_manager import ZarrManager

#: Readers by name (``zarrsmith convert --microscope``, napari converter): every microscope file
#: is read by :class:`MicroReaderManager`, which adds what zarrsmith reads differently from
#: micro-reader (its ``FormatDetails``, from the path: :func:`detect_format`); a file
#: micro-reader cannot read is an error. OME-Zarr stores (NGFF 0.4 and 0.5) by :class:`ZarrManager`.
READERS: Dict[str, Any] = {
    "micro-reader": MicroReaderManager,
    "zarr": ZarrManager,
}

#: Files of formats without details of their own that :class:`MicroReaderManager` reads (lower case).
MICRO_READER_SUFFIXES = (
    ".nd2", ".lif", ".lof", ".lifext", ".xlef", ".xlif", ".xlcf", ".ims", ".oir", ".omp2info", ".oib", ".oif",
    ".dv", ".r3d", ".mrc", ".ics", ".ids", ".klb", ".lsm", ".svs", ".ndpi", ".ndpis", ".scn", ".bif", ".qptiff",
    ".nd", ".companion.ome", ".wpi", ".mlf", ".mrf", ".flex", ".xdce", ".jdce", ".htd", ".c01",
)


def detect_format(path: str | Path) -> Optional[str]:
    """The format of the dataset at ``path``, from its layout, or ``None``: ``"zarr"`` (an
    OME-Zarr store, NGFF 0.4 or 0.5), a microscope whose details zarrsmith adds to
    micro-reader's (``"luxendo"``, ``"viventis"``, ``"zeiss"``, ``"evident"``, ``"scape"``,
    ``"opera"``: any other TIFF), or ``"micro-reader"`` (a file of another format micro-reader
    reads, :data:`MICRO_READER_SUFFIXES`)."""
    from ..utils.scape import is_scape

    if is_remote(path):  # an OME-Zarr store at a remote address (only Zarr stores are read remotely)
        return "zarr"
    path = Path(path)
    if path.is_dir():
        if (path / "zarr.json").exists() or (path / ".zgroup").exists() or (path / ".zattrs").exists():
            return "zarr"
        if any(path.glob("*.lux.h5")) and any(path.glob("*.xml")):
            return "luxendo"
        if any(path.glob("*.ome")) and any(path.glob("*.tif")):
            return "viventis"

    suffixes = "".join(path.suffixes).lower()
    if suffixes.endswith(".czi"):
        return "zeiss"
    if suffixes.endswith(".vsi"):
        return "evident"
    if suffixes.endswith((".ome.tif", ".ome.tiff")) or path.suffix.lower() in {".tif", ".tiff"}:
        return "scape" if is_scape(path) else "opera"
    if path.name.lower().endswith(MICRO_READER_SUFFIXES):
        return "micro-reader"
    return None


def detect_reader(path: str | Path) -> Optional[Tuple[Any, str]]:
    """``(reader, name)`` of the dataset at ``path`` (see :data:`READERS`), or ``None`` when its
    format is not recognised (:func:`detect_format`): ``ZarrManager`` for an OME-Zarr store,
    ``MicroReaderManager`` for everything else."""
    found = detect_format(path)
    if found is None:
        return None
    name = "zarr" if found == "zarr" else "micro-reader"
    return READERS[name], name
