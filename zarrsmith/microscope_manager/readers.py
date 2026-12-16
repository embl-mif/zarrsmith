"""Dataset readers by microscope, and detection of the reader of a path (CLI and napari)."""
from __future__ import annotations

import inspect
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Type

from ..utils.remote import is_remote

from .evident_manager import EvidentManager
from .luxendo_manager import LuxendoManager
from .micro_reader_manager import MicroReaderManager
from .microscope_manager import MicroscopeManager
from .opera_manager import OperaManager
from .scape_manager import ScapeManager
from .viventis_manager import ViventisManager
from .zarr_manager import ZarrManager
from .zarr_v04_manager import ZarrV04Manager
from .zeiss_manager import ZeissManager

logger = logging.getLogger("zarrsmith")


def _micro_reader_errors() -> tuple:
    """What a micro-reader read that the microscope's own reader may still read raises."""
    errors = (ImportError, OSError, ValueError, KeyError, IndexError)
    try:
        from micro_reader import MicroReaderError
    except ImportError:
        return errors
    return errors + (MicroReaderError,)


class MicroReaderFirst:
    """The reader of one microscope: :class:`MicroReaderManager`, with what the microscope's
    own reader adds to micro-reader (its ``FormatDetails``), and that own reader (``own``)
    when micro-reader is not installed or cannot read the dataset.

    Called as the readers are, ``reader(path, scene_index=..., chunks=...)``; it returns the
    dataset of whichever reader read it (``dataset.__class__`` says which). Options only the
    own reader takes (e.g. ``scene_name``) go to it directly.
    """

    def __init__(self, own: Type[MicroscopeManager]):
        #: the microscope's own reader
        self.own = own
        self.__name__ = f"MicroReaderManager (else {own.__name__})"
        self.__qualname__ = self.__name__

    def __repr__(self) -> str:
        return f"MicroReaderFirst({self.own.__name__})"

    def __call__(self, path, scene_index: Optional[int] = 0, chunks: Optional[Tuple[int, ...]] = None,
                 **options: Any) -> MicroscopeManager:
        if not options:
            try:
                return MicroReaderManager(path, scene_index=scene_index, chunks=chunks)
            except _micro_reader_errors() as e:
                logger.warning("micro-reader cannot read %s (%s: %s); read with %s.", Path(path).name,
                               type(e).__name__, e, self.own.__name__)
        accepted = inspect.signature(self.own.__init__).parameters
        given = {"scene_index": scene_index, "chunks": chunks, **options}
        return self.own(path, **{k: v for k, v in given.items() if k in accepted})


#: Readers by microscope name (``zarrsmith convert --microscope``, napari converter). The
#: microscopes micro-reader reads go to :class:`MicroReaderFirst` (micro-reader, else the
#: microscope's own reader); SCAPE (its geometry is in the ``.xlif``) and Zarr keep their own.
READERS: Dict[str, Any] = {
    "luxendo": MicroReaderFirst(LuxendoManager),
    "opera": MicroReaderFirst(OperaManager),
    "viventis": MicroReaderFirst(ViventisManager),
    "zeiss": MicroReaderFirst(ZeissManager),
    "evident": MicroReaderFirst(EvidentManager),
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
    reader is the one of :data:`READERS` (micro-reader first for the microscopes it reads).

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
