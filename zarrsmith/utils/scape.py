"""Leica SCAPE acquisitions: the channel names and colours of an OME-TIFF, from the ``.xlif`` of
its ``Metadata`` folder (``MicroReaderManager``'s SCAPE details; micro-reader reads the pixels,
the voxel size and the stage position from the OME-TIFF, which names no channel)."""
import logging
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import List, Optional, Tuple

logger = logging.getLogger("zarrsmith")

#: Leica LUT names, as colours (matplotlib would spell some differently: its ``green`` is dark green).
LUT_COLORS = {
    "Cyan": "00FFFF", "Magenta": "FF00FF", "Yellow": "FFFF00", "Red": "FF0000",
    "Green": "00FF00", "Blue": "0000FF", "Gray": "808080", "Grey": "808080", "White": "FFFFFF",
}


def image_stem(filename: str) -> str:
    """The name of a LAS X OME-TIFF without its suffix: ``'p1 (2).ome.tif'`` -> ``'p1 (2)'``."""
    stripped = re.sub(r"\.(ome\.)?tiff?$", "", filename, flags=re.IGNORECASE)
    return stripped if stripped != filename else Path(filename).stem


def xlif_of(ome_tiff: Path) -> Optional[Path]:
    """``Metadata/<name>.xlif`` next to the OME-TIFF ``ome_tiff``, else an ``.xlif`` there whose name
    contains ``<name>``; ``None`` without a ``Metadata`` folder or a matching file."""
    folder = Path(ome_tiff).parent / "Metadata"
    if not folder.is_dir():
        return None
    stem = image_stem(Path(ome_tiff).name)
    expected = folder / f"{stem}.xlif"
    if expected.is_file():
        return expected
    return next((x for x in sorted(folder.glob("*.xlif")) if stem.lower() in x.name.lower()), None)


def is_scape(path: Path) -> bool:
    """Whether ``path`` is an OME-TIFF that LAS X saved with a SCAPE ``Metadata/*.xlif`` beside it."""
    folder = Path(path).parent / "Metadata"
    return folder.is_dir() and any(folder.glob("*.xlif"))


def channels(ome_tiff: Path) -> Optional[List[Tuple[str, str]]]:
    """``(name, RRGGBB)`` of every channel of the OME-TIFF ``ome_tiff``, from the ``LUTName`` of the
    ``ChannelDescription`` elements of its ``.xlif`` (the name is the LUT's, as LAS X shows it);
    ``None`` without an ``.xlif`` or channels in it."""
    xlif = xlif_of(ome_tiff)
    if xlif is None:
        return None
    try:
        root = ET.parse(xlif).getroot()
    except (OSError, ET.ParseError) as e:
        logger.info("%s: %s; channels as micro-reader gives them.", xlif.name, e)
        return None
    found = []
    for i, ch in enumerate(root.findall(".//ImageDescription/Channels/ChannelDescription")):
        lut = ch.get("LUTName", "").strip()
        found.append((lut or f"Channel {i}", LUT_COLORS.get(lut, "FFFFFF")))
    return found or None
