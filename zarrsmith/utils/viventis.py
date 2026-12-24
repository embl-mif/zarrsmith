"""Viventis acquisitions: the stage position of a position folder (``MicroReaderManager``'s
Viventis details; micro-reader reads the pixels and the OME-XML)."""
import json
import logging
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, Optional, Tuple

from .units import normalize_unit

logger = logging.getLogger("zarrsmith")

#: Stage positions of a Viventis acquisition, in its ``Settings`` folder.
STAGE_POSITIONS_FILE = "STAGE_PositionSettings.json"


def settings_file(folder: Path) -> Optional[Path]:
    """``STAGE_PositionSettings.json`` of the acquisition of the position folder ``folder``: in
    ``<acquisition>/Settings``, next to the ``Position N_Settings M`` folders (or inside ``folder``)."""
    folder = Path(folder)
    for parent in (folder.parent, folder):
        candidate = parent / "Settings" / STAGE_POSITIONS_FILE
        if candidate.is_file():
            return candidate
    return None


def image_name(folder: Path, companion: Optional[ET.Element] = None) -> Optional[str]:
    """``Name`` of the image in the companion OME-XML of the position folder ``folder``
    (``"Position 3_Settings 1"``), from its parsed root ``companion`` if given; ``None``
    without one."""
    if companion is None:
        path = next(Path(folder).glob("*.ome"), None)
        try:
            companion = ET.parse(path).getroot() if path is not None else None
        except (OSError, ET.ParseError):
            companion = None
    image = companion.find("{*}Image") if companion is not None else None
    if image is None:
        return None
    return (image.get("Name") or "").strip() or None


def stage_position(folder: Path, units: Tuple[str, ...], name: Optional[str] = None) -> Optional[Dict[str, float]]:
    """Stage position of this position folder, ``{"z", "y", "x"}`` in µm, or ``None``.

    Viventis records the stage position of every position only in the acquisition's
    ``Settings/STAGE_PositionSettings.json`` (the OME-XML has none), as entries with
    ``Name`` (``"Position 3"``), ``PositionX``, ``PositionY`` and ``PositionZ`` in
    micrometres. The entry is matched to the image's name before ``_Settings``
    (``"Position 3_Settings 1"``): ``name``, else the one in the companion OME-XML
    (:func:`image_name`), so a renamed folder keeps its position; the folder name only
    without either. The values are used as given: whether they are the centre or the
    corner of the field, and the stage axis directions, are not stated by the file.
    Without the file or a matching entry the position is unknown.
    """
    settings = settings_file(folder)
    if settings is None:
        return None
    if any(normalize_unit(u) != "micrometer" for u in units):
        logger.warning("Viventis voxel size is not in micrometers (%s): stage position not used.", units)
        return None
    name = name or image_name(folder) or Path(folder).name
    name = re.split(r"_Settings", name, maxsplit=1)[0].strip()
    try:
        entries = json.loads(settings.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        logger.warning("Cannot read %s (%s): stage position not used.", settings, e)
        return None
    for entry in entries if isinstance(entries, list) else []:
        if isinstance(entry, dict) and str(entry.get("Name", "")).strip() == name:
            try:
                position = {ax: float(entry[f"Position{ax.upper()}"]) for ax in "zyx"}
            except (KeyError, TypeError, ValueError):
                logger.warning("Entry %r of %s has no PositionX/Y/Z: stage position not used.", name, settings)
                return None
            logger.info("Stage position of %r from %s: %s", name, settings.name, position)
            return position
    logger.info("No entry %r in %s: stage position not used.", name, settings)
    return None
