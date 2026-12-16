import json
import logging
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import dask.array as da
from dask import delayed

from .microscope_manager import MicroscopeManager
from ..utils.axes import UNRECORDED_SCALE_KEY
from ..utils.optional import require
from ..utils.metadata import build_metadata
from ..utils.ome import parse_ome_xml, xml_attr
from ..utils.units import normalize_unit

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


class ViventisManager(MicroscopeManager):
    """
    Reader for Viventis microscope datasets with OME-TIFF and companion .ome XML files.

    This class lazily loads data into a dask array and parses associated OME-XML metadata.
    """

    def __init__(self,
                 path: str,
                 chunks: Optional[Tuple[int, ...]] = None):
        """
        Initialize the ViventisManager.

        Parameters
        ----------
        path : str
            Path to the folder containing the Viventis dataset (including `.ome` and `.tif` files).
        chunks : Tuple[int, ...], optional
            Desired chunk shape for the output Dask array. Defaults to
            :attr:`DEFAULT_CHUNKS` ``(1, 1, 8, 4096, 4096)``.
        """
        super().__init__(path, chunks)
        self.read()

    @staticmethod
    def _plane_files(tiffdata: List[ET.Element]) -> Dict[Tuple[int, int], str]:
        """Map ``(t, c)`` to the TIFF file holding that plane stack."""
        plane_files = {}
        for entry in tiffdata:
            t = xml_attr(entry, "FirstT", int, what="<TiffData>")
            c = xml_attr(entry, "FirstC", int, what="<TiffData>")
            uuid = entry.find(".//{*}UUID")
            if uuid is None:
                raise ValueError(f"<TiffData> for t={t}, c={c} has no <UUID FileName=...>.")
            plane_files[(t, c)] = xml_attr(uuid, "FileName", what="<UUID>")
        return plane_files

    def _parse_metadata(self) -> Dict[str, Any]:
        """
        Parse the companion `.ome` XML metadata file.

        Returns
        -------
        Dict[str, Any]
            Dictionary containing extracted metadata such as size, scales, units, channel info,
            time increment, and TIFF file mapping (``plane_files``).
        """
        companion = next(self.path.glob("*.ome"), None)
        if companion is None:
            raise FileNotFoundError(f"No companion '*.ome' file found in {self.path}.")

        root = ET.parse(companion).getroot()
        px = parse_ome_xml(root)
        return build_metadata(
            size=[(px.size_t, px.size_c, px.size_z, px.size_y, px.size_x)],
            scales=[px.scale_zyx],
            **{UNRECORDED_SCALE_KEY: px.unrecorded_axes},
            units=px.units_zyx,
            channels=px.channels,
            dtype=px.dtype,
            time_increment=px.time_increment,
            time_increment_unit=px.time_increment_unit,
            translations=self._stage_position(px.units_zyx, image_name(self.path, root)),
            plane_files=self._plane_files(px.tiffdata),
        )

    def _settings_file(self) -> Optional[Path]:
        """``STAGE_PositionSettings.json`` of the acquisition (see :func:`settings_file`)."""
        return settings_file(self.path)

    def _stage_position(self, units: Tuple[str, ...], name: Optional[str] = None) -> Optional[Dict[str, float]]:
        """Stage position of this position folder (see :func:`stage_position`)."""
        return stage_position(self.path, units, name)

    def _build_dask_array(self) -> List[da.Array]:
        """
        Lazily construct a dask array for the image data using tifffile and delayed loading.

        Returns
        -------
        List[da.Array]
            A list containing a single Dask array representing the full dataset (level 0).
        """
        t, c, z, y, x = self.metadata["size"][0]
        filenames = self.metadata["plane_files"]
        dtype = self.metadata["dtype"]

        missing = [(ti, ci) for ti in range(t) for ci in range(c) if (ti, ci) not in filenames]
        if missing:
            raise ValueError(f"No TIFF file listed for (t, c) = {missing[:5]}{'...' if len(missing) > 5 else ''}.")

        lazy_imread = delayed(require("tifffile").imread)
        stack = da.stack(
            [
                [
                    da.from_delayed(lazy_imread(str(self.path / filenames[(ti, ci)])), shape=(z, y, x), dtype=dtype)
                    for ci in range(c)
                ]
                for ti in range(t)
            ],
            axis=0,
        ).rechunk(self.chunks)
        return [stack]  # level 0 only
