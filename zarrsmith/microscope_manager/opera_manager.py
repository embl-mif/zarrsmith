import re
import threading
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import dask.array as da
import numpy as np
import zarr

from .microscope_manager import MicroscopeManager
from ..utils.axes import UNRECORDED_SCALE_KEY, to_tczyx
from ..utils.optional import require
from ..utils.metadata import ChannelInfo, build_metadata, scale_for_level
from ..utils.ome import parse_ome_xml
from ..utils.translation import pyramid_translations
from ..utils.units import normalize_unit


def tiff_levels(path, chunks=None) -> List[da.Array]:
    """Every resolution level stored in the TIFF at ``path`` (its first series), as lazy ``t c z y x``
    dask arrays, full resolution first: e.g. the binned levels of a Harmony stitched OME-TIFF.

    tifffile reads the header of every page to list them, thousands of small reads spread over
    the file: minutes on a slow connection to a file server. The levels an OME-TIFF declares
    (:func:`_declared_levels`) need its first page only; the others are then listed with the
    first pixels read. ``chunks`` is the ``(t, c, z, y, x)`` chunk shape."""
    declared = _declared_levels(path)
    if declared:
        stored = _StoredLevels(path)
        levels = [TiffLevelArray(stored, n, shape, dtype) for n, (shape, dtype) in enumerate(declared)]
        # with meta, as dask otherwise reads an empty block to know the kind of array
        return [da.from_array(level, chunks=MicroscopeManager._normalize_chunks(chunks, level.shape),
                              asarray=False, fancy=False, meta=np.empty((0,) * level.ndim, level.dtype))
                for level in levels]
    levels = [to_tczyx(da.from_zarr(arr), axes) for arr, axes in _open_levels(path)]
    return [arr.rechunk(MicroscopeManager._normalize_chunks(chunks, arr.shape), method="tasks") for arr in levels]


def _open_levels(path) -> List[Tuple[zarr.Array, str]]:
    """``(array, axes)`` of every level of the first series of the TIFF at ``path`` (reads every page header)."""
    with require("tifffile").TiffFile(path) as tif:
        zgroup = zarr.open(tif.aszarr(), mode="r")
        if isinstance(zgroup, zarr.Array):
            return [(zgroup, tif.series[0].axes.lower())]
        return [(zgroup[str(i)], tif.series[0].levels[i].axes.lower()) for i in range(len(zgroup))]


def _declared_levels(path) -> Optional[List[Tuple[Tuple[int, ...], np.dtype]]]:
    """``(t c z y x shape, dtype)`` of every level of the OME-TIFF at ``path``, from its OME-XML and its
    first page. ``None`` when these may not tell what tifffile finds: no OME-XML, several images,
    planes in other files, several samples per pixel, split dimensions (``Modulo``)."""
    with require("tifffile").TiffFile(path) as tif:
        xml = tif.ome_metadata
        if not xml or "modulo" in xml.lower():
            return None
        root = ET.fromstring(xml)
        pixels = root.findall("{*}Image/{*}Pixels")
        if len(pixels) != 1 or pixels[0].find("{*}TiffData") is None:
            return None
        files = {uuid.text for uuid in pixels[0].findall("{*}TiffData/{*}UUID")}
        if files - {root.get("UUID")}:
            return None
        t, c, z, y, x = (int(pixels[0].get(f"Size{axis}", 0)) for axis in "TCZYX")
        first = tif.pages[0]
        if first.shape != (y, x) or not t * c * z:  # a page is one y x plane
            return None
        pages = [first, *(first.pages or ())]  # the sub-IFDs of a page are its coarser levels
        if any(page.ndim != 2 for page in pages):
            return None
        return [((t, c, z, *page.shape), page.dtype) for page in pages]


class _StoredLevels:
    """The levels of the TIFF at ``path``, opened once, when the first pixels are read. Picklable:
    a worker process opens them again."""

    def __init__(self, path):
        self.path = str(path)
        self._lock = threading.Lock()
        self._levels: Optional[List[Tuple[zarr.Array, str]]] = None

    def __reduce__(self):
        return type(self), (self.path,)

    def __getitem__(self, level: int) -> Tuple[zarr.Array, str]:
        with self._lock:
            if self._levels is None:
                self._levels = _open_levels(self.path)
        return self._levels[level]


class TiffLevelArray:
    """Lazy, picklable ``t c z y x`` view of one level of a TIFF (``dask.array.from_array`` accepts it)."""

    ndim = 5

    def __init__(self, stored: _StoredLevels, level: int, shape, dtype):
        self.stored = stored
        self.level = int(level)
        self.shape: Tuple[int, ...] = tuple(int(s) for s in shape)
        self.dtype = np.dtype(dtype)

    def __getitem__(self, key) -> np.ndarray:
        """``key``: one integer or slice per axis, as dask asks for."""
        array, axes = self.stored[self.level]
        sizes = dict(zip(axes, array.shape))
        if tuple(sizes.get(axis, 1) for axis in "tczyx") != self.shape:
            raise ValueError(f"{self.stored.path}: level {self.level} is stored as {axes} {array.shape}, "
                             f"its OME-XML says tczyx {self.shape}.")
        # axes of size 1 are not stored: read the others, put all five in order, then index those of size 1
        key = dict(zip("tczyx", key))
        integers = [axis for axis, k in key.items() if isinstance(k, (int, np.integer))]
        block = np.asarray(array[tuple(slice(key[a], key[a] + 1) if a in integers else key[a] for a in axes)])
        kept = [axis for axis in "tczyx" if axis in axes]
        block = block.transpose([axes.index(axis) for axis in kept])
        block = block[tuple(slice(None) if axis in axes else None for axis in "tczyx")]
        block = block[tuple(0 if axis in integers else slice(None) if axis in axes else k for axis, k in key.items())]
        return block.astype(self.dtype, copy=False)


def _index_colors(path) -> Dict[str, str]:
    """``{channel name: "#RRGGBB"}`` of Harmony's ``index.xml`` next to the stitched TIFF at ``path``
    (empty without it). Only its start is read: the list of every image follows the channels."""
    index = Path(path).with_name("index.xml")
    colors: Dict[str, str] = {}
    try:
        with open(index, "rb") as f:
            for event, node in ET.iterparse(f, events=("start", "end")):
                tag = node.tag.rpartition("}")[2]
                if tag == "Images":
                    break
                if event == "end" and tag == "Entry":
                    name, color = node.findtext("{*}ChannelName"), node.findtext("{*}ChannelColor")
                    if name and color and re.fullmatch("#[0-9A-Fa-f]{6}", color.strip()):
                        colors[name] = color.strip()
    except (OSError, ET.ParseError):
        pass  # no index, or not a readable one
    return colors


def harmony_channels(path, xml: str, channels: List[ChannelInfo]) -> List[ChannelInfo]:
    """``channels``, read from the OME-XML ``xml`` of the TIFF at ``path``, with the colors shown in Harmony.

    Harmony writes the red of every color as 0 in the OME-XML of its stitched images (orange
    becomes green). The right colors are in the ``index.xml`` it writes next to them. Without it,
    the OME-XML's are kept, but for black: a color that only had red."""
    if not re.search(r'Manufacturer="(Revvity|PerkinElmer)', xml, re.IGNORECASE):
        return channels
    colors = _index_colors(path)
    return [ChannelInfo(ch.name, colors.get(ch.name) or ("FF0000" if ch.color == "000000" else ch.color))
            for ch in channels]


class OperaManager(MicroscopeManager):
    """
    Manager for reading Opera (PerkinElmer Opera Phenix) pyramidal OME-TIFF datasets.

    This class reads and parses OME-XML metadata embedded in the TIFF file.
    """

    def __init__(self,
                 path: str,
                 chunks: Optional[Tuple[int, ...]] = None):
        """
        Initialize the OperaManager with the given file path.

        Parameters
        ----------
        path : str
            Path to the Opera pyramidal OME-TIFF file.
        chunks : tuple of int, optional
            Chunk sizes for Dask arrays in TCZYX order. Defaults to
            :attr:`DEFAULT_CHUNKS` ``(1, 1, 8, 4096, 4096)``.
        """
        super().__init__(path, chunks)
        self.read()

    def _parse_metadata(self) -> Dict[str, Any]:
        """
        Parse OME-XML metadata embedded in the pyramidal OME-TIFF file.

        Returns
        -------
        dict
            Metadata dictionary containing size, scales, units, channel info, dtype, and axes.
        """
        with require("tifffile").TiffFile(self.path) as tif:
            xml_string = tif.ome_metadata
        if not xml_string:
            raise ValueError(f"{self.path} does not contain OME-XML metadata.")

        px = parse_ome_xml(xml_string, color_format="auto")
        return build_metadata(
            size=[(px.size_t, px.size_c, px.size_z, px.size_y, px.size_x)],
            scales=[px.scale_zyx],
            **{UNRECORDED_SCALE_KEY: px.unrecorded_axes},
            units=px.units_zyx,
            translations=self._stage_position(px.units_zyx),
            channels=harmony_channels(self.path, xml_string, px.channels),
            dtype=px.dtype,
            time_increment=px.time_increment,
            time_increment_unit=px.time_increment_unit,
        )

    def _stage_position(self, units) -> Optional[Dict[str, float]]:
        """Position of the stitched image in µm, from the export's raw ``Images/Index.xml``.

        The stitched OME-TIFF records no stage position. See
        :func:`~zarrsmith.mosaic_manager.opera_mosaic_manager.stitched_position`;
        ``None`` (no position) when the index is not where Harmony puts it.
        """
        from ..mosaic_manager.opera_mosaic_manager import stitched_position

        if any(normalize_unit(u) != "micrometer" for u in units):
            return None
        return stitched_position(self.path)

    def _build_dask_array(self) -> List[da.Array]:
        """
        Load pyramid levels from the pyramidal OME-TIFF and convert them to Dask arrays.

        The per-level ``size`` and ``scales`` entries of :attr:`metadata` are
        updated to match the levels found in the file.

        Returns
        -------
        list of dask.array.Array
            List of Dask arrays, each corresponding to a pyramid level, normalized to TCZYX axes order.
        """
        base_scale = self.metadata["scales"][0]
        base_tc, base_zyx = self.metadata["size"][0][:2], self.metadata["size"][0][2:]

        data_levels, sizes, scales = [], [], []
        for arr in tiff_levels(self.path, self.chunks):
            level_zyx = arr.shape[2:]
            scales.append(scale_for_level(base_scale, base_zyx, level_zyx))
            sizes.append(tuple(base_tc) + tuple(level_zyx))
            data_levels.append(arr)

        self.metadata["scales"] = scales
        self.metadata["size"] = sizes
        # Harmony (Acapella) bins its pyramid levels: each pixel is the mean of a 2x2 block in
        # Y/X (rounded half up), Z is kept. So they follow the NGFF 0.6 convention for averaged
        # levels: each axis moves by half its pixel growth, (s_k - s0) / 2, from an origin of 0
        # when the position is unknown. The scales come from the shape ratios, so Z (factor 1)
        # does not move.
        translations = self.metadata.get("translations")
        if len(scales) > 1:
            self.metadata["translations"] = pyramid_translations(
                translations[0] if translations else None, scales[0], scales, self.metadata["axes"], "mean"
            )
            self.metadata["downsampling_method"] = "mean"
        elif translations:
            self.metadata["translations"] = [dict(translations[0])]
        return data_levels
