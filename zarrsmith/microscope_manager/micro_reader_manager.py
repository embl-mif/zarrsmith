"""Any format micro-reader reads (``pip install micro-reader``), as one image."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import dask.array as da

from .microscope_manager import MicroscopeManager
from ..utils.axes import UNRECORDED_SCALE_KEY
from ..utils.colors import parse_channel_color
from ..utils.metadata import ChannelInfo, build_metadata
from ..utils.micro_reader import MicroReaderArray, OpenFile
from ..utils.optional import require
from ..utils.translation import pyramid_translations

logger = logging.getLogger("zarrsmith")


def _micrometres(quantity) -> float:
    return float(quantity.to("micrometer").value)


class MicroReaderManager(MicroscopeManager):
    """One image of any file micro-reader reads, as a lazy multiscale dataset.

    For the formats without a dedicated reader: Nikon ND2, Leica LIF/LOF/XLEF, Imaris,
    Olympus OIR/OIB/OIF, DeltaVision, MRC, ICS, KLB, Micro-Manager, MetaMorph, the
    whole-slide TIFFs (SVS, NDPI, ...) and the plate formats. A file holds one or more
    images (micro-reader's ``f.images``: series, wells and fields, ...), listed in
    :attr:`scenes`; one is loaded at a time, like the scenes of
    :class:`~zarrsmith.microscope_manager.ZeissManager`.

    * pyramid: every resolution level the file stores (``image.resolutions``);
    * tiles: placed on one canvas (micro-reader's ``tiles="mosaic"``, not blended) for
      the formats that can (CZI, Leica, FluoView tiling sets, BigDataViewer); for the
      others every tile is its own image (fuse them with ``zarrsmith fuse``);
    * metadata: pixel sizes, channel names and colours, time step and the position of the
      first pixel, as micro-reader gives them. A size the file does not record is 1 and
      marked as unrecorded; a missing position writes no translation.

    The formats zarrsmith has its own reader for get what that reader finds and micro-reader
    does not (:attr:`details`): a Zeiss ``.czi`` the experiment's time interval (as
    ``ZeissManager``), and with micro-reader 0.7.2 its position in ZEN's pixel frame with the
    focus as ``z`` (later versions give the stage reading with the focus); an Evident
    ``.vsi`` cellSens' stage position (slideio, else micro-reader's ``stage_position``), without
    the slide photograph as a scene (``EvidentManager``); a Harmony stitched OME-TIFF its binned
    pyramid and the position of its fields (``OperaManager``); a Viventis position its stage
    position (``ViventisManager``).

    Parameters
    ----------
    path : str
        The file (or the folder, for formats that are one, e.g. a Harmony export).
    scene_index : int, optional
        The image to load (see :attr:`scenes`). Default: the first one.
    chunks : tuple of int, optional
        ``(t, c, z, y, x)`` chunk shape of the dask arrays.
    tiles : str
        ``"mosaic"`` (default) or ``"separate"``, as ``micro_reader.open``.
    """

    def __init__(self, path, scene_index: Optional[int] = 0, chunks: Optional[Tuple[int, ...]] = None,
                 tiles: str = "mosaic"):
        super().__init__(path, chunks)
        #: what the dedicated reader of the format reads and micro-reader does not
        self.details = details_for(self.path)
        self.options: Dict[str, Any] = {"tiles": tiles, **self.details.options}
        opened = self._open_file(tiles)
        self._open_files.append(opened)
        self.file = opened.file
        self.images = self.details.images(self, list(self.file.images))
        if not self.images:
            raise ValueError(f"{self.path.name}: micro-reader finds no image in it.")
        #: name of every image of the file, in the order of ``scene_index``
        self.scenes = [im.name or f"image {n}" for n, im in enumerate(self.images)]
        if len(self.scenes) > 1:
            logger.info("%d images: %s. Rerun `read(scene_index)` to load another one.", len(self.scenes),
                        self.scenes[:10] + (["..."] if len(self.scenes) > 10 else []))
        self.read(scene_index=0 if scene_index is None else scene_index)

    def _open_file(self, tiles: str) -> OpenFile:
        """Open :attr:`path` with micro-reader, retrying what its formats can refuse: tiles of a
        format that cannot place them (one image per tile then), and a file of a multi-file
        OME set whose other files are not there (e.g. the stitched OME-TIFF of Harmony, whose
        OME-XML names the raw planes): the file alone then."""
        mr = require("micro_reader")
        try:
            return OpenFile(self.path, self.options)
        except mr.UnsupportedFormatError:
            if tiles != "mosaic":
                raise
            self.options = {**self.options, "tiles": "separate"}
            return self._open_file("separate")
        except mr.CorruptFileError as e:
            if self.options.get("multifile") is False:
                raise
            logger.info("%s: %s; read on its own.", self.path.name, e)
            self.options = {**self.options, "multifile": False}
            return OpenFile(self.path, self.options)

    def read(self, scene_index: Optional[int] = None) -> None:
        """Load image ``scene_index`` of the file (default: the one loaded) into ``data`` and ``metadata``."""
        if scene_index is None:
            scene_index = getattr(self, "scene_index", 0)
        if not 0 <= scene_index < len(self.images):
            raise ValueError(f"Invalid scene index {scene_index}, only {len(self.images)} images available: "
                             f"{self.scenes[:10]}")
        self.scene_index = int(scene_index)
        self.scene_name = self.scenes[self.scene_index]
        self.image = self.images[self.scene_index]
        if self.image.axes != "tczyx":
            raise ValueError(f"{self.scene_name}: axes {self.image.axes!r}, expected 'tczyx'.")
        # the metadata describes the levels
        self.data = self._build_dask_array()
        self.metadata = self._parse_metadata()

    def _build_dask_array(self) -> List[da.Array]:
        """One ``t c z y x`` dask array per stored resolution level."""
        levels = []
        for n, level in enumerate(self.image.resolutions):
            array = MicroReaderArray(self.path, self.options, self.image.index, n, level.shape, level.dtype)
            chunks = self._normalize_chunks(self.chunks, level.shape)
            levels.append(da.from_array(array, chunks=chunks, asarray=False, fancy=False,
                                        name=f"micro-reader-{self.path.name}-{self.scene_index}-{n}"))
        return levels

    def _parse_metadata(self) -> Dict[str, Any]:
        image = self.image
        md = image.metadata
        resolutions = image.resolutions
        scales, unrecorded = [], set()
        for level in resolutions:
            sizes = level.metadata.pixel_sizes
            scale = []
            for axis in "zyx":
                if axis in sizes:
                    scale.append(_micrometres(sizes[axis]))
                else:
                    scale.append(1.0)
                    unrecorded.add(axis)
            scales.append(tuple(scale))
        position = {a: _micrometres(q) for a, q in md.position.items() if a in "zyx"} or None
        position = self.details.position(self, position, scales[0])
        step = md.pixel_sizes.get("t")
        interval = float(step.to("second").value) if step is not None else 1.0
        interval = self.details.time_increment(self, interval)
        channels = self.details.channels(self, [ChannelInfo(ch.name or f"C{c}", ch.color)
                                                for c, ch in enumerate(md.channels)])
        extra: Dict[str, Any] = {}
        method = self.details.downsampling if len(self.data) > 1 else None
        if method:  # the levels of the file sit where their method puts them (NGFF 0.6)
            translations = pyramid_translations(position, scales[0], scales, "tczyx", method)
            extra["downsampling_method"] = method
        else:
            translations = position
        return build_metadata(
            size=[tuple(level.shape) for level in self.data],
            scales=scales,
            units=("micrometer",) * 3,
            channels=channels,
            dtype=image.dtype,
            time_increment=interval if interval > 0 else 1.0,
            time_increment_unit="s",
            translations=translations,
            **{UNRECORDED_SCALE_KEY: tuple(a for a in "zyx" if a in unrecorded)},
            **extra,
        )


# ---------------------------------------------------------------------------
# what the dedicated readers read and micro-reader does not
# ---------------------------------------------------------------------------

class FormatDetails:
    """What the dedicated reader of a format reads and micro-reader does not. The base class
    changes nothing (formats without a dedicated reader, or where the two agree)."""

    #: options of ``micro_reader.open`` the format needs
    options: Dict[str, Any] = {}
    #: how the format's coarser levels were made (``"mean"``: binned), which places them
    downsampling: Optional[str] = None

    def images(self, m: MicroReaderManager, images: List[Any]) -> List[Any]:
        """The images listed as scenes."""
        return images

    def position(self, m: MicroReaderManager, position: Optional[Dict[str, float]],
                 scale: Tuple[float, ...]) -> Optional[Dict[str, float]]:
        """Position (µm) of voxel ``[0, 0, 0]``; ``position`` is micro-reader's."""
        return position

    def time_increment(self, m: MicroReaderManager, interval: float) -> float:
        """Seconds between timepoints; ``interval`` is micro-reader's."""
        return interval

    def channels(self, m: MicroReaderManager, channels: List[ChannelInfo]) -> List[ChannelInfo]:
        """Channel names and colours; ``channels`` are micro-reader's."""
        return channels


class CziDetails(FormatDetails):
    """The position of the scene: micro-reader's (the stage reading, with the focus as ``z``),
    when it gives all three axes (after micro-reader 0.7.2). micro-reader 0.7.2 gives no
    ``z``, and no position for a scene stitched in ZEN: the position is then
    :class:`~zarrsmith.microscope_manager.ZeissManager`'s (ZEN's pixel frame, with the
    lowest ``FocusPosition`` of the scene's first plane as ``z``; aicspylibczi), or
    micro-reader's without aicspylibczi. And the interval of the experiment (micro-reader
    measures it, or has none)."""

    options = {"plates": False}  # the scenes of a plate stay scenes

    def images(self, m, images):
        """The first phase of every scene (micro-reader lists every phase, e.g. Airyscan's)."""
        first = min((im.index["phase"] for im in images if "phase" in im.index), default=None)
        return [im for im in images if im.index.get("phase", first) == first] or images

    def position(self, m, position, scale):
        if position and set("zyx") <= set(position):
            return position
        # micro-reader 0.7.2 (remove with it)
        from ..utils.czi import scene_position

        series = sorted({im.index["series"] for im in m.file.images if "series" in im.index})
        current = m.image.index.get("series", 0)
        rank = series.index(current) if current in series else 0  # ZeissManager counts scenes in file order
        return scene_position(m.path, rank, scale) or position

    def time_increment(self, m, interval):
        from ..utils.czi import czi_interval, read_metadata_xml

        return czi_interval(read_metadata_xml(m.path))


class VsiDetails(FormatDetails):
    """As :class:`~zarrsmith.microscope_manager.EvidentManager`: cellSens' stage position of
    the scene, and the slide photograph (``macro``) is not a scene. The position is read with
    slideio when it is installed (as ``EvidentManager``: also the stage ``z`` of a multi-tile
    acquisition), else it is micro-reader's ``metadata.stage_position`` (after 0.7.2: the same
    ``x`` and ``y``, no ``z``)."""

    def images(self, m, images):
        return [im for im in images if im.name != "macro"] or images

    def position(self, m, position, scale):
        from .evident_manager import vsi_stage_position

        try:
            found = vsi_stage_position(m.path, m.scene_index)
        except ImportError:
            found = None
        if found:
            return found
        stage = getattr(m.image.metadata, "stage_position", None) or {}
        if {"y", "x"} <= set(stage):
            return {a: _micrometres(stage[a]) for a in "zyx" if a in stage}
        if found is None:
            logger.info("No stage position for %s (micro-reader records none, slideio is not installed "
                        "or finds none).", m.path.name)
        return position


class HarmonyStitchedDetails(FormatDetails):
    """As :class:`~zarrsmith.microscope_manager.OperaManager` for a TIFF: its levels are
    binned (Harmony bins its stitched images 2 x 2 in Y/X), the position of the fields
    comes from the raw index of the export, for a stitched image, and the channel colours
    are the ones Harmony shows (:func:`~zarrsmith.microscope_manager.opera_manager.harmony_channels`)."""

    downsampling = "mean"

    def channels(self, m, channels):
        from .opera_manager import harmony_channels

        with require("tifffile").TiffFile(m.path) as tif:
            xml = tif.ome_metadata
        if not xml:
            return channels
        # as RRGGBB, which harmony_channels compares (micro-reader writes #RRGGBB)
        return harmony_channels(m.path, xml, [ChannelInfo(ch.name, parse_channel_color(ch.color, c))
                                              for c, ch in enumerate(channels)])

    def position(self, m, position, scale):
        from ..mosaic_manager.opera_mosaic_manager import stitched_position

        return stitched_position(m.path) or position


class ViventisDetails(FormatDetails):
    """As :class:`~zarrsmith.microscope_manager.ViventisManager`: the stage position of the
    position folder, from the acquisition's ``Settings/STAGE_PositionSettings.json``."""

    def position(self, m, position, scale):
        from .viventis_manager import stage_position

        folder = m.path if m.path.is_dir() else m.path.parent
        return stage_position(folder, ("micrometer",) * 3) or position


def details_for(path: Path) -> FormatDetails:
    """The :class:`FormatDetails` of the file at ``path``, from the reader zarrsmith would use."""
    from .readers import detect_reader

    path = Path(path)
    found = detect_reader(path)
    if (found is None or found[1] == "micro-reader") and path.is_file():
        # e.g. the companion file of a Viventis position: the folder says which
        found = detect_reader(path.parent) or found
    name = found[1] if found else None
    if name == "zeiss":
        return CziDetails()
    if name == "evident":
        return VsiDetails()
    if name == "opera" and path.name.lower().endswith((".ome.tif", ".ome.tiff")):  # what OperaManager reads
        return HarmonyStitchedDetails()
    if name == "viventis":
        return ViventisDetails()
    return FormatDetails()
