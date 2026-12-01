"""Any format micro-reader reads (``pip install micro-reader``), as one image."""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import dask.array as da

from .microscope_manager import MicroscopeManager
from ..utils.axes import UNRECORDED_SCALE_KEY
from ..utils.metadata import ChannelInfo, build_metadata
from ..utils.micro_reader import MicroReaderArray, OpenFile
from ..utils.optional import require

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
        mr = require("micro_reader")
        self.options: Dict[str, Any] = {"tiles": tiles}
        try:
            opened = OpenFile(self.path, self.options)
        except mr.UnsupportedFormatError:
            if tiles != "mosaic":
                raise
            # tiles of a format that cannot place them: one image per tile
            self.options = {"tiles": "separate"}
            opened = OpenFile(self.path, self.options)
        self._open_files.append(opened)
        self.file = opened.file
        self.images = list(self.file.images)
        if not self.images:
            raise ValueError(f"{self.path.name}: micro-reader finds no image in it.")
        #: name of every image of the file, in the order of ``scene_index``
        self.scenes = [im.name or f"image {n}" for n, im in enumerate(self.images)]
        if len(self.scenes) > 1:
            logger.info("%d images: %s. Rerun `read(scene_index)` to load another one.", len(self.scenes),
                        self.scenes[:10] + (["..."] if len(self.scenes) > 10 else []))
        self.read(scene_index=0 if scene_index is None else scene_index)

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
        super().read()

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
        scales, unrecorded = [], set()
        for level in image.resolutions:
            sizes = level.metadata.pixel_sizes
            scale = []
            for axis in "zyx":
                if axis in sizes:
                    scale.append(_micrometres(sizes[axis]))
                else:
                    scale.append(1.0)
                    unrecorded.add(axis)
            scales.append(tuple(scale))
        position = {a: _micrometres(q) for a, q in md.position.items() if a in "zyx"}
        step = md.pixel_sizes.get("t")
        interval = float(step.to("second").value) if step is not None else 1.0
        channels = [ChannelInfo(ch.name or f"C{c}", ch.color) for c, ch in enumerate(md.channels)]
        return build_metadata(
            size=[level.shape for level in image.resolutions],
            scales=scales,
            units=("micrometer",) * 3,
            channels=channels,
            dtype=image.dtype,
            time_increment=interval if interval > 0 else 1.0,
            time_increment_unit="s",
            translations=position or None,
            **{UNRECORDED_SCALE_KEY: tuple(a for a in "zyx" if a in unrecorded)},
        )
