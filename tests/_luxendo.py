"""Raw Luxendo stack files as the microscope writes them, for the tests (h5py writes them)."""
from __future__ import annotations

import json


def write_stack(folder, name, data, info: dict, stamp=None) -> None:
    """``<folder>/<name>.lux.h5`` with ``data`` in ``Data`` and the JSON (``{"processingInformation":
    info}``) in its ``metadata`` dataset, where micro-reader reads the stack's place, and beside
    it as ``<name>.json``. ``stamp``: the acquisition's first time stamp (ISO 8601), which tells
    the takes of a stack acquired again apart."""
    import h5py

    info = dict(info)
    if stamp is not None:
        acquisitions = list(info.get("acquisition") or [{}])
        acquisitions[0] = {**acquisitions[0], "time_stamps": [stamp]}
        info["acquisition"] = acquisitions
    meta = {"processingInformation": info}
    folder.mkdir(parents=True, exist_ok=True)
    with h5py.File(folder / f"{name}.lux.h5", "w") as f:
        f["Data"] = data
        f["metadata"] = json.dumps(meta)
    (folder / f"{name}.json").write_text(json.dumps(meta))


def centred(shape) -> dict:
    """The first ``affine_to_sample`` entry of a stack of ``(z, y, x)`` ``shape``: the voxels
    centred on the stage translation in x and y, as Luxendo writes it."""
    z, y, x = shape
    return {"matrix": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            "translation": [-(x - 1) / 2, -(y - 1) / 2, 0.0]}
