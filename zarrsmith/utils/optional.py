"""Dependencies that only some readers need, imported when they are first used.

``pip install zarrsmith`` installs the core (OME-Zarr reading, writing and processing); the
microscope readers need the ``zarrsmith[readers]`` extra. A reader whose library is missing
fails when it opens a file, with the command that installs it, not when zarrsmith is imported.
"""
from __future__ import annotations

import importlib
from types import ModuleType


def require(module: str) -> ModuleType:
    """The module ``module``, or an ``ImportError`` saying that ``zarrsmith[readers]`` installs it."""
    try:
        return importlib.import_module(module)
    except ImportError as error:
        raise ImportError(f"{module} is not installed; it is needed for this reader. "
                          "Install the readers with: pip install 'zarrsmith[readers]'") from error
