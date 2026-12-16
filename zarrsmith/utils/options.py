"""Options given as text (command line, batch CSV cells, scripts built on ZarrSmith): booleans and lists."""
from __future__ import annotations

import argparse
import re


def parse_bool(value) -> bool:
    """``true``/``t``/``yes``/``y``/``1`` or ``false``/``f``/``no``/``n``/``0`` (any case) as a bool; a bool
    is returned as it is. Anything else raises ``argparse.ArgumentTypeError``, so it also works as an
    argparse ``type``."""
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in {"true", "t", "yes", "y", "1"}:
        return True
    if text in {"false", "f", "no", "n", "0"}:
        return False
    raise argparse.ArgumentTypeError(f"Invalid boolean value '{value}'. Use true or false.")


def parse_list(text) -> list[str]:
    """A list given as one text, its items separated by ``;``, ``,`` or spaces (``"a; b,c d"``);
    empty for ``None`` or a blank text."""
    return [token for token in re.split(r"[;,\s]+", str(text or "").strip()) if token]
