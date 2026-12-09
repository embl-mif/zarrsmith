"""Provenance of OME-Zarr images ZarrSmith writes or modifies, following the Zarr provenance convention
(https://github.com/BioImageTools/zarr-convention-provenance, v0.1.0).

Every command or function that writes or changes an image appends one *step* to the image group's
``provenance:steps`` attribute: the software (ZarrSmith, its version and what ran), the parameters it ran
with, its inputs, the outputs other than the image itself, and when it was done (``ended``). An image made
from one other image starts with that image's steps, so it carries its whole history. Only history goes
there: ZarrSmith's working state (e.g. an allocation for parallel jobs) stays in its own attributes, is
never copied to other images (:data:`STATE_KEYS`), and is removed once the work it serves is complete.

Each step has a ``zarrsmith:step_id``, so a workflow manager can add its own details to the step that
ran in it (e.g. ``nextflow:container``) instead of adding a second step for the same work.
"""
from __future__ import annotations

import contextlib
import contextvars
import datetime as _dt
import json
import os
import uuid
from pathlib import Path
from typing import Any, Dict, Iterator, List, Mapping, Optional, Sequence, Union

import numpy as np
import zarr

CONVENTION = {
    "uuid": "0d4ef942-0f74-4187-ae72-016ddf083fe1",
    "schema_url": "https://raw.githubusercontent.com/BioImageTools/zarr-convention-provenance/refs/tags/v0.1.0/schema.json",
    "spec_url": "https://github.com/BioImageTools/zarr-convention-provenance/blob/v0.1.0/README.md",
    "name": "provenance:",
    "description": "The processing steps that produced or modified this node",
}
STEPS_KEY = "provenance:steps"
#: Environment variable holding a JSON object of extra step keys, each prefixed (``tool:key``), added to
#: every step written: how a workflow manager records where the work ran (e.g. ``nextflow:container``).
EXTRA_ENV = "ZARRSMITH_PROVENANCE_EXTRA"
CONVENTIONS_KEY = "zarr_conventions"
SOFTWARE_URI = "https://github.com/embl-mif/zarrsmith"

#: ZarrSmith's working state in image attributes: read back by ZarrSmith, never copied to the images
#: made from this one (their history is in provenance:steps instead).
STATE_KEYS = frozenset({"zarrsmith_fusion", "zarrsmith_sources", "zarrsmith_write_records"})


#: What is running ZarrSmith, e.g. ``zarrsmith fuse-labels`` or a napari widget (see :func:`running_as`).
_ENTRY_POINT: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar("zarrsmith_entry_point", default=None)


@contextlib.contextmanager
def running_as(entry_point: str) -> Iterator[None]:
    """Record ``entry_point`` (e.g. ``zarrsmith resample``, ``napari: Mosaic Fusion``) as what ran, in every
    step written inside the ``with`` block, instead of the function that wrote it."""
    token = _ENTRY_POINT.set(entry_point)
    try:
        yield
    finally:
        _ENTRY_POINT.reset(token)


def run_as(entry_point: str, func, *args, **kwargs):
    """``func(*args, **kwargs)`` with ``entry_point`` as what ran (:func:`running_as`): for work started in
    another thread (e.g. a napari worker), which does not see what the caller set."""
    with running_as(entry_point):
        return func(*args, **kwargs)


def software(entry_point: str) -> Dict[str, str]:
    """The ``software`` object of a ZarrSmith step: name, version (with the commit for an unreleased
    build, e.g. ``0.7.1.dev12+g09d8f4e``), what ran (the command or widget set by :func:`running_as`,
    else ``entry_point``) and where ZarrSmith is."""
    entry_point = _ENTRY_POINT.get() or entry_point
    from importlib.metadata import PackageNotFoundError, version

    try:
        ver = version("zarrsmith")
    except PackageNotFoundError:  # running from a source tree that is not installed
        ver = "unknown"
    return {"name": "zarrsmith", "version": ver, "entry_point": entry_point, "uri": SOFTWARE_URI}


def now() -> str:
    """The current time as the convention writes it: ISO 8601 with the time zone."""
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def data_reference(location: Any, name: Optional[str] = None) -> Dict[str, str]:
    """A data reference for ``location``: a remote address as it is, a local path as an absolute
    ``file://`` URI."""
    from .remote import is_remote

    text = str(location)
    uri = text if is_remote(text) else Path(text).expanduser().resolve().as_uri()
    return {"uri": uri, **({"name": name} if name else {})}


def plain(value: Any) -> Any:
    """``value`` as JSON: paths as strings, tuples and sets as lists, numpy scalars and arrays as numbers
    and lists; anything else as its text."""
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Mapping):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (set, frozenset)):
        return sorted(plain(v) for v in value)
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return str(value)


def parameters_of(source: Any, drop: Sequence[str] = ()) -> Dict[str, Any]:
    """The parameters of a run: an ``argparse.Namespace`` or a mapping, without private names, the
    command bookkeeping and ``drop``, as JSON."""
    items = vars(source) if not isinstance(source, Mapping) else source
    skip = {"command", "renamed_to", "func", *drop}
    return {k: plain(v) for k, v in items.items() if not k.startswith("_") and k not in skip}


def _group(target: Union[str, Path, zarr.Group], group: Optional[str] = None) -> zarr.Group:
    root = target if isinstance(target, zarr.Group) else zarr.open_group(str(target), mode="r+")
    return root[group.strip("/")] if group else root


def steps_of(image: Union[str, Path, zarr.Group], group: Optional[str] = None) -> List[Dict[str, Any]]:
    """The ``provenance:steps`` of ``image`` (or of its image ``group``), ``[]`` without any. Reads a
    remote image too."""
    try:
        if isinstance(image, zarr.Group):
            node = image[group.strip("/")] if group else image
        else:
            from .remote import is_remote, remote_store

            store = remote_store(str(image)) if is_remote(str(image)) else str(image)
            node = zarr.open_group(store, mode="r")
            node = node[group.strip("/")] if group else node
        return list(node.attrs.asdict().get(STEPS_KEY) or [])
    except Exception:  # noqa: BLE001 - an input without readable provenance has no history to copy
        return []


def extra_keys() -> Dict[str, Any]:
    """The extra step keys of :data:`EXTRA_ENV`: only prefixed ones (``nextflow:task``), which the convention
    allows; ``{}`` when unset. A value that is not a JSON object is refused, so a broken setting is noticed."""
    text = os.environ.get(EXTRA_ENV, "").strip()
    if not text:
        return {}
    try:
        extra = json.loads(text)
    except json.JSONDecodeError as e:
        raise ValueError(f"{EXTRA_ENV} must be a JSON object: {e}") from e
    if not isinstance(extra, dict):
        raise ValueError(f"{EXTRA_ENV} must be a JSON object, got {type(extra).__name__}.")
    plain_keys = sorted(k for k in extra if ":" not in str(k))
    if plain_keys:
        raise ValueError(f"{EXTRA_ENV} keys must be prefixed, e.g. 'nextflow:task': {plain_keys}.")
    return extra


def append_step(image: Union[str, Path, zarr.Group], step: Mapping[str, Any], *, group: Optional[str] = None,
                inherit_from: Union[str, Path, zarr.Group, None] = None) -> Dict[str, Any]:
    """Append ``step`` to the ``provenance:steps`` of ``image`` (or of its image ``group``) and register
    the convention. An image without steps yet starts with those of ``inherit_from``, the one image it
    was made from. The step gets the extra keys of :data:`EXTRA_ENV` (e.g. a workflow manager's), without
    replacing its own. Returns the step written."""
    node = _group(image, group)
    attrs = node.attrs.asdict()
    steps = list(attrs.get(STEPS_KEY) or [])
    if not steps and inherit_from is not None:
        steps = steps_of(inherit_from)
    step = {**extra_keys(), **dict(step)}
    step.setdefault("zarrsmith:step_id", str(uuid.uuid4()))
    conventions = list(attrs.get(CONVENTIONS_KEY) or [])
    if not any(c.get("uuid") == CONVENTION["uuid"] for c in conventions if isinstance(c, Mapping)):
        conventions.append(dict(CONVENTION))
    node.attrs.update({CONVENTIONS_KEY: conventions, STEPS_KEY: steps + [plain(step)]})
    return step


class _Step(dict):
    """A step being recorded (see :func:`recording`): a dict, so the work can add to it (e.g. a result
    under ``parameters``) before it is written."""


@contextlib.contextmanager
def recording(image: Union[str, Path], name: str, category: str, entry_point: str, *,
              parameters: Optional[Mapping[str, Any]] = None, inputs: Sequence[Mapping[str, Any]] = (),
              outputs: Sequence[Mapping[str, Any]] = (), group: Optional[str] = None,
              inherit_from: Union[str, Path, None] = None) -> Iterator[_Step]:
    """Record the work done in the ``with`` block as one step of ``image``, once it succeeded::

        with recording(out, "Resample", "Resampling", "zarrsmith resample", parameters=..., inputs=...):
            ...  # write out

    Nothing is recorded when the block raises. The step can be completed in the block (it is a dict)."""
    step = _Step(name=name, category=category, software=software(entry_point),
                 parameters=dict(parameters or {}))
    if inputs:
        step["inputs"] = [dict(i) for i in inputs]
    if outputs:
        step["outputs"] = [dict(o) for o in outputs]
    yield step
    step["ended"] = now()  # when the step was done
    append_step(image, step, group=group, inherit_from=inherit_from)


def _value(bound: Mapping[str, Any], name: str) -> Any:
    value = bound.get(name)
    return getattr(value, "path", value)  # a ZarrManager stands for its store


def records(name: str, category: str, entry_point: Optional[str] = None, *, output: str = "zarr_path",
            inputs: Sequence[tuple] = (("input_path", "image"),), outputs: Sequence[tuple] = (),
            inherit: Optional[str] = "input_path", drop: Sequence[str] = (), result_key: Optional[str] = None,
            skip: Optional[str] = "dry_run"):
    """Decorate a function (or a command runner taking parsed arguments) that writes one image, so every
    successful call records one step on it (see :func:`recording`):

    - ``output``, ``inputs`` and ``outputs`` (``(argument, role)`` pairs), ``inherit``: the arguments naming
      the image written, the data read, the other files written (e.g. a table) and the one image whose
      history the output starts with;
    - the parameters are the call's arguments with their defaults, without ``drop``;
    - ``result_key``: also record what the function returns, under that name in ``parameters``;
    - ``skip``: an argument that, when true, means nothing is written (e.g. ``dry_run``);
    - ``entry_point``: what ran, when nothing set it (:func:`running_as`); default the function's name.
    """
    import functools
    import inspect

    def decorate(func):
        signature = inspect.signature(func)
        entry = entry_point or f"{func.__module__}.{func.__qualname__}"

        @functools.wraps(func)
        def wrapper(*args, **kwargs):
            if len(args) == 1 and not kwargs and hasattr(args[0], "__dict__") and not isinstance(args[0], Mapping) \
                    and type(args[0]).__name__ == "Namespace":
                bound = dict(vars(args[0]))  # a command runner: the parsed arguments
            else:
                ba = signature.bind(*args, **kwargs)
                ba.apply_defaults()
                bound = dict(ba.arguments)
                bound.update(bound.pop("kwargs", None) or {})
            if skip and bound.get(skip):
                return func(*args, **kwargs)
            out = _value(bound, output)
            refs = [data_reference(_value(bound, arg), role) for arg, role in inputs if _value(bound, arg)]
            written = [data_reference(_value(bound, arg), role) for arg, role in outputs if _value(bound, arg)]
            source = _value(bound, inherit) if inherit else None
            # every argument as received, an opened image (e.g. a ZarrManager) as its path
            params = parameters_of({k: (_value(bound, k) if k in {a for a, _ in inputs} else v)
                                    for k, v in bound.items()}, drop=drop)
            with recording(out, name, category, entry, parameters=params, inputs=refs, outputs=written,
                           inherit_from=source) as step:
                result = func(*args, **kwargs)
                if result_key is not None:
                    step["parameters"][result_key] = plain(result)
            return result

        return wrapper

    return decorate
