# Notes for coding agents and contributors

Instructions for anyone changing ZarrSmith, human or coding agent (Claude Code,
Copilot, Codex, Cursor and others read this file).

## Before handing over a change

Check the change for redundant code: code that repeats itself, or repeats a
helper ZarrSmith already has. The steps, the list of existing helpers and the
rules on where shared code may live are in
[.claude/skills/checking-redundancy/SKILL.md](.claude/skills/checking-redundancy/SKILL.md).
Claude Code loads it as the `checking-redundancy` skill; other agents and
people can read it as a checklist.

## Layout rules

- Outside `zarrsmith/napari`, napari and Qt are imported only inside functions
  or under `TYPE_CHECKING`, and nothing imports `zarrsmith.napari`: the CLI and
  the library work without a GUI.
- `zarrsmith/utils/hcs.py`, `output_path.py` and `remote.py` stay light to
  import (heavy modules such as `ngff`, dask and ome-zarr are imported inside
  functions).

## Tests

Tests read only small or low-resolution data. Run them under a memory cap, so
a test cannot run the computer out of memory:

```bash
systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 python -m pytest -q
```

## OME-Zarr

The OME-Zarr versions ZarrSmith reads and writes, and the RFCs in use, are in
[docs/agents/ome-zarr.md](docs/agents/ome-zarr.md).

## Secrets and git

Never commit passwords, tokens, keys or credential files.
`.claude/settings.local.json` holds one person's agent permissions and paths
and is ignored by git; do not add it.
