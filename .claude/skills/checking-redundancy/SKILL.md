---
name: checking-redundancy
description: Use when asked to recheck ZarrSmith work for redundant, duplicated or repeated code ("is there any redundancy", "recheck for redundant functions", "can we cut anything"), and before handing over a change that adds functions, helpers or modules. Finds code in the change that repeats itself or repeats a helper ZarrSmith already has, merges it into one place, and reruns the tests.
---

# Checking for redundancy in ZarrSmith

New code often re-implements something ZarrSmith already has, or computes the
same thing twice in different files. Two copies of one rule drift apart, and
then the tools disagree: for example, the Plate View once listed a field's
labels from the metadata only, while `ZarrManager` also listed the label
groups in the store, so one showed labels the other missed.

## 1. Scope

- Look at the change: uncommitted work (`git diff`, `git status`) and the
  branch against `main` (`git diff main --stat`, then the files). Do not switch
  branches or commit; the developer does that.
- List what the change adds or rewrites:
  `grep -n "^def \|^    def \|^class " <changed files>`.

## 2. Search for existing helpers first

Search the whole package, not only the changed files. These already exist; use
them instead of writing new ones:

| Need | Use | Module |
| --- | --- | --- |
| Store name without `.ome.zarr` / `.zarr` | `store_stem` | `utils/output_path.py` |
| Is it a Zarr store / has a Zarr name | `is_zarr_store`, `has_zarr_name` | `utils/output_path.py` |
| NGFF metadata of a group (0.4 and 0.5+) | `_get_group_ome_attrs` | `utils/ngff.py` |
| Image or label data | `_infer_data_type_from_group` | `utils/ngff.py` |
| Axis names | `normalize_axes` | `utils/axes.py` |
| Translations | `translation_vector` and others | `utils/translation.py` |
| Remote paths and stores | `is_remote`, `remote_store`, `remote_join`, `group_names` | `utils/remote.py` |
| Open a Zarr group, local or remote (read only) | `open_group` | `utils/remote.py` |
| Is an OME-Zarr image usable as it is; its layout from the metadata | `check_image` | `utils/check.py` |
| A channel by index or name, as an index | `resolve_channel` | `utils/labels.py` |
| Crop or zero-pad to a shape (pyramids rounded differently) | `fit_shape` | `utils/labels.py` |
| Resize to another level's shape, nearest (labels, masks) or linear (float32); t kept | `resize_nearest`, `resize_linear` | `utils/resize.py` |
| The (c, y, x) plane of a timepoint, max-projected along z one plane at a time; units of the spatial axes; voxel size | `max_plane`, `spatial_units`, `recorded_voxel_size` | `utils/axes.py` |
| A list option (`"a; b,c d"`); a boolean option | `parse_list`, `parse_bool` | `utils/options.py` |
| Label pyramid from labels made at one level | `label_pyramid` | `utils/labels.py` |
| The (y, x) labels of one timepoint, checked to be a one-channel label image | `label_plane` | `utils/labels.py` |
| Where the objects are (coarse level, all channels); its box, the boxes of each object, the timepoints in a region, the mask of a tile | `object_mask`, `ObjectMask.box`, `ObjectMask.object_boxes`, `ObjectMask.timepoints_in`, `ObjectMask.region` | `utils/masks.py` |
| A mask made with any tool (label OME-Zarr or TIFF); does it cover the image; widen a mask per timepoint | `read_object_mask`, `check_alignment`, `widen` | `utils/masks.py` |
| Wells: names, parsing | `well_name`, `parse_well`, `row_name`, `column_name` | `utils/hcs.py` |
| Labels inside an image; label stores | `nested_label_names`, `is_label_store`, `collect_stores` | `utils/hcs.py` |
| First image of a plate or well | `first_image` | `utils/hcs.py` |
| Field geometry, a 2D plane of a field (uses `max_plane`) | `read_field`, `read_field_plane` | `utils/screen.py` |
| Channel colours | `parse_channel_color`, `hex_to_rgb` | `utils/colors.py` |
| Contrast limits | `window_from_values`, `widen_contrast_ranges` | `utils/display_window.py` |
| napari layers from OME-Zarr metadata | `add_layers`, `layer_geometry` | `utils/visualize.py` |
| Widget layout | `make_section`, `make_title`, `compact_row`, `make_button_holder` | `napari/_layout.py` |
| Path fields in widgets | `path_field`, `field_path`, `field_paths` | `napari/_explorer_widget.py` |
| Features tables: read, path columns, label/time column names, numeric columns, assemble several, find their images | `read_table`, `resolve_path`, `LABEL_COLUMNS`, `TIME_COLUMNS`, `is_number_column`, `assemble_tables`, `match_images` | `utils/feature_tables.py` |
| Image stores of a folder and their label stores | `collect_stores`, `match_label_stores` | `utils/hcs.py` |
| PCA + UMAP of a table, its features and output columns | `choose_features`, `embed`, `with_columns`, `write_table` | `utils/embed.py` |

This table goes stale. When it misses something you found, or names something
that moved, update it in the same change.

Also search for the concept itself: metadata keys (`["labels"]`,
`"multiscales"`, `"plate"`, `"well"`), library calls (`group_keys()`,
`open_group(`), and characteristic expressions of the new logic (e.g.
`translation is not None else`).

## 3. What counts as redundant

1. **The same computation in two places**, often one in `utils/` and a copy in
   a napari widget.
2. **A rule ZarrSmith already implements** (see the table).
3. **Two versions of one rule that behave differently.** These matter most:
   keep the more complete rule and use it in both places.
4. **Helpers with one caller** that only split a short function in two, and
   **thin wrappers** that only rename another function.
5. **Repeated test setup** that a fixture in `tests/` already provides
   (e.g. `_fuse_fields`, `small_regions` in `tests/test_hcs_plate.py`).

## 4. Where shared code may live

When merging, put the single copy in the most general module that respects
these rules:

- Outside `zarrsmith/napari`, napari and Qt are imported only inside functions
  or under `TYPE_CHECKING`, and nothing imports `zarrsmith.napari`. The CLI and
  the library must work without a GUI.
- `utils/hcs.py`, `utils/output_path.py` and `utils/remote.py` stay light to
  import: they import `ngff`, dask or ome-zarr inside functions. A thin
  wrapper that exists only to hold such an import back (e.g. `hcs._ome_of`) is
  not redundant.
- No import cycles: check what the target module and its importers import
  before moving code there.

## 5. Apply

- Write the single version, point every caller at it, delete the old copies,
  and grep the old names until nothing is left (code, tests, `documentation/`).
- Keep behaviour the same unless a divergent rule is being unified; then say
  which behaviour won and why.
- Run the tests of the touched code, then the full suite. Tests read only
  small or low-resolution data; run them under a memory cap:

  ```bash
  systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 python -m pytest -q
  ```

## 6. Report

A short list: what was repeated (file:line), what replaced it, and what was
kept with its reason. Give test results as numbers (e.g. "1073 passed").

## Common mistakes

- Checking only the changed files, so a helper that duplicates one elsewhere in
  ZarrSmith goes unnoticed.
- Merging two "similar" functions that answer different questions.
- Moving shared code into a GUI module or a heavy module, and making the CLI or
  a light module import it.
- Leaving the old copy in place "for compatibility" without a caller.
- Changing behaviour silently while merging.
- Skipping the full test run after moving code between modules.
