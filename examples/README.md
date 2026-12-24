# ZarrSmith notebooks

This folder contains a user-friendly notebook collection for the current ZarrSmith API.

Recommended order:

1. `00_installation_and_mental_model.ipynb`
2. `01_read_microscope_datasets_templates.ipynb`
3. `02_array_manager_from_numpy_dask.ipynb`
4. `03_create_ome_zarr_with_metadata.ipynb`
5. `04_read_zarr_inspect_groups_labels.ipynb`
6. `05_add_groups_and_write_image_regions.ipynb`
7. `06_labels_append_inside_existing_zarr.ipynb`
8. `07_create_new_zarr_dataset_with_labels.ipynb`
9. `08_metadata_subset_pyramid_and_channels.ipynb`
10. `09_legacy_options_v04_and_troubleshooting.ipynb`
11. `10_mosaic_fusion.ipynb`: fuse the raw tiles of a mosaic into a 3D volume or a 2D MIP
12. `11_segment_and_measure.ipynb`: project, threshold (Otsu chunk by chunk, or a region), measure, filter and mask objects, in Python and on the command line
13. `12_process_in_tiles.ipynb`: plan tiles, segment them with a halo, and put them back together (one shared output, or one store per tile and `fuse-labels`)

The notebooks write small synthetic examples to `zarrsmith_tutorial_output/` in the working directory where you run them.

## Main beginner rules

- Prefer `ZarrManager` for reading both modern and legacy OME-Zarr stores.
- `ZarrManager` writes NGFF v0.5 by default, and v0.4 with `ngff_version="0.4", zarr_format=2`.
- Always set `metadata["axes"]` explicitly when creating data from arrays.
- Use `data_type="intensity"` for raw or processed image data.
- Use `data_type="label"` and an integer dtype for labels.
- For segmentation labels, prefer explicit no-channel axes such as `"tzyx"`.
- Use `mode="r+"` when adding groups or labels to an existing Zarr.
- ZarrSmith reports progress through the standard `logging` module (silent by default). Run `logging.basicConfig(format="%(message)s")` and `logging.getLogger("zarrsmith").setLevel(logging.INFO)` to see it; the notebooks that need it do this in their setup cell.
- `to_zarr()` shows a progress bar while writing; pass `progress=False` to silence it.
- Vendor readers are context managers (`with mm.MicroReaderManager(path) as m: ...`) and always report channel colors as `RRGGBB` and units as NGFF names such as `micrometer`.

## Optional dependencies

Most notebooks need only the core (`pip install zarrsmith`). Notebooks 01 (reading microscope files) and 10 (fusing raw Luxendo tiles) need the readers: `pip install "zarrsmith[readers]"`. Visualization cells need napari and a GUI-capable Python session: `pip install "zarrsmith[napari]"`. Jupyter itself comes with `pip install "zarrsmith[notebooks]"`.
