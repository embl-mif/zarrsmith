# Napari plugin

ZarrSmith provides napari widgets for conversion, mosaic fusion, viewing a screen (plate) and the exploration of segmented objects. After installing the napari extras (`pip install "zarrsmith[napari]"`), they are in the `Plugins > ZarrSmith` menu.

## Converter

The conversion widget is available from:

`Plugins > ZarrSmith > Converter Plugin`

The widget can load data, preview channels, define a 3D ROI, restrict z/time/channel ranges, choose pyramid settings, and export to OME-Zarr. The file format starts on `micro-reader`, which reads every microscope format with the details zarrsmith adds for that microscope (see [Readers](readers.md)): its browse button picks a file (a `.czi`, a Harmony `Index.xml`, a Viventis `.companion.ome`, ...); type or drop a folder (a Luxendo acquisition) instead. Choose `zarr` for OME-Zarr stores, `scape` for a Leica SCAPE acquisition, or a microscope by name: `zeiss`, `evident` and `luxendo` are read with micro-reader too, `opera` and `viventis` with micro-reader first and zarrsmith's own reader when micro-reader cannot. `zeiss`, `evident`, `luxendo` and `micro-reader` list the images of a file as scenes (*scene_index*). For axis-aware zarr datasets, controls tied to missing axes are disabled; for example, a dataset with `axes="yx"` has no active T slider or channel selector.

The widgets are built to be docked on any side of the napari window, or floated, and to stay usable at small sizes:

- The three boxes (dataset loading, dataset conversion, batch CSV export) sit in one scroll area, so nothing is cut off in a narrow or short dock.
- In the **Dataset conversion** box, the arrow in its title expands or collapses the parameters in place. The **Convert to zarr** button stays inside the box and visible when they are collapsed, and is disabled while a conversion runs.
- The output field is empty until a dataset is loaded. The output is then named after the input, with the scene for a file with several (`scan_TR1.zarr`, `scan_P1.zarr`), and with the region once you crop it: every cropped axis and a channel subset are added, as inclusive voxel indices (`scan_TR1_c1_z10-50_y100-611_x200-711.zarr`). It follows the scene, the ROI and the ranges until you type your own path. **Convert to zarr** refuses an output that already exists unless **Overwrite output** is ticked. Changing the scene reloads the dataset and resets the ranges and channels; click **Visualize in napari** to see it.
- Above the button, a line recaps the output at full resolution and follows the T/Z/Y/X ranges, the selected channels and **Drop singleton axes**, for example `3 t x 2 ch x 120 x 1024 x 1024 px (tczyx), 1.51 GB, voxel 2 x 0.65 x 0.65 micrometer`. The size is uncompressed, so the files on disk are usually smaller.
- The ROI layer holds one rectangle. Draw it, and the layer switches to select mode: dragging the rectangle then moves it at the same size (it stops at the image edge), and its handles resize it. To convert or batch several regions of one size, draw once, click **Convert to zarr** or **Append to batch CSV**, drag the rectangle, and click again. Drawing a new rectangle (rectangle tool) replaces the old one.
- The ROI crops the two axes on screen and is named after them (`XY-ROI`); the third axis, which napari's slider moves through, is cropped with its range slider in the widget. Reslice the view with napari's roll or transpose buttons to see the XZ or YZ plane: the ROI becomes `XZ-ROI` (or `YZ-ROI`), crops Z and X (or Z and Y), and follows the slider. The range points (the `Zrange` layer, `Yrange` or `Xrange` once resliced) are hidden; show the layer to set that range by moving its two points. With time or channel on screen, the ROI is hidden.
- In 3D view the **Z**, **Y** and **X range** sliders crop all three axes, and the `Crop volume` layer shows the result. That layer is locked: only the ROI and the range sliders change it. The ROI cannot be drawn or dragged in 3D (napari edits shapes on a plane only): switch back to 2D to draw it.
- The batch CSV field starts empty and is never filled in for you. **Choose file** opens a save dialog: browse to a folder and type a name (a `.csv` suffix is added if missing), or pick an existing CSV to append to. When a row of the CSV already writes to the same output, **Append to batch CSV** asks whether to add the row anyway; the question names that row and the settings that differ from it, and on Yes the new row writes to the next free name (`_1`, `_2`, ...). The Mosaic Fusion widget does the same.
- The log is a separate pane under a drag handle: drag it taller to see more lines, or shorter to give room to the parameters. Progress bars update a single line instead of filling the log.

Before writing, or appending a row to a batch CSV, the Converter and Mosaic Fusion widgets check the output and show a warning if they refuse it. The name must end in `.zarr` or `.ome.zarr`. If the output already holds data, tick **Overwrite output** to replace it; this replaces a Zarr store only, never any other folder and never the input (see [Existing outputs](advanced.md#existing-outputs)). The box is unticked when another dataset is loaded. The Export widget likewise refuses to replace files from an earlier export unless **Overwrite files** is ticked.

![napari-demo](napari-demo.png)

## Mosaic Fusion

`Plugins > ZarrSmith > Mosaic Fusion` loads the raw tiles of a mosaic, shows them as one layer per tile at its stage position (with a time slider, starting on the first timepoint, for a mosaic with several timepoints), and fuses them into an OME-Zarr image in the background, with a live estimate of the output size. See [Mosaics](mosaic.md#napari) for details.

![mosaic-demo](mosaic-demo.png)

## Plate View

`Plugins > ZarrSmith > Plate View` shows a screen: the whole plate at low resolution, then any well at full resolution. It opens

- the fields fused by ZarrSmith, one store per field (the folder of `expt_A1_field0.ome.zarr`, ...);
- OME-Zarr well stores (a folder of `expt_A01.ome.zarr`, ..., or one of them), e.g. from `zarrsmith plate --layout well`;
- an OME-Zarr plate (`expt.ome.zarr`), from `zarrsmith plate` or another tool (IDR, Fractal, ...), on a local or mounted drive.

**Show plate** reads the metadata of every field, then builds one image per channel of the whole plate, about `Plate image` pixels along its longer side (4096 by default), from the coarsest pyramid level of each field that is still fine enough: full resolution is not read. Fields are matched by channel name; a z stack shows its maximum projection, a time-lapse its first timepoint. The wells are outlined and named. Fields fused by ZarrSmith are shown where they are on the plate (their positions); fields without positions, or whose wells would overlap, are shown in a grid: each well at its row and column, its fields side by side. While it reads, the status line counts the fields read (`12 / 384 fields ...`).

**Open well at full resolution**, or a double-click on a well in the viewer, adds its fields as multiscale layers (only what is shown is read), at the place the plate shows them and with the plate's contrast; the well opened before is removed. Layer names are `<well>/<field>`, e.g. `A1/0`.

The labels of each field are added with it, as labels layers named `<well>/<field>: <name>` (e.g. `A1/0: labels`), at the field's place. They are found wherever they are kept: inside the field (`<field>/labels/<name>`), or in their own store named after the field, well or plate (`expt_A1_field0_labels.ome.zarr`, `expt_A01_labels.ome.zarr`, `expt_labels.ome.zarr`), next to it. For a remote plate or well, label stores next to it are found where the folder can be listed (`s3://`, `gs://`); object storage over plain https cannot list folders, so give its `s3://` address to see those labels (labels inside the fields are found either way). With **Show labels on the plate image** (on by default), the plate image also gets one labels layer per label name (`<plate>: labels`), built from the coarse levels of every field's labels. Each of its pixels shows an object found anywhere inside it (the largest id), so objects smaller than a pixel of the plate image still show. Its ids are renumbered per field so neighbouring fields don't share colours; the labels of an opened well keep their own ids.

Unlike napari-ome-zarr, which shows only the first field of each well and needs every well's first field to be the same size, the Plate View shows every field, of any size.

## Objects Explorer

![objects-explorer-demo](objects-explorer.gif)

*A table from three images: hovering a point shows a thumbnail of its object; clicking a point of another image shows that image and goes to the object; unticking an image removes its objects from the plot.*

`Plugins > ZarrSmith > Objects Explorer` plots the features of segmented objects with [napari-clusters-plotter](https://github.com/BiAPoL/napari-clusters-plotter) and links the plot with the viewer. It loads three things, dropped on their field, dropped all at once anywhere on the panel, or browsed:

- the intensity OME-Zarr (all channels and resolution levels, read lazily),
- the labels OME-Zarr (optional: else the first group in `<intensity>.ome.zarr/labels/`),
- a CSV with one row per object: a label column and any features.

A CSV alone (the **Intensity** field empty) finds its image beside it: the OME-Zarr it is named after (`B3_F1.ome.zarr` for `B3_F1_features.csv`, as **Measure** names its tables), or the only one of a folder holding only this table. The **Intensity** field is filled with it, and the **Labels** field with the label OME-Zarr (a label image by its metadata) named after the image, `B3_F1_<anything>.ome.zarr` (of several, the one the table is named after), else it stays empty: the labels inside the image.

Several CSVs, dropped or browsed together, are put together as one [table from several images](#a-table-from-several-images): their rows one after the other, each table with the image found beside it as above (or the `image_path` and `labels_path` columns it has).

**Load** reads them in the background, then adds one layer per channel and the labels layer, and plots the first features of the table. The plot sits under the panel, behind a drag handle, with everything napari-clusters-plotter can do: x / y features, colour of the plot and of the labels by any feature, selections (lasso, ellipse, rectangle) to make clusters, 2D histogram. The plot is linked with the viewer:

- **Click a point**: the viewer goes to that object (its plane, centred and zoomed in) and selects its label. Turn off the zoom and pan tools of the plot first: while one of them is on, clicks don't select points.
- **Click an object in the viewer**: its label is selected. Only a click selects: a drag still pans, and nothing happens while a modifier key is held or the selected layer is not in pan / zoom mode (for example while painting labels). An object missing from the table shows a message.
- **Histograms beside the plot**: above it, the histogram of the x feature; on its right, the one of the y feature. They count the plotted objects only (with a table from several images, those of the ticked images), follow the zoom of the plot, and can be hidden by unticking *Histograms beside the plot*.
- **The selected object is marked in the plot**, however it was selected: a magenta ring and a dashed cross through its point, drawn above all the other points, with the cross continued over the two histograms. The marker follows the point when the plot shows other features.
- **A feature window** lists all the features of the clicked object, including the clusters drawn in the plot. Next to each number, a small histogram of that feature over the plotted objects shows where the object sits (dotted magenta line); categories, such as clusters, have none. The window opens left of the mouse on a click, in the viewer or on a point, then stays open and follows the selection. Untick *Feature window for the clicked object* to turn it off.
- **Hover a point**: the marker moves to it, and a thumbnail of the object appears next to the mouse, with XY and XZ views through its centre and the object outlined in magenta. Clicking the point keeps the thumbnail. Away from the points, the marker goes back to the selected object and the thumbnail disappears.
- **Clear the selection** with a click on an empty part of the plot, or on the background in the viewer: the marker and the feature window disappear. The window can also be closed on its own, with its close button.
- **Pick a label in napari** (for example with the picker): its point is marked in the plot.

Where the objects are comes from centroid columns of the CSV: `centroid-0/1/2` (skimage `regionprops_table`), `centroid_z/y/x` or `z/y/x`, in voxels of the labels at full resolution, in voxels of another level (*Table voxels of level*, e.g. for a table measured there), or in µm (tick the box). Without them the centroids are computed from a low resolution level of the labels; this is slow for big images and can miss small objects. The size of the thumbnail comes from `bbox-*` columns (regionprops) or a size column (`area`, `volume`, ...).

In the table, text columns become categories (1, 2, ...) and `inf` values become NaN. Those objects are then missing from plots of that feature.

Each object needs a single row. If a label appears several times, the table is not loaded and a message says which label is repeated. This usually means the table comes from several images: see below.

### A table from several images

A table with the columns `image_path` and `labels_path` describes objects from several images. Each row gives the intensity and labels OME-Zarr of its object's image, relative to the folder of the table (absolute paths work too; `\` is read as `/`, so a table written on Windows also works on Linux):

```
label,image_path,labels_path,area,solidity
12,images/sample_01.ome.zarr,labels/sample_01_labels.ome.zarr,523,0.91
12,images/sample_02.ome.zarr,labels/sample_02_labels.ome.zarr,388,0.87
```

An empty `labels_path` stands for the labels inside the image (`<image>.ome.zarr/labels/`). The **Intensity** and **Labels** fields are then not used, and greyed out.

After **Load**, the panel lists the images of the table with their number of objects. Images whose files can't be found are greyed out, with the reason.

- **Tick the images to plot**: the plot shows the objects of the ticked images only. **All** ticks all of them, **Only the shown one** keeps just the image in the viewer. At least one image stays ticked.
- **The viewer shows one image at a time**, in bold in the list. Clicking a point of another image reads that image and shows it in the same layers, then goes to the object. Double-clicking an image in the list shows it too.
- **Thumbnails** work for the objects of any ticked image; each image is read the first time it is needed.
- The feature `image_index` (1, 2, ... as numbered in the list) is added, so the plot or the labels can be coloured by image. Clusters drawn in the plot are kept when images are unticked and ticked again.

### Measure

No table yet? **Measure** makes one from the intensity and labels in the panel, exactly as `zarrsmith measure` does (shape properties, and per channel the mean, min and max intensity), at a chosen pyramid **Level** of both (a coarse level is faster; areas and centroids are then in its voxels) and for the given **Channels** (all by default). The table is written to the **Features** field when it names a new `.csv`, else to `<intensity name>_features.csv` beside the intensity (asking before replacing one), and loaded, with *Table voxels of level* set to the measured level.

### Filter objects

Limits on the features keep some objects, as `zarrsmith filter-labels` does. **Add limit** adds a row: a feature (any numeric column of the table, or a PC or UMAP coordinate of an [embedding](#embed-pca--umap)) with a minimum and/or a maximum, both inclusive; an empty bound is no bound, and two rows of the same feature both apply.

- The panel counts the kept objects, and colours the plot and the labels by the feature `kept` (1 kept, 0 left out; untick *Colour ... by kept* to keep your own colours).
- **Filters** gives the limits as text, e.g. `area:100:;solidity:0.8:`: what `zarrsmith filter-labels --filters` and the pipelines' `filter_properties` column take (area limits included). **Copy** puts it on the clipboard.
- **Write filtered labels** writes the labels of the kept objects, renumbered 1..N on every pyramid level, to **Output** (a new `.ome.zarr`, or tick *Overwrite output*), and the kept rows of the table (with the columns of an embedding), with their new `label` and their `original_label`, to `<output name>.csv` next to it. This is for a table of one image.

### Embed (PCA + UMAP)

**Compute PCA + UMAP** places the objects in a PCA and a UMAP space, as [`zarrsmith embed`](cli.md#embed-the-objects-pca--umap) does, so that objects that look alike sit together: the PCA scores and the UMAP coordinates become the features `PC1`, `PC2`, ... and `UMAP1`, `UMAP2`, ..., and the plot shows `UMAP1` against `UMAP2`. Click, hover, colour and filter in that plot as in any other.

- **The features** to embed are listed with two ticks: *Use*, and *Log* (taken as signed `log1p`: sizes and intensities are skewed). Ids, positions, paths and earlier outputs are not listed. Typing in the box above the list shows only the features with that text (`DAPI`), or that match a pattern (`*_ch1_*`); **Default** (shape, and per channel the mean, std, cv, p25, p75, sbr and snr intensity, plus the background-subtracted mean), **All** and **None** then tick the features shown. The ticks stay when another table is loaded.
- **The objects** embedded are those of the ticked images (with a table from several images, all of them in one space), and with *Only the objects kept by the filter* those within the limits of **Filter objects** (limits on `PC` and `UMAP` features excepted). Of these, objects with a feature that is not a number, an area under *Min area* or above its *max area quantile* (likely merges), or fewer than *Min z-slices* (3D, from the `bbox-*` columns) are left out: their `PC` and `UMAP` features are empty, so they are missing from the UMAP plot, and `umap_included` (1 embedded, 0 left out) can colour them in any other plot.
- **PCA** keeps the components explaining a fraction of the variance (default 0.99), a number of components, or none. **UMAP**: *Neighbours* (larger keeps more of the global structure), *min dist* (smaller makes tighter clusters), *Dimensions*, *metric*; *Reproducible, seed* gives the same embedding every time, on one thread (slower). *More settings*: clip, spread, epochs, learning rate, init, threads, densMAP, low memory.

It runs in the background; the panel then says how many objects were embedded, why the others were left out, and the variance the PCA kept. The first run compiles UMAP: up to a minute more. Computing again replaces the `PC` and `UMAP` features.

- **Command** is the same embedding with `zarrsmith embed`, of every object of the table(s) (the ticked images and the limits of the filter are not part of it); **Copy** puts it on the clipboard.
- **Save table with embedding** writes the loaded table(s), every row and column as in the file(s), plus `umap_included`, `PC*` and `UMAP*` (empty for the rows not embedded), to **Output**, with what was done (features, settings, objects left out, versions) in a `.json` file beside it. **Output** is `<table>_umap.csv` beside the table, or `combined_umap.csv` for several tables (one table of all their objects, with `image_path`, `labels_path` and `source_table`, which loads as a table from several images). Before replacing a file the panel asks, and it warns when that file is a loaded table.

The same widget opens from a script, with the files given on the command line: `python examples/label_features_explorer.py image.ome.zarr labels.ome.zarr features.csv`.

## Threshold Preview

`Plugins > ZarrSmith > Threshold Preview` chooses the settings of `zarrsmith threshold` (Otsu threshold x a factor, then connected components) while seeing them, on images of any size. Otsu thresholding has a global step and a local one, and the widget keeps them apart:

- **The threshold** is the Otsu value of the whole channel at the **Otsu level**, computed in the background chunk by chunk (once per channel and level; it starts at the finest level of at most 20 million voxels per channel and timepoint, a coarser one being faster and nearly the same), times the **Factor**. The panel shows both.
- **The mask** of the whole image, on every pyramid level, is computed by napari for the tiles in view only: it follows a change of the factor at once, at any zoom, whatever the size of the image. Untick *Show the mask* to hide it.
- **The objects of the view** are the connected components of the visible region at the **Labelling level**, with the threshold of the whole image, so as the whole image would be segmented (objects are cut at the border of the view). With *Label the view as it moves* they follow every pan, zoom and setting while the view holds at most 30 million voxels; otherwise press **Label the view**. The panel gives their number.

Then:

- **Write whole image** writes the labels of every level of the image, and **Write the view** those of the visible region, placed at its position, to **Output**, exactly as `zarrsmith threshold` (and `-roi`) does; the threshold used is recorded in the output.
- **Command** is the `zarrsmith threshold` command with these settings (with *Command for the view*, its `-roi`); **Copy** puts it on the clipboard. In a pipeline the same settings are `otsu_channel`, `otsu_resolution_level` and `otsu_multiplier`.

## MIF Public Datasets

`Plugins > ZarrSmith > MIF Public Datasets` opens the public OME-Zarr datasets of the EMBL Barcelona Mesoscopic Imaging Facility (MIF), from its mesoscopic-imaging collection (<https://mif-hd.buckets.embl.de/mesoscopic-imaging>), straight from the internet. A note at the top of the widget says where the datasets come from.

- **The list is read on the spot.** When the widget opens, it reads the list of the bucket and opens the dropdown for you to choose from. Every time you click the dropdown, the list is read again, so a dataset added to the bucket appears at once, without updating ZarrSmith or restarting napari. Every top-level `*.zarr` folder of the bucket is a dataset.
- **Choosing a dataset shows it**: its full address (with a **Copy** button, to open it elsewhere, e.g. `zarrsmith ... -i <address>`) and a panel with its metadata: channels and their colours, size in voxels, voxel size, physical extent, pyramid levels, data type and uncompressed size, chunks and shards, OME-Zarr version, and the software that made it. Only the metadata is read (a few kB).
- **Open in viewer** adds it with one layer per channel, in the colours and contrast stored in the file. napari then downloads only the tiles of the resolution level it shows, as you pan and zoom. Nothing is saved to disk.
- **Without an internet connection**, or when the server cannot be reached, the widget shows a warning and downloads nothing; click the dropdown to try again once you are back online.

### Credits of a dataset

The metadata panel starts with the credits of the dataset, when its root `zarr.json` has them: the lab, the people of the project, who acquired the data, the microscope and objective used, and the sample and its preparation. Names with an ORCID link to the ORCID record. The credits are a `credits` attribute next to `ome` (not inside it: `ome` holds the OME-Zarr metadata only). ZarrSmith keeps this attribute when it writes a new image from the dataset.

```json
{
  "zarr_format": 3,
  "node_type": "group",
  "attributes": {
    "ome": { "...": "unchanged" },
    "credits": {
      "lab": {"name": "Lab name", "institute": "Institute", "head": "PI name"},
      "project": {
        "people": [
          {"name": "Person name", "orcid": "https://orcid.org/0000-0000-0000-0000", "role": "Investigation"},
          {"name": "Person name", "role": "Sample preparation"}
        ]
      },
      "acquisition": {
        "acquired_by": [{"name": "Person name", "orcid": "0000-0000-0000-0000"}],
        "microscope": {"name": "Microscope name", "type": "Light-sheet", "manufacturer": "Manufacturer"},
        "objective": {"magnification": 4, "numerical_aperture": 0.28, "immersion": "air"}
      },
      "sample": {"organism": "Mus musculus", "preparation": "BABB clearing"}
    }
  }
}
```

Each person is an object (`name`, and optional `orcid` and `role`) or a plain name; `lab` and `microscope` may also be plain names, `objective` a plain magnification (`4`), and `sample` a plain organism. Every field is optional. More fields (license...) can sit in `credits`: the panel shows the ones above.

To start napari with the widget already docked: `napari -w zarrsmith "MIF Public Datasets"`.
