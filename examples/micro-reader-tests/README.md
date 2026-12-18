# Can micro-reader replace the zarrsmith readers?

These scripts read the same data with the dedicated zarrsmith readers and with
[micro-reader](https://github.com/bugraoezdemir/micro-reader), and report wrong
metadata, missing information, different pixels and cost (time, data read, memory).
The data is only read, never changed.

Every dataset is read three ways:

| Reader | What it is | What it tells |
|---|---|---|
| `zarrsmith` | the reader zarrsmith used before micro-reader (`ZeissManager`, `OperaManager`, ..., now removed) | the reference |
| `micro-reader` | micro-reader alone, zarrsmith's per-format additions switched off | what micro-reader still lacks |
| `micro-reader+zarrsmith` | `MicroReaderManager` / `MicroReaderMosaicManager` as shipped | whether the dedicated reader can go today |

The last two are both needed: the shipped reader fills gaps with the code of the
dedicated readers, so when it agrees with them, that can be zarrsmith agreeing with itself.

## Run

In an environment with `zarrsmith[readers]` (on Windows also `psutil`):

```bash
cp datasets.example.yaml datasets.yaml   # then list your data
python describe.py /data/scan.czi        # prints a draft entry for one dataset
python run.py                            # all datasets; --only opera for some of them
```

Read `results/latest/report.md`. `results.csv` has every comparison, and `raw/` what
each reader found, with its log.

To try another micro-reader version without touching the environment:

```bash
pip install --target /scratch/mr-0.5.2 "micro-reader==0.5.2"
PYTHONPATH=/scratch/mr-0.5.2 python run.py --out results/mr-0.5.2
```

The report starts with the versions used. Compare two `results.csv` to see what changed.

## Data to collect

Small files are enough for metadata and pixels. Add one large file per format, on the
file server, for the cost.

| Microscope | `kind: image` | `kind: tiles` |
|---|---|---|
| Zeiss (`.czi`) | single position; several scenes; tile scan; timelapse; ZEN-stitched; Airyscan | tile scan, also with a timelapse |
| Opera | `stitchresult/<well>_F<n>.ome.tiff`, **inside its export** (the position comes from `Images/Index.xml`), and one copied out alone | export folder with `Images/Index.xml`; several wells; one `Index.idx.xml` (Harmony 5) |
| Luxendo | processed folder (`*.lux.h5` and `.xml`); several timepoints | raw acquisition; with tiles (`x00`, `x01`); two cameras |
| Viventis | position folder, **inside its acquisition** (the position comes from `Settings/`); several timepoints | - |
| Evident (`.vsi`) | with its `_<name>_` folder; several scenes; z-stack; tiled | - |
| Scape | OME-TIFF with its `Metadata/*.xlif` | - |

Over all of them, try to cover: 1 and several channels, timepoints and planes; a
channel without a name; a file without pixel size in z.

**Expected values matter most.** Two readers that agree can both be wrong, so check
each value in ZEN, Harmony, cellSens or LuxControl and write it under `expected`.
Without them the report can only say that the readers agree.

## Verdicts

| Verdict | Meaning |
|---|---|
| `WRONG` | differs from the expected value |
| `MISSING` | micro-reader does not find it, the dedicated reader (or `expected`) does |
| `DIFFERENT` | both find it, with different values; `expected` says which is right |
| `COSTLY` | more than 3x the data and 50 MB more, or 3x the time and 2 s more, or 300 MB more memory |
| `FAILED` | it could not be read; see the log in `raw/` |
| `extra` | only micro-reader finds it |
| `not compared` | e.g. a resolution level only one reader has |

Tolerances are at the top of `compare.py`: 0.01% for pixel sizes, half a pixel for
positions, 1% for the time interval. A dedicated reader can go when `micro-reader+zarrsmith`
has no problem for its microscope, and zarrsmith's additions can go when `micro-reader` has none.

## What to know when reading the results

- **Pixels** are compared on samples: 512 x 512 from the centre of the first, middle and last
  plane of the first and last timepoint, for every channel (8 at most), and the middle plane of
  the coarser levels. Where tiles overlap, readers may choose another tile: check those differences by eye.
- **Tiles** are paired by their pixels, as readers name them differently (first timepoint, 300
  tiles at most). For Zeiss and Opera the dedicated tile readers already read pixels through
  micro-reader, so there only the metadata and positions are an independent check. Harmony's
  flat-field correction is off.
- **A time interval of 1 s** counts as not recorded: the zarrsmith readers write 1 when there is none.
- **Channel names** such as `C1` or `ch:0` count as missing.
- **Cost**: bytes do not depend on the cache, seconds do. On Linux the cache of this computer is
  emptied of the dataset before each reading; on Windows only the first reading can be slow, and the
  readers take turns to go first. On Linux, data read through memory-mapped files is not counted.
- **Run the cost test where the data will be read.** The same file can cost 100 times more on a file
  server: Python reads one block of the file system at a time (often 1 MB over NFS), so thousands
  of small reads become gigabytes there, and not on a local disk.
- Metadata that zarrsmith does not use (objective, exposure, laser power, ...) is not compared.

`python -m pytest test_compare.py` checks the comparison itself, without data.
