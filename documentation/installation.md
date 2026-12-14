# Installation and versioning

A clean conda environment is recommended:

```console
conda create -n zarrsmith python=3.12
conda activate zarrsmith
```

Then install the latest release from PyPI: the core, plus the extras you need.

```console
pip install zarrsmith                    # OME-Zarr only: no microscope readers
pip install "zarrsmith[readers]"         # + every microscope reader
pip install "zarrsmith[napari]"          # + the napari widgets (with every reader)
```

| Install | Adds | For |
|---|---|---|
| `pip install zarrsmith` (or `zarrsmith[core]`) | the core | every command on OME-Zarr data, including `fuse` of OME-Zarr tiles, local or at `https://`, `s3://` and `gs://` addresses |
| `pip install "zarrsmith[readers]"` | every microscope reader: Zeiss, Evident, Opera, Viventis, Scape, Luxendo, and the formats [micro-reader](https://github.com/bugraoezdemir/micro-reader) reads (ND2, LIF, Imaris, OIR, ...) | `convert`, and `fuse` of raw microscope tiles |
| `pip install "zarrsmith[napari]"` | napari, Qt, and every reader | the napari widgets |
| `pip install "zarrsmith[notebooks]"` | Jupyter | running the example notebooks |

Extras combine, e.g. `pip install "zarrsmith[napari,notebooks]"`. Without the readers, `convert` says which extra to install when it opens a microscope file.

### Containers

The released Docker image (`ghcr.io/embl-mif/zarrsmith:<version>`) holds the core. To build an image with extras, such as the microscope readers, run this from the repository root and choose them with `ZARRSMITH_EXTRAS` (empty for the core):

```console
docker build --build-arg ZARRSMITH_EXTRAS=readers -t zarrsmith:readers .
```

To try a commit that is not released yet, run the `Build and Publish Docker Image` action by hand (`Actions` → `Run workflow`) on its branch. The image is tagged with the branch name, which moves with the branch, and with `sha-<commit>` (e.g. `ghcr.io/embl-mif/zarrsmith:sha-9d837b0`), which never moves: pin that one in pipelines.

### For developers

Working on zarrsmith itself (tests, documentation, releases) uses three more extras, best installed from a clone in editable mode (`pip install -e ".[dev]"`):

| Extra | Adds | For |
|---|---|---|
| `dev` | pytest, the OME-Zarr validator, packaging tools, every reader | running the tests (on every format) and building the package |
| `docs` | Sphinx and its themes | building the documentation website |
| `all` | every extra: readers, napari, notebooks, dev, docs | a full development setup (as `environment.yml`) |

See [Contributing](contributing.md) for the development workflow.

Or install from the repository:

```console
git clone https://github.com/embl-mif/zarrsmith.git
cd zarrsmith
pip install .
```

For development work:

```console
pip install -e .
```

To use the napari widgets as well:

```console
pip install -e .[napari]
```

Extras work the same way from the source folder (see the table above):

```console
pip install -e .[napari,notebooks]
```

## Versioning

ZarrSmith uses semantic versions (`MAJOR.MINOR.PATCH`) derived from git tags with [setuptools-scm](https://setuptools-scm.readthedocs.io/). The version is never edited by hand. Releases are **opt-in**: merging a PR into `main` does nothing unless the PR carries a release label, so you can merge many feature PRs and release once, from the PR that should trigger it:

| PR label | Result |
|---|---|
| `release:major` | new `vX.0.0` tag, GitHub Release, PyPI release and Docker image |
| `release:minor` | new `vX.Y.0` tag, GitHub Release, PyPI release and Docker image |
| `release:patch` | new `vX.Y.Z` tag, GitHub Release, PyPI release and Docker image |
| none | no release |

The label must be on the PR when it is merged (create the three labels once in the repository's Labels page). The generated release notes cover everything merged since the previous release.

Direct pushes to `main` do not create a release; a Docker image can also be built by hand by pushing a `v*` tag or running the Docker workflow manually. Installs from untagged commits get a dev version such as `0.3.2.dev3+g1a2b3c4`. Check the installed version with `zarrsmith --version` or `zarrsmith.__version__`.
