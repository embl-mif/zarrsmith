"""A screen read from any layout (fused fields, OME-Zarr wells, OME-Zarr plate), its overview, and the
napari Plate View."""
from __future__ import annotations

import os
import time

import numpy as np
import pytest
import zarr

pytest.importorskip("tifffile")  # zarrsmith[readers], for the Opera fixture

from zarrsmith.utils import hcs, screen as sc

from .test_hcs_plate import _fuse_fields, small_regions  # noqa: F401 (fixture)

SIDE = 32  # pixels of a synthetic field


def _foreign_plate(path, ngff="0.5"):
    """A plate as other tools write it: no translations, no zarrsmith_hcs; wells A/1 (2 fields) and
    B/3 (1 field); field k of well w holds the constant 10 * w + k + 1, in 2 channels (the second +100)."""
    from ome_zarr.format import FormatV04, FormatV05
    from ome_zarr.writer import write_image, write_plate_metadata, write_well_metadata

    fmt = {"0.4": FormatV04(), "0.5": FormatV05()}[ngff]
    root = zarr.open_group(str(path), mode="w", zarr_format=fmt.zarr_format)
    wells = {"A/1": 2, "B/3": 1}
    write_plate_metadata(root, ["A", "B"], ["1", "2", "3"], list(wells), fmt=fmt)
    for w, (well, n) in enumerate(wells.items()):
        group = root.require_group(well)
        write_well_metadata(group, [str(k) for k in range(n)], fmt=fmt)
        for k in range(n):
            value = 10 * w + k + 1
            data = np.stack([np.full((SIDE, SIDE), value, np.uint16), np.full((SIDE, SIDE), value + 100, np.uint16)])
            write_image(data, group.require_group(str(k)), axes="cyx", fmt=fmt)
    return path


def test_fused_fields_at_their_positions(tmp_path):
    results = _fuse_fields(tmp_path)
    s = sc.open_screen(results)
    assert s.placement == "position"
    assert [f.name for f in s.fields] == ["A1/0", "A1/1", "B1/0"]
    a1 = s.fields[0]
    assert a1.origin == pytest.approx(a1._yx(a1.translation))
    assert s.well_at(*s.fields[2].origin) == "B1"
    assert s.well_at(-1e6, -1e6) is None


@pytest.mark.parametrize("layout", ["plate", "well"])
def test_every_layout_gives_the_same_screen(tmp_path, layout):
    results = _fuse_fields(tmp_path)
    out = hcs.arrange_fields([results], tmp_path / ("expt.ome.zarr" if layout == "plate" else "wells"), layout)
    fused = sc.open_screen(results)
    arranged = sc.open_screen(out[0] if layout == "plate" else tmp_path / "wells")
    assert arranged.placement == "position"
    assert [(f.name, f.origin) for f in arranged.fields] == [(f.name, f.origin) for f in fused.fields]


def test_foreign_plate_in_a_grid(tmp_path):
    s = sc.open_screen(_foreign_plate(tmp_path / "idr.ome.zarr"))
    assert s.placement == "grid"
    assert list(s.wells) == ["A1", "B3"] and s.channels == ["ch_0", "ch_1"]
    # 2 fields at most per well: wells are 2 fields wide, 1 high, plus 10%
    a0, a1, b = s.fields
    assert a0.origin == (0.0, 0.0) and a1.origin == (0.0, SIDE)
    assert b.origin == pytest.approx((1.1 * SIDE, 2 * 2.2 * SIDE))


def test_overview_places_every_field(tmp_path):
    s = sc.open_screen(_foreign_plate(tmp_path / "idr.ome.zarr"))
    ov = sc.screen_overview(s, max_size=10_000)  # 1 overview pixel per field pixel
    assert ov.pixel == 1.0 and ov.origin == (0.0, 0.0)
    for f, value in zip(s.fields, (1, 2, 11)):
        r, c = sc._cell(f.origin[0], 0.0, 1.0), sc._cell(f.origin[1], 0.0, 1.0)
        assert np.all(ov.data[0, r:r + SIDE, c:c + SIDE] == value)
        assert np.all(ov.data[1, r:r + SIDE, c:c + SIDE] == value + 100)
    assert ov.data[0, SIDE + 1, 0] == 0  # between the wells


def test_overview_reads_coarse_levels(tmp_path, monkeypatch):
    s = sc.open_screen(_foreign_plate(tmp_path / "idr.ome.zarr"))
    read = []
    original = sc.ScreenField.array
    monkeypatch.setattr(sc.ScreenField, "array", lambda self, level: read.append(level) or original(self, level))
    ov = sc.screen_overview(s, max_size=40)
    assert min(read) > 0  # no field read at full resolution
    assert max(ov.data.shape[1:]) <= 41


def test_a_plane_is_the_maximum_along_z(tmp_path):
    from .test_remote_stores import _image

    data = _image(tmp_path)  # t c z y x: (2, 3, 8, 32, 48)
    f = sc.read_field(str(tmp_path / "img.ome.zarr"), 1, 1, 0)
    np.testing.assert_array_equal(sc.read_field_plane(f, 0, 2), data[0].max(axis=1)[:, ::2, ::2])


def test_duplicate_fields_refused(tmp_path):
    results = _fuse_fields(tmp_path)
    record = zarr.open_group(str(results / "expt_A1_field0.ome.zarr"), mode="r").attrs[hcs.HCS_KEY]
    zarr.open_group(str(results / "expt_A1_field1.ome.zarr"), mode="r+").attrs[hcs.HCS_KEY] = dict(record)
    with pytest.raises(ValueError, match="both field 0 of well A1"):
        sc.open_screen(results)


# ---------------------------------------------------------------------------
# napari
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def app():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    pytest.importorskip("napari")
    from qtpy.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def _wait(app, done, seconds=30):
    for _ in range(int(seconds / 0.01)):
        if done():
            return
        app.processEvents()
        time.sleep(0.01)
    raise AssertionError("timed out")


def test_plate_view(app, tmp_path):
    from napari.components import ViewerModel

    from zarrsmith.napari._plate_widget import PlatePanel

    plate = _foreign_plate(tmp_path / "idr.ome.zarr")
    viewer = ViewerModel()
    panel = PlatePanel(viewer)
    panel.show_plate(plate)
    _wait(app, lambda: panel._loading is None)
    assert [layer.name for layer in viewer.layers] == ["idr: ch_0", "idr: ch_1", "idr: wells"]
    assert [panel.wells.itemText(i) for i in range(panel.wells.count())] == ["A1", "B3"]
    assert "2 well(s), 3 field(s)" in panel.status.text() and "grid" in panel.status.text()

    panel.open_well("A1")
    _wait(app, lambda: panel._opening is None)
    opened = [layer for layer in viewer.layers if layer.name.startswith("A1/")]
    assert len(opened) == 4  # 2 fields x 2 channels
    second = next(layer for layer in opened if layer.name.startswith("A1/1"))
    assert tuple(second.translate[-2:]) == pytest.approx((0.0, SIDE))  # where the plate shows that field

    class Click:  # a double-click on well B3
        position = (1.2 * SIDE, 4.5 * SIDE)

    panel._double_clicked(viewer, Click())
    _wait(app, lambda: panel._opening is None)
    names = [layer.name for layer in viewer.layers]
    assert not any(n.startswith("A1/") for n in names)  # the well opened before is replaced
    assert sum(n.startswith("B3/") for n in names) == 2


def test_plate_view_of_fused_fields(app, tmp_path):
    from napari.components import ViewerModel

    from zarrsmith.napari._plate_widget import PlatePanel

    results = _fuse_fields(tmp_path)
    viewer = ViewerModel()
    panel = PlatePanel(viewer)
    panel.show_plate(results)
    _wait(app, lambda: panel._loading is None)
    assert "at their positions" in panel.status.text()
    panel.open_well("B1")
    _wait(app, lambda: panel._opening is None)
    [layer] = [layer for layer in viewer.layers if layer.name.startswith("B1/0")]
    field = panel.screen.wells["B1"][0]
    assert tuple(layer.translate[-2:]) == pytest.approx(field._yx(field.translation))
