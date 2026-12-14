"""Checks of the comparison itself, without data: ``python -m pytest test_compare.py``."""
import numpy as np

import compare as c


def tiles(positions, field="field0", start=0):
    return [{"fingerprint": f"tile{start + n}", "origin": list(p), "channel": "a", "field": field, "stack": str(n)}
            for n, p in enumerate(positions)]


def positions(mine, theirs):
    sizes = {f"pixel_size_{a}": 1.0 for a in "zyx"}
    rows = c.compare_tile_positions("micro-reader", {"tiles": mine}, {"tiles": theirs, **sizes})
    return {r["field"][-1]: (r["verdict"], r["note"]) for r in rows}


GRID = [(0, 0, 0), (0, 0, 90), (0, 70, 0), (0, 70, 90)]


def test_tile_positions():
    assert {v for v, _ in positions(tiles(GRID)[::-1], tiles(GRID)).values()} == {c.OK}  # the order does not matter
    moved = positions(tiles([(0, y + 5, x) for _, y, x in GRID]), tiles(GRID))
    assert moved["x"][0] == c.OK and moved["y"][0] == c.DIFFERENT and "constant offset up to +5 um" in moved["y"][1]
    mirrored = positions(tiles([(0, -y, x) for _, y, x in GRID]), tiles(GRID))
    assert mirrored["y"][0] == c.DIFFERENT and "axis mirrored" in mirrored["y"][1]
    wrong = positions(tiles([(0, 0, 0), (0, 0, 80), (0, 70, 0), (0, 70, 90)]), tiles(GRID))
    assert wrong["x"][0] == c.DIFFERENT and "10.00 pixels apart" in wrong["x"][1]
    # a second well that is only placed elsewhere is an offset, not a wrong layout
    wells = positions(tiles(GRID) + tiles(GRID, start=4),
                      tiles(GRID) + tiles([(0, y, x + 9000) for _, y, x in GRID], "field1", start=4))
    assert "0.00 pixels apart" in wells["x"][1] and "-9000 um" in wells["x"][1]


def test_fields():
    verdict = lambda *args, **kw: c.compare_field(args[0], "micro-reader", *args[1:], **kw)["verdict"]
    assert verdict("pixel_size_x", 0.5, 0.500001) == c.OK and verdict("pixel_size_x", 0.5, 0.51) == c.DIFFERENT
    assert verdict("position_x", 10.2, 10.0, pixel_size=0.5) == c.OK
    assert verdict("position_x", 10.4, 10.0, pixel_size=0.5) == c.DIFFERENT
    assert verdict("channel_names", [None, None], ["DAPI", "GFP"]) == c.MISSING
    assert verdict("channel_names", ["DAPI"], [None]) == c.EXTRA and verdict("position_z", None, None) == c.ABSENT
    assert verdict("level_shapes", [[8], [4]], [[8]]) == c.EXTRA
    assert verdict("level_shapes", [[8]], [[8], [4]]) == c.DIFFERENT


def test_expected_values():
    rows = c.check_expected("zarrsmith", {"position_z": 0.0, "time_increment": None, "pixel_size_z": 2.0},
                            {"position_z": None, "time_increment": 60, "pixel_size_z": 2})
    assert [r["verdict"] for r in rows] == [c.WRONG, c.MISSING, c.OK]


def test_pixels_and_cost():
    a = {"level0_t0_c0_z0": np.zeros((4, 4), np.uint16)}
    b = {"level0_t0_c0_z0": np.full((4, 4), 3, np.uint16)}
    assert c.compare_pixels("m", a, a)[0]["verdict"] == c.OK
    assert "by up to 3" in c.compare_pixels("m", a, b)[0]["note"]
    assert c.compare_pixels("m", a, {"level0_t0_c0_z0": np.zeros((4, 5))})[0]["verdict"] == c.NOT_COMPARED
    run = lambda seconds, size, memory: c.summarise_cost([{"cost": {
        "open": {"seconds": seconds, "bytes": size, "reads": 1, "peak_memory": memory}, "peak_memory": memory}}])
    cost = lambda *args: c.compare_cost("m", run(*args), run(0.1, 1e6, 2e8))[0]
    assert cost(0.2, 4e6, 2e8)["verdict"] == c.OK
    assert cost(0.2, 8e9, 2e8)["note"] == "reads much more data"
    assert cost(9.0, 1e6, 8e9)["note"] == "much slower and needs much more memory"
