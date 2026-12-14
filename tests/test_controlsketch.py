import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
from controlsketch import curve, drawing, main
from strokes import read_strokes, save_strokes

ROW = {"category": "hat", "sketch_id": "hat_1",
       "path_data": [[100, 100, 100, 200, 300, 200, 300, 100], [100, 100, 150, 100, 250, 100, 300, 100], [200, 120, 200, 120, 200, 120, 200, 120]]}


def test_a_curve_starts_and_ends_at_its_ends_and_leans_to_its_handles():
    c = curve([0, 0, 0, 4, 4, 4, 4, 0], 2)
    assert np.allclose(c, [[0, 0], [2, 3], [4, 0]])


def test_a_drawing_keeps_y_down_a_longer_side_of_one_and_only_strokes_that_show():
    d = drawing(ROW)
    p = np.concatenate(d["strokes"])
    assert d["id"] == "controlsketch/hat_1" and d["label"] == "hat" and len(d["strokes"]) == 2
    assert np.allclose(p.min(0), 0) and np.isclose(np.ptp(p, 0).max(), 1)
    assert d["strokes"][0][:, 1].max() > 0.3 and len(d["strokes"][1]) == 2  # the first bends down the page, the second is straight
    assert drawing(dict(ROW, path_data=ROW["path_data"][2:])) is None


def test_the_splits_are_read_together_from_the_cache(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    for k, name in enumerate(("train", "validation", "test")):
        rows = [dict(ROW, sketch_id=f"hat_{k}{i}") for i in range(2)]
        pq.write_table(pa.Table.from_pylist(rows), str(tmp_path / f"{name}.parquet"))
    out = str(tmp_path / "c.sketch.parquet")
    main(["--cache", str(tmp_path), "--out", out])
    assert [r["id"][-2:] for r in read_strokes(out)] == ["00", "01", "10", "11", "20", "21"]
    main(["--cache", str(tmp_path), "--out", out, "--per", "3"])
    assert len(read_strokes(out)) == 3
    also = str(tmp_path / "own.sketch.parquet")
    save_strokes([{"id": "selfdraw/0/1", "label": "sun", "strokes": [np.array([[0.0, 0.0], [1.0, 1.0]])]}], also)
    main(["--cache", str(tmp_path), "--out", out, "--per", "3", "--also", also])
    assert [r["label"] for r in read_strokes(out)] == ["hat"] * 3 + ["sun"]
