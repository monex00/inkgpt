import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import sketchsets as S


def test_a_path_reads_lines_curves_and_closes():
    (s,) = S.path("M0 0 L10 0 l0 10 H0 Z")
    assert np.allclose(s, [[0, 0], [10, 0], [10, 10], [0, 10], [0, 0]])
    (c,) = S.path("M0 0 C0 10 10 10 10 0", n=8)
    assert len(c) == 9 and np.allclose(c[-1], [10, 0]) and c[:, 1].max() == 7.5  # a cubic's middle is 3/4 of its handles
    assert len(S.path("M0 0 L1 1 M5 5 L6 6")) == 2  # a move starts another stroke


def test_an_arc_ends_where_it_is_told_and_bulges_the_right_way():
    (s,) = S.path("M0 0 A5 5 0 0 1 10 0")
    assert np.allclose(s[-1], [10, 0]) and s[:, 1].min() < -4.9  # with sweep 1 a half circle above, y down
    (t,) = S.path("M0 0 a5 5 0 0 0 10 0")
    assert t[:, 1].max() > 4.9


def test_shapes_apply_the_groups_transforms():
    svg = '<svg xmlns="http://www.w3.org/2000/svg"><g transform="translate(10,0) scale(2)"><line x1="0" y1="0" x2="1" y2="0"/></g>' \
          '<circle cx="0" cy="0" r="1"/></svg>'
    line, circle = S.shapes(svg)
    assert np.allclose(line, [[10, 0], [12, 0]])
    assert np.allclose(np.hypot(*circle.T), 1) and np.allclose(circle[0], circle[-1])


def test_a_drawing_is_scaled_and_keeps_its_corners_only():
    d = S.drawing("x/1", "box", [np.c_[np.linspace(0, 50, 11), np.zeros(11)], np.array([[0, 0], [0, 100]])])
    a, b = d["strokes"]
    assert np.allclose(a, [[0, 0], [0.5, 0]]) and np.allclose(b, [[0, 0], [0, 1]])
    assert S.drawing("x/2", "dot", [np.array([[1, 1], [1, 1]])]) is None


def test_quick_draw_keeps_the_middle_of_each_thing(tmp_path):
    rows = [{"key_id": k, "word": "cat", "recognized": True, "drawing": [[[0, 10 + k], [0, 0]]] * (1 + k % 4)} for k in range(40)]
    rows.append({"key_id": 99, "word": "cat", "recognized": False, "drawing": [[[0, 30], [0, 0]]]})
    (tmp_path / "cat.ndjson").write_text("\n".join(json.dumps(r) for r in rows))
    got = list(S.quickdraw(str(tmp_path)))
    assert 0 < len(got) < 40 and all(d["label"] == "cat" for d in got) and "quickdraw/99" not in {d["id"] for d in got}


def test_the_best_share_of_each_thing_is_kept():
    import sketchscore as Q
    labels, score = ["cat"] * 4 + ["dog"] * 2, np.array([1, 4, 3, 2, 0, 5.0])
    assert list(Q.best(labels, score, 0.5)) == [1, 2, 5]
    assert list(Q.best(labels, score, 1.0, most=1)) == [1, 5]


class Enc:  # cat along the first axis, dog along the second; a clean drawing along the third
    def texts(self, ts):
        return np.array([["cat" in t, "dog" in t, "clean" in t] for t in ts], np.float32)

    def images(self, x):
        return np.array([[1, 0, 1], [0.2, 0.9, 0], [0, 1, 0]], np.float32)[:len(x)]


def test_scores_set_a_drawing_against_the_other_things():
    import sketchscore as Q
    line = [np.array([[0, 0], [1, 1.0]])]
    seen = Q.looks([line] * 3, Enc())
    margin, clean = Q.scores(["cat", "cat", "dog"], seen, Enc())
    assert np.allclose(margin, [1, -0.7, 1], atol=1e-3) and clean[0] > clean[1]
    margin, _ = Q.scores(["cat", "cat", "cat"], seen, Enc(), words=["Cat", "dog"])  # a file of one thing, the others told
    assert np.allclose(margin, [1, -0.7, -1], atol=1e-3)


def test_the_best_are_written_with_their_vectors(tmp_path, monkeypatch):
    import sketchscore as Q
    import vectors
    from strokes import read_strokes, save_strokes
    monkeypatch.setattr(vectors, "Siglip", lambda *a: Enc())
    line = [np.array([[0, 0], [1, 1.0]])]
    save_strokes([{"id": f"s/{k}", "label": w, "strokes": line} for k, w in enumerate(["cat", "cat", "dog"])], tmp_path / "s.sketch.parquet")
    Q.main([str(tmp_path / "s.sketch.parquet"), "--out", str(tmp_path / "real" / "s.sketch.parquet"), "--most", "1", "--vectors"])
    out = str(tmp_path / "real" / "s.sketch.parquet")
    assert [r["id"] for r in read_strokes(out)] == ["s/0", "s/2"]
    assert vectors.fresh(out).keys() == {"image", "label"} and vectors.columns(out)["image"][1].argmax() == 1


def test_icons_of_things_are_kept_and_signs_of_interfaces_are_not(tmp_path):
    import io
    import tarfile
    line = '<path fill="none" stroke="currentColor" d="M2 2L20 20"/>'
    names = ["cat", "cat-outline", "cat-off", "arrow-up", "coffee-cup-2", "full"]
    raw = json.dumps({"prefix": "s", "info": {"license": {"spdx": "MIT"}}, "icons": {n: {"body": line} for n in names}
                      | {"dog": {"body": line.replace('fill="none"', 'fill="currentColor"')}}}).encode()
    with tarfile.open(tmp_path / "i.tgz", "w:gz") as t:
        member = tarfile.TarInfo("package/json/s.json")
        member.size = len(raw)
        t.addfile(member, io.BytesIO(raw))
    got = list(S.icons(str(tmp_path)))
    assert [d["label"] for d in got] == ["cat", "coffee cup"] and got[0]["licence"] == "MIT"


def test_hidden_shapes_are_not_drawn():
    line = '<path d="M0 0L9 9" stroke="#000" fill="none"/>'
    off = ['<g display="none"><rect x="0" y="0" width="9" height="9"/></g>', '<g style="display: none"><line x1="0" x2="9"/></g>',
           '<path stroke="none" fill="none" d="M0 0h24v24H0z"/>']
    assert len(S.shapes(f"<svg>{line}{''.join(off)}</svg>")) == 1
