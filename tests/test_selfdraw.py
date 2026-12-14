import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import selfdraw
from selfdraw import best, tidy
from strokes import read_strokes


def test_the_best_of_each_label_are_kept_in_their_order():
    rows = [{"label": w, "id": i} for i, w in enumerate(["cat", "cat", "dog", "cat", "dog", "cat"])]
    kept = best(rows, np.array([0.1, 0.9, 0.2, 0.5, 0.3, 0.7]), 0.5)
    assert [r["id"] for r in kept] == [1, 4, 5]


def test_a_drawing_is_scaled_to_a_longer_side_of_one():
    line = np.c_[np.linspace(-1, 3, 50), np.full(50, 2.0)]
    out = tidy([line, np.array([[0.0, 0.0]])])
    assert len(out) == 1 and np.allclose(out[0], [[0, 0], [1, 0]])  # the dot goes, the straight line keeps its ends
    assert tidy([]) is None


def test_drawings_closer_to_another_word_are_dropped_before_the_best_are_kept(tmp_path, monkeypatch):
    line = [np.array([[0.0, 0.0], [1.0, 1.0]])]
    seen = {}

    def draw(model, dataset, texts, seed, tokens, source):
        seen["source"] = source
        return [line] * len(texts)
    monkeypatch.setattr(selfdraw, "draw", draw)
    monkeypatch.setattr(selfdraw, "text_tower", lambda path: None)
    monkeypatch.setattr(selfdraw.P, "load_for_sampling", lambda *a: (torch.nn.Identity(), None, None, None))
    monkeypatch.setattr(selfdraw, "score", lambda rows: (np.array([0.9, 0.1, 0.3, 0.2, 0.8, 0.5]), np.array([False, True, True, True, False, False])))
    out = str(tmp_path / "own.sketch.parquet")
    selfdraw.main(["--categories", "sun,tree", "--per", "3", "--first", "--keep", "0.5", "--source", "controlsketch", "--out", out, "--device", "cpu"])
    assert seen["source"] == "controlsketch"
    assert [(r["id"], r["label"]) for r in read_strokes(out)] == [("selfdraw/0/2", "sun"), ("selfdraw/0/3", "tree")]
