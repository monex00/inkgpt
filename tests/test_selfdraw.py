import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
from selfdraw import best, tidy


def test_the_best_of_each_label_are_kept_in_their_order():
    rows = [{"label": w, "id": i} for i, w in enumerate(["cat", "cat", "dog", "cat", "dog", "cat"])]
    kept = best(rows, np.array([0.1, 0.9, 0.2, 0.5, 0.3, 0.7]), 0.5)
    assert [r["id"] for r in kept] == [1, 4, 5]


def test_a_drawing_is_scaled_to_a_longer_side_of_one():
    line = np.c_[np.linspace(-1, 3, 50), np.full(50, 2.0)]
    out = tidy([line, np.array([[0.0, 0.0]])])
    assert len(out) == 1 and np.allclose(out[0], [[0, 0], [1, 0]])  # the dot goes, the straight line keeps its ends
    assert tidy([]) is None
