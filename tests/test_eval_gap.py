import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import eval_gap
from test_sketch import house


def test_f_is_one_for_what_was_erased_and_zero_far_from_it():
    gone = [np.array([[0.0, 0.0], [100.0, 0.0]])]
    assert eval_gap.f_score(gone, gone, 100) == 1.0
    assert eval_gap.f_score([np.array([[0.0, 50.0], [100.0, 50.0]])], gone, 100) == 0.0
    assert 0.5 < eval_gap.f_score([np.array([[0.0, 2.0], [60.0, 2.0]])], gone, 100) < 0.9  # near, and only part of it
    assert eval_gap.f_score([], gone, 100) == 0.0


def test_a_large_erasure_leaves_enough_of_the_drawing():
    part = [s * 100 for s in house()]
    for seed in range(20):
        r = eval_gap.erasure(part, [], "house", seed, least_kept=0.4, least=0.25, most=0.4)
        length = lambda strokes: sum(np.hypot(*np.diff(np.asarray(s), axis=0).T).sum() for s in strokes)
        assert r["gone"] and length(r["kept"]) >= 0.4 * length(part) - 1 and r["span"] == 100
