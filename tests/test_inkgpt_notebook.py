import asyncio
import os
import sys

import numpy as np
import pytest

pytest.importorskip("marimo")
HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(HERE, "notebooks"))
import inkgpt


def test_the_svg_draws_the_new_strokes_one_after_another_over_the_old():
    old, new = [np.array([[0.0, 0.0], [10.0, 0.0]])], [np.array([[0.0, 5.0], [10.0, 5.0]]), np.array([[0.0, 9.0], [0.0, 9.0]])]
    out = inkgpt.svg(old, new, box=[[0, 0], [10, 10]], view=(0, 0, 20, 20), speed=10.0, key=3)
    assert out.startswith("<svg") and out.count("<path") == 3 and "<rect" in out
    assert "animation:inkgpt3 1.000s linear 0.000s" in out and "linear 1.050s" in out  # a stroke a second long, a pen lift, the next
    assert inkgpt.INK in out and inkgpt.NEW in out


@pytest.mark.skipif(not os.path.exists(os.path.join(HERE, "out", "release", "hand.npz")), reason="the handwriting model is not here")
def test_a_line_is_written_in_the_hand_asked_for():
    pen, model = asyncio.run(inkgpt.load_pen())
    strokes = inkgpt.written(pen, model, "ink writes", "sam")
    assert len(strokes) > 4 and all(s.shape[1] == 2 for s in strokes)
    assert np.concatenate(strokes)[:, 0].max() < 6.5  # laid out within the width of a line
