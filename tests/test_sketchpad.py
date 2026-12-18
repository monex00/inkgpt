import os
import sys

import numpy as np
import pytest

pytest.importorskip("anywidget")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))
import sketchpad


def test_the_pad_hands_the_model_its_frame_and_puts_the_answer_back_on_the_pad(monkeypatch):
    seen = {}

    def draws(model, dataset, kept, text, hole, seed, mark, tries, source):
        seen.update(kept=kept, text=text, mark=mark, hole=hole, tries=tries, source=source)
        return [([np.array([[0.0, 0.0], [0.4, 0.1]])], False), ([np.array([[0.0, 0.0], [0.5, 0.5]])], True)]  # one ran away
    monkeypatch.setattr(sketchpad, "draws", draws)
    pad = sketchpad.Pad({"m": (None, None, True), "styled": (None, None, True, "controlsketch")})
    kept, gone = [[[100, 200], [150, 200], [200, 200]]], [[[100, 300], [200, 300]]]
    pad.ask = {"n": 1, "model": "m", "words": " cat ", "kept": kept, "gone": gone}
    assert seen["text"] == "cat" and seen["mark"] is True and seen["tries"] == sketchpad.ERASE_TRIES and seen["source"] == ""
    assert np.allclose(seen["kept"][0], [[-0.463, -0.481], [0.463, -0.481]], atol=1e-3)  # a straight line keeps its ends
    assert np.allclose(seen["hole"], [[-0.5, 0.407], [0.5, 0.481]], atol=1e-3)  # what was erased is where to draw, in the frame
    assert pad.answer["strokes"] == [[[150, 252], [204, 306]]]  # the try that came to an end
    assert pad.answer["others"] == []  # the one that ran away is not offered either
    pad.ask = {"n": 2, "model": "m", "words": "hat", "kept": kept + gone, "gone": [], "box": [[100, 100], [200, 150]]}
    assert np.allclose(seen["hole"], [[-0.5, -0.5], [0.5, 0.0]])  # the stroke far below is left out of the frame
    pad.ask = {"n": 3, "model": "m", "words": "cat", "kept": [], "gone": [], "box": [[0, 0], [100, 50]]}
    assert seen["hole"] is None and pad.answer["strokes"] == [[[50, 25], [100, 75]]]
    pad.ask = {"n": 5, "model": "styled", "words": "buttefly", "kept": kept, "gone": gone}
    assert seen["source"] == "controlsketch" and seen["text"] == "butterfly" and "taken for" in pad.answer["note"]
    pad.ask = {"n": 4, "model": "absent", "words": "", "kept": [], "gone": []}
    assert pad.answer["strokes"] == [] and "KeyError" in pad.answer["note"]


def test_a_small_place_sees_only_the_strokes_around_it():
    box = [[100, 100], [120, 110]]  # 20 wide: what lies within 20 of it is kept, whole
    near, far, long = np.array([[125, 105], [130, 105]]), np.array([[200, 200], [210, 200]]), np.array([[0, 0], [130, 125], [400, 400]])
    assert [len(s) for s in sketchpad.near([near, far, long], box)] == [2, 3]


def test_words_a_letter_or_two_from_a_known_one_are_taken_for_it():
    told = lambda w: sketchpad.spelled(w, ["butterfly", "sleeping bag", "house plant", "snail"])
    assert told(" buttefly ") == "butterfly" and told("red buttefly") == "red butterfly" and told("house plnt") == "house plant"
    assert told("sleeping dog") == "sleeping dog" and told("small") == "small" and told("cat") == "cat"


def test_the_judge_picks_a_try_it_takes_for_the_words_or_none():
    a, b, c = [np.zeros((2, 2))], [np.ones((2, 2))], [np.full((2, 2), 2.0)]
    tries = [(a, True), (b, True), (c, False)]
    assert sketchpad.chosen(tries, None, [(0.2, True), (0.3, True), (0.9, True)]) is b  # a try that never ended comes last
    assert sketchpad.chosen(tries, None, [(0.2, True), (0.3, False), (0.9, False)]) is a
    assert sketchpad.chosen(tries, None, [(0.2, False), (0.3, False), (0.9, False)]) is None
    assert sketchpad.chosen(tries, None) is a
    hole, out = [[0, 0], [1, 1]], [np.array([[0.5, 0.5], [3.0, 3.0]])]  # a try that ran far out of the hole is passed over
    assert sketchpad.chosen([(out, True), (a, True)], hole, [(0.9, True), (0.1, True)]) is a
    assert sketchpad.chosen([(out, True), (a, True)], hole) is a
    assert sketchpad.chosen([(out, True), (a, True)], hole, [(0.9, True), (0.1, True)], stay=False) is out  # a thing added is fitted later


def test_a_thing_larger_than_its_box_is_fitted_into_it():
    big, box = [np.array([[0.0, 0.0, 7], [4.0, 2.0, 7]])], [[1, 1], [2, 2]]
    assert np.allclose(sketchpad.fitted(big, box)[0], [[0.9, 1.2, 7], [2.1, 1.8, 7]])  # a tenth to spare each side, the other columns kept
    small = [np.array([[1.2, 1.2], [1.5, 1.5]])]
    assert sketchpad.fitted(small, box) is small


def test_the_pad_tries_again_when_the_judge_takes_nothing(monkeypatch):
    seeds = []

    def draws(model, dataset, kept, text, hole, seed, mark, tries, source):
        seeds.append(seed)
        return [([np.array([[0.0, 0.0], [0.1, 0.1]])], True)]
    monkeypatch.setattr(sketchpad, "draws", draws)
    pad = sketchpad.Pad({"m": (None, None, True)}, judge=lambda drawings, words: [(0.1, False)] * len(drawings))
    pad.ask = {"n": 1, "model": "m", "words": "sun", "kept": [[[0, 0], [50, 50]]], "gone": [], "box": [[60, 0], [100, 40]]}
    assert len(seeds) == 2 and seeds[0] != seeds[1] and pad.answer["strokes"] == [] and "could not draw" in pad.answer["note"]


def test_the_judge_ranks_the_words_among_the_known_ones():
    class Enc:  # a word is the unit vector on its own axis; every drawing looks most like a hat
        names = ["cat", "dog", "hat", "sun"]

        def texts(self, texts):
            return np.eye(4)[[self.names.index(t.removeprefix("a drawing of ")) for t in texts]]

        def images(self, images):
            return np.eye(4)[[self.names.index("hat")] * len(images)] + 0.1
    judge = sketchpad.Judge(Enc.names, top=1, encoder=Enc())
    one = [np.array([[0.0, 0.0], [1.0, 1.0]])]
    assert judge([one], "hat") == [(pytest.approx(1.1), True)] and judge([one], "cat")[0][1] is False


def test_the_other_tries_worth_showing_come_in_order_for_another():
    a, b, c, d = ([np.full((2, 2), float(k))] for k in range(4))
    tries = [(a, True), (b, True), (c, False), (d, True)]
    assert sketchpad.ranked(tries, None, [(0.2, True), (0.3, True), (0.9, True), (0.5, False)]) == [b, a]  # what the judge takes, closest first
    assert sketchpad.ranked(tries, None, [(0.2, False)] * 4) == []
    hole, out = [[0, 0], [1, 1]], [np.array([[0.5, 0.5], [3.0, 3.0]])]
    assert sketchpad.ranked([(out, True), (a, True)], hole) == [a]  # without a judge, only those that stay in the hole
    assert sketchpad.ranked([(out, True)], hole) == [out]  # or the best there is


def test_a_part_erased_is_redrawn_from_where_what_is_left_stops():
    kept = [np.array([[0.0, 0.0], [0.4, 0.0]]), np.array([[0.6, 0.0], [1.0, 0.0]]), np.array([[0.0, 0.9], [1.0, 0.9]])]
    hole = np.array([[0.4, -0.1], [0.6, 0.1]])
    free = sketchpad.ends(kept, [np.array([[0.4, 0.0], [0.5, 0.0], [0.6, 0.0]])])
    assert np.allclose(sorted(free.tolist()), [[0.4, 0.0], [0.6, 0.0]])  # where the erased stroke went on; not the line below
    bridge, apart = [np.array([[0.4, 0.0], [0.5, 0.05], [0.6, 0.0]])], [np.array([[0.45, 0.2], [0.55, 0.2]])]
    assert sketchpad.joined(bridge, free) == 1.0 and sketchpad.joined(apart, free) == 0.0
    tries = [(apart, True), (bridge, True)]
    assert sketchpad.ranked(tries, hole, judged=[(0.9, True), (0.1, True)], free=free)[0] is bridge  # joined first, though judged worse
    short = [np.array([[0.43, 0.01], [0.5, 0.05], [0.57, 0.01]])]  # a little short of both ends
    sewn = sketchpad.stitched(short, free)
    assert sketchpad.joined(sewn, free) == 1.0 and np.allclose(sewn[0][1:-1], short[0])
    assert sketchpad.stitched(apart, free)[0].tolist() == apart[0].tolist()  # too far to sew: left as drawn
