import numpy as np

import pengpt as P
from inpaint import around, cut, inpainting, marked, marked_bases, merged, set_on
from strokes import save_strokes, to_points, to_strokes
from test_sketch import SketchConfig, house


def tok():
    return P.ScribeTokenizer(grid=0.0125, merges=P.learn_merges(P.ScribeTokenizer(grid=0.0125).encode_bases([to_points(house())]) * 4, 12))


def test_the_mark_splits_one_sequence_and_the_drawing_decodes_whole():
    st, s = tok(), house()
    t = marked(st, s[:2], s[2:])
    assert (t == st.WORD).sum() == 1
    k = int(np.flatnonzero(t == st.WORD)[0])
    assert (t[:k] == st.apply_merges(st.encode_bases([to_points(s[:2])])[0])).all()  # merges never cross the mark
    whole = st.apply_merges(st.encode_bases([to_points(s)])[0])
    assert np.allclose(st.decode_word(t[t < st.PAD], smooth=False), st.decode_word(whole, smooth=False))


def test_the_hole_is_one_stroke_between_two_marks():
    st, s = tok(), house()
    t = marked(st, s[:2], s[2:], around(s[2:]))
    marks = np.flatnonzero(t == st.WORD)
    assert len(marks) == 2
    assert (t[:marks[0]] == marked(st, s[:2], s[2:])[:marks[0]]).all()
    box = to_strokes(st.decode_word(t[t < st.PAD], smooth=False))
    assert len(box) == len(s) + 1 and np.allclose(box[2][[0, -1]], around(s[2:]), atol=st.grid / 2 + 1e-6)
    assert np.allclose(box[3][0], s[2][0], atol=st.grid / 2 + 1e-6)  # the strokes after the hole keep their place


def test_merging_many_sequences_at_once_gives_the_same_tokens():
    st, s = tok(), house()
    bases = [marked_bases(st, s[:k], s[k:], hole) for k in range(len(s)) for hole in (None, around(s[k:], 0.05))]
    assert all((a == st.apply_merges(b)).all() for a, b in zip(merged(st, bases), bases))


def test_a_cut_keeps_some_strokes_and_takes_the_others_in_their_order():
    s = [np.array([[x, 0.0], [x, 0.1]]) for x in np.linspace(0, 1, 9)]
    for seed in range(20):
        kept, gone = cut(to_points(s), np.random.default_rng(seed))
        assert kept and gone and len(kept) + len(gone) == 9
        xs = [g[0, 0] for g in gone]
        assert xs == sorted(xs)
    assert cut(to_points(s[:1]), np.random.default_rng(0)) is None


def test_a_thing_added_is_shrunk_onto_the_first_drawing():
    first, second = house(), [s * 3 + 5 for s in house()]
    put = np.concatenate(set_on(first, second, np.random.default_rng(1)))
    side = np.ptp(put, 0).max() / max(np.ptp(np.concatenate(first), 0).max(), 1e-6)
    assert 0.2 * np.exp(-0.3) - 1e-9 <= side <= 0.6 * np.exp(0.3) + 1e-9
    assert (put.mean(0) > -0.6).all() and (put.mean(0) < 1.6).all()


def test_items_are_learned_after_their_last_mark_and_told_one_thing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(0)
    save_strokes([{"id": f"a/{i}", "label": ("cat", "dog")[i % 2], "strokes": [s + rng.normal(0, 0.01, s.shape) for s in house()]}
                  for i in range(200)], "a.sketch.parquet")
    cfg = SketchConfig(dataset="a.sketch.parquet", vocab="a.sketch.parquet", tokens="tokens.json", n_merges=16, max_seq_length=512)
    train, test, st = P.create_datasets(cfg)
    train = inpainting(train)
    X, C, Y, _ = train.batch(range(64))
    marks = (X == st.WORD).sum(1)
    assert set(marks.tolist()) == {0, 1, 2}
    assert (Y == st.END).sum() == 64 and not (Y == st.WORD).any()
    for x, y, m in zip(X, Y, marks):
        last = int((x == st.WORD).nonzero()[-1]) if m else 0
        assert (y[:last] == P.IGNORE_INDEX).all() and y[last] == x[last + 1]
    assert {train.told.tok.decode(c) for c in C} <= {"cat", "dog", ""}
    assert len(inpainting(test).batch([0])) == 4
