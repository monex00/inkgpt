import numpy as np
import torch

import inpaint
import pengpt as P
from inpaint import around, beside, cut, filled, inpainting, marked, marked_bases, merged, redraw, set_on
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


def test_a_thing_beside_the_first_hardly_covers_it():
    first = house()
    lo, hi = around(first)
    side = (hi - lo).max()
    for seed in range(40):
        a, b = around(beside(first, [s * 3 + 5 for s in house()], np.random.default_rng(seed)))
        assert 0.4 - 1e-9 <= (b - a).max() / side <= 2 + 1e-9
        assert np.minimum(b - lo, hi - a).min() <= 0.05 * side + 1e-9


def test_the_try_kept_came_to_an_end_and_fills_the_hole(monkeypatch):
    s = house()
    hole = around(s, 0.02)
    trail = s + [np.array([[k, 0.0], [k + 0.1, 0.0]]) for k in range(2, 9)]
    assert np.isclose(filled(s, hole), 1) and filled(trail, hole) < 0.3 and filled([], hole) == 0
    assert filled([q + 5 for q in s], hole) == 0
    tries = [(trail, True), (s[:1], True), (s, True), ([], True), (s, False)]
    monkeypatch.setattr(inpaint, "draws", lambda *a, **how: tries)
    assert redraw(None, None, [], "house", hole) is s
    tries[:] = [([], True), (trail, False), (s, True)]
    assert redraw(None, None, [], "house") is s  # with no hole, one that came to an end and drew something


def test_tries_are_drawn_in_one_batch_and_split_from_the_strokes_kept():
    st, s = tok(), house()
    full = st.apply_merges(marked_bases(st, s[:2], s[2:], around(s[2:])))
    first = int(np.flatnonzero(full == st.WORD)[-1]) + 1

    class Model(torch.nn.Linear):
        def generate(self, seq, context, most, source, blank, enough, **how):
            assert enough == 3 and seq.shape == (3, first + 1) and context.shape == (3, 4) and source.shape == (3,) and blank.shape == (1, 4)
            rest = torch.tensor([[*full[first:], st.END, st.PAD], [st.END] + [st.PAD] * (len(full) - first + 1), [*full[first:], *full[-2:]]])
            return torch.cat([seq, rest], 1)

    class Data:
        stroke_tok, sources, cfg = st, ("",), P.DataConfig(max_seq_length=512)
        encode_text = staticmethod(lambda text: np.zeros(4, np.float32))
    got = inpaint.draws(Model(1, 1), Data, s[:2], "house", around(s[2:]), tries=3)
    assert [end for _, end in got] == [True, True, False]
    assert len(got[0][0]) == len(s) - 2 and not got[1][0]
    assert np.allclose(got[0][0][0][0][:2], s[2][0], atol=st.grid)


def test_a_try_may_begin_with_the_pen_put_down_where_asked():
    st, s = tok(), house()
    start = np.array(s[2][0][:2], float)  # the first new stroke drawn from where the pen is put down
    full = st.apply_merges(marked_bases(st, s[:2], s[2:], around(s[2:])))
    pre = st.apply_merges(marked_bases(st, s[:2], [start[None]], around(s[2:]))[:-1])

    class Model(torch.nn.Linear):
        def generate(self, seq, context, most, source, blank, enough, **how):
            assert seq.shape[1] == len(pre) + 1  # the prompt ends with the pen put down at start, not lifted
            first = int(np.flatnonzero(full == st.WORD)[-1]) + 1
            rest = st.apply_merges(marked_bases(st, s[:2], s[2:], around(s[2:])))[first:]
            body = st.decode_word(rest)  # the strokes to draw, as points; drawn on from the start, without its first hop
            new = st.apply_merges(st.encode_bases([np.r_[[[*start, 1]], body[1:]]])[0])
            return torch.cat([seq, torch.tensor([[*new[int(np.flatnonzero(new == st.DOWN)[0]) + 1:], st.END]] * len(seq))], 1)

    class Data:
        stroke_tok, sources, cfg = st, ("",), P.DataConfig(max_seq_length=512)
        encode_text = staticmethod(lambda text: np.zeros(4, np.float32))
    got = inpaint.draws(Model(1, 1), Data, s[:2], "house", around(s[2:]), tries=2, start=start)
    assert all(end for _, end in got) and len(got[0][0]) == len(s) - 2
    assert np.allclose(got[0][0][0][0][:2], start, atol=st.grid)  # the model's first stroke is the one begun at start


def drawings(path):
    rng = np.random.default_rng(0)
    save_strokes([{"id": f"a/{i}", "label": ("cat", "dog")[i % 2], "strokes": [s + rng.normal(0, 0.01, s.shape) for s in house()]}
                  for i in range(200)], path)


def test_a_part_erased_in_a_scene_leaves_the_other_things_whole(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    drawings("a.sketch.parquet")
    cfg = SketchConfig(dataset="a.sketch.parquet", vocab="a.sketch.parquet", tokens="tokens.json", n_merges=16, max_seq_length=512)
    train, _, st = P.create_datasets(cfg)
    train = inpainting(train)
    train.plain, train.add, train.hole, train.scene = 0, 0, 0, 1
    n, counts = len(house()), set()
    for seed in range(30):
        base, new, told, *_ = train.plan(np.random.default_rng(seed))
        mark = int(np.flatnonzero(base == st.WORD)[0])
        kept, whole = (to_strokes(st.decode_word(t, smooth=False)) for t in (base[:mark], np.delete(base, mark)))
        assert len(to_strokes(new)) < n and len(whole) % n == 0 and len(whole) - len(kept) == len(to_strokes(new))
        assert abs(np.ptp(around(whole), 0).max() - 1) < 4 * st.grid  # the scene is as large as one drawing
        counts.add(len(whole) // n)
    assert counts == {2, 3}


def test_items_are_learned_after_their_last_mark_and_told_one_thing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    drawings("a.sketch.parquet")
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


def test_a_batch_stops_once_enough_of_it_came_to_an_end(monkeypatch):
    st = tok()
    model = P.PenTransformer(P.ModelConfig(n_layer=1, n_head=2, n_embd=32, vocab_size=st.vocab_size, block_size=64, context_vocab_size=9,
                                           context_block_size=4))
    scores = torch.zeros(3, 1, st.vocab_size)
    scores[:2, 0, st.END], scores[2, 0, 0] = 9, 9  # the third never ends
    monkeypatch.setattr(model, "logits", lambda *a: scores.clone())
    out = lambda **how: model.generate(torch.full((3, 1), st.BOS), torch.zeros(3, 4, dtype=torch.long), 40, do_sample=False,
                                       end_token=st.END, pad_token=st.PAD, **how)
    assert out(enough=2).shape[1] == 2 and out().shape[1] == 41
