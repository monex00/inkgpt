import numpy as np
import torch

import inpaint
import pengpt as P
from inpaint import around, ink, inpainting, views
from strokes import to_strokes
from test_inpaint import drawings
from test_sketch import SketchConfig, house


def test_ink_lands_where_the_stroke_is():
    img = ink([np.array([[0.1, 0.5], [0.9, 0.5]])], np.zeros(2), 1.0, 20)
    assert set(np.flatnonzero(img.sum(1) > 0.5)) <= {9, 10} and img.max() <= 1
    assert img[9:11, 3:16].sum(0).min() > 0.9  # no gaps along it
    assert ink([np.array([[5.0, 5.0], [6.0, 6.0]])], np.zeros(2), 1.0, 20).sum() == 0  # outside the frame


def test_the_views_see_the_scene_and_the_hole_each_in_its_frame():
    hole, n = np.array([[0.2, 0.2], [0.4, 0.4]]), 32
    v = views(house(), hole, n)
    pics, frames = v[:2 * 2 * n * n].reshape(2, 2, n, n), v[-6:].reshape(2, 3)
    lo, side = frames[0, :2], frames[0, 2]
    assert (lo <= 0).all() and (lo + side >= 1).all()  # all of the house
    assert np.allclose(frames[1], [0.0, 0.0, 0.6])  # the hole and one side of it all round
    assert pics[1, 1].sum() == 100 and pics[1, 1, 11:21, 11:21].all()
    assert pics[0, 0].sum() > pics[1, 0].sum() > 0
    assert views([], None, n)[:-6].sum() == 0


def dataset(tmp_path, monkeypatch, kept):
    monkeypatch.chdir(tmp_path)
    drawings("a.sketch.parquet")
    cfg = SketchConfig(dataset="a.sketch.parquet", vocab="a.sketch.parquet", tokens="tokens.json", n_merges=16, max_seq_length=512)
    train, _, st = P.create_datasets(cfg)
    train = inpainting(train, P.ModelConfig(image_size=32, image_kept=kept))
    train.plain, train.add, train.hole = 0, 0, 1
    return train, st


def test_the_pictures_show_what_is_kept_and_never_what_was_erased(tmp_path, monkeypatch):
    train, st = dataset(tmp_path, monkeypatch, -1)
    shown, views_ = [], inpaint.views
    monkeypatch.setattr(inpaint, "views", lambda kept, hole, size: shown.append((kept, hole)) or views_(kept, hole, size))
    for seed in range(10):
        base, new, _, _, seen = train.plan(np.random.default_rng(seed))
        kept, hole = shown[-1]
        marks = np.flatnonzero(base == st.WORD)
        assert len(kept) == len(to_strokes(st.decode_word(base[:marks[0]], smooth=False))) and len(seen) == len(views_([], None, 32))
        assert not any(len(k) == len(n) and np.allclose(k, n) for k in kept for n in to_strokes(new))
        assert np.allclose(hole, around(to_strokes(new)), atol=0.09)  # the hole is the place of what was erased


def test_arm_a_draws_from_the_hole_alone_and_arm_b_from_a_few_strokes_near_it(tmp_path, monkeypatch):
    train, st = dataset(tmp_path, monkeypatch, 0)
    for seed in range(10):
        base, *_, seen = train.plan(np.random.default_rng(seed))
        marks = np.flatnonzero(base == st.WORD)
        assert marks[0] == 0 and len(marks) == 2 and len(to_strokes(st.decode_word(base[:marks[1]][1:], smooth=False))) == 1
        assert seen[:2 * 32 * 32].sum() > 0  # the scene is in the picture, not in the sequence
    train.image_kept = 60
    lengths = [np.flatnonzero(train.plan(np.random.default_rng(seed))[0] == st.WORD)[0] for seed in range(10)]
    assert 0 < max(lengths) <= 120
    x, c, y, _ = train.batch(range(8))
    assert c.shape[1] == len(train.encode_text("")) and (y != P.IGNORE_INDEX).any()


def tiny(image=16):
    st = P.ScribeTokenizer(grid=0.0125)
    return st, P.PenTransformer(P.ModelConfig(n_layer=2, n_head=2, n_embd=32, vocab_size=st.vocab_size, block_size=64,
                                              context_vocab_size=10, context_block_size=4, context_slots=1, context_width=8,
                                              context_dim=8, n_sources=2, pen_rotary=True, image_size=image))


def test_the_eye_is_new_and_what_it_sees_changes_what_the_pen_does():
    torch.manual_seed(0)
    st, model = tiny()
    _, plain = tiny(0)
    model.eval()  # no source dropped at random
    missing, unexpected = model.load_state_dict(plain.state_dict(), strict=False)
    assert not unexpected and missing and all(k.startswith("eye.") for k in missing)
    for block in model.blocks:  # new blocks do not listen to the context yet: their output starts at zero
        torch.nn.init.normal_(block.cross_attn.proj.weight, std=0.1)
    words, seq = torch.randn(1, 8), torch.tensor([[st.BOS, st.WORD, 3, 4, 5]])
    look = lambda kept, hole: torch.cat([words, torch.from_numpy(views(kept, hole, 16))[None]], 1)
    a = model(seq, look(house(), around(house()[2:])))[0]
    assert torch.equal(a, model(seq, look(house(), around(house()[2:])))[0])
    assert not torch.allclose(a, model(seq, look(house()[:1], around(house()[2:])))[0])
    model.train()
    model(seq, look(house(), None), targets=seq)[1].backward()
    assert model.eye.stem[0].weight.grad.abs().sum() > 0


def test_tries_with_an_eye_start_from_the_hole_and_see_the_strokes_kept():
    torch.manual_seed(0)
    st, model = tiny()
    model.cfg.image_kept = 0

    class Data:
        stroke_tok, sources, cfg = st, ("",), P.DataConfig(max_seq_length=40)
        encode_text = staticmethod(lambda text: np.zeros(8, np.float32))
    seen = []
    generate = model.generate
    model.generate = lambda seq, context, *a, **k: seen.append((seq, context, k["blank"])) or generate(seq, context, *a, **k)
    got = inpaint.draws(model, Data, house()[:2], "house", around(house()[2:]), tries=2)
    seq, context, blank = seen[0]
    assert len(got) == 2 and seq[0, 1] == st.WORD and (seq[0] == st.WORD).sum() == 2
    assert context.shape == (2, 8 + model.eye.size) and context[0, 8:].sum() > 0 and torch.equal(blank[0, 8:], context[0, 8:])


def test_context_keys_worked_out_once_change_nothing():
    torch.manual_seed(0)
    st, m = tiny()
    m.eval()
    for b in m.blocks:
        torch.nn.init.normal_(b.cross_attn.proj.weight, std=0.1)
    idx = torch.randint(0, st.vocab_size, (2, 12)); pen = m.pen_deltas[idx].cumsum(1)
    rot = P.pen_rotary_tables(torch.arange(12), pen, 16)
    c, mask = P.rms_norm(torch.randn(2, 5, 32)), torch.ones(2, 1, 1, 5, dtype=torch.bool)
    with torch.no_grad():
        a = m.logits(m.embed(idx, pen), c, mask, rot)
        b = m.logits(m.embed(idx, pen), [blk.cross_attn.keys(c) for blk in m.blocks], mask, rot)
    assert torch.equal(a, b)
