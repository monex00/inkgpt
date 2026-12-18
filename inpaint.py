"""Erase part of a drawing and draw it again, or add to a drawing what a caption asks for.

A drawing is one token sequence whose pen position adds up along it, so the strokes to draw go after the strokes that
stay, in one sequence, behind a mark: the WORD token, which drawings never use. Where to draw can be said too: the
hole, as one stroke from its top left to its bottom right corner, then a second mark. The model learns to draw what is
missing after the last mark. Training mixes three kinds of item:

- a part erased: the strokes whose centres fall in a random square, or the last few strokes, move behind the mark;
- a thing added: a second drawing of another kind, shrunk and set on the first, goes behind the mark, and the model
  is told only what the second one is;
- a whole drawing, as before, so the model still draws from nothing.

In half of the first two kinds the drawing is one of two or three things in a scene, drawn before or after it.

    python inpaint.py vectors --dataset data/quickdraw.sketch.parquet          # the vectors the drawings are told
    python inpaint.py train --init out/release/sketch.pt --dataset data/quickdraw.sketch.parquet --out_dir out/inpaint
"""
import argparse
import os
import sys
from dataclasses import fields, replace

import numpy as np
import torch

sys.path[:0] = [os.path.dirname(os.path.abspath(__file__)), os.path.join(os.path.dirname(os.path.abspath(__file__)), "inference")]
import pengpt as P
from strokes import to_points, to_strokes


def cut(points, rng, tail=0.3, least=0.12, most=0.35):
    # the strokes that stay and the strokes to draw again: those whose centres fall in a square around one stroke's
    # centre, or (tail of the time) the last few strokes; None when there is nothing to split
    strokes = to_strokes(points)
    n = len(strokes)
    if n < 2:
        return None
    c = np.array([s.mean(0) for s in strokes])
    gone = np.zeros(n, bool)
    if rng.random() >= tail:
        p = np.concatenate(strokes)
        half = rng.uniform(least, most) * max(np.ptp(p, 0).max(), 1e-6)
        gone = (np.abs(c - c[rng.integers(n)]) <= half).all(1)
    if gone.all() or not gone.any():
        gone = np.arange(n) >= n - rng.integers(1, max(1, n // 2) + 1)
    return [s for s, g in zip(strokes, gone) if not g], [s for s, g in zip(strokes, gone) if g]


def around(strokes, spare=0.0):
    # the box of some strokes as two corners, top left and bottom right; spare (a number, or one for each side) widens it
    p = np.concatenate(strokes)
    lo, hi = p.min(0), p.max(0)
    return np.stack([lo, hi]) + np.array([[-1.0], [1.0]]) * spare


def marked_bases(st, kept, new, hole=None):
    # one sequence: the strokes kept, a mark, the hole and a second mark if it is given, the strokes to draw; before
    # merges, so that none crosses a mark
    parts = [kept, [np.asarray(hole, float)], new] if hole is not None else [kept, new]
    base = st.encode_bases([to_points(sum(parts, []))])[0]
    ends = [len(st.encode_bases([to_points(sum(parts[:k], []))])[0]) if sum(parts[:k], []) else 0 for k in range(1, len(parts))]
    return np.insert(base, ends, st.WORD).astype(np.int64)


def marked(st, kept, new, hole=None):
    return st.apply_merges(marked_bases(st, kept, new, hole))


def merged(st, bases):
    # all sequences in one pass over the merges, as encode_many does: a pass costs about the same for one or for hundreds
    out = st.apply_merges(np.concatenate([np.r_[b, st.PAD] for b in bases]).astype(np.int64))
    return [w[:-1] for w in np.split(out, np.flatnonzero(out == st.PAD) + 1)[:-1]]


def ink(strokes, lo, side, size):
    # the strokes as a picture of size pixels a side, of the square with low corner lo and this side: a row is a y, a
    # column an x; dots half a pixel apart along each stroke, each shared between the four pixels around it
    img = np.zeros((size + 2, size + 2), np.float32)
    for s in strokes:
        p = (np.asarray(s, float)[:, :2] - lo) / side * size - 0.5
        p = np.r_[p, p] if len(p) == 1 else p
        n = np.maximum(np.ceil(np.hypot(*np.diff(p, axis=0).T) * 2), 1).astype(int)
        t = np.concatenate([np.arange(k) / k for k in n] + [[1.0]])
        a = np.r_[np.repeat(p[:-1], n, 0), p[-1:]]
        q = a + t[:, None] * (np.r_[np.repeat(p[1:], n, 0), p[-1:]] - a)
        q = q[((q > -1) & (q < size)).all(1)]
        i, f = np.floor(q).astype(int), q - np.floor(q)
        for dx, dy in ((0, 0), (1, 0), (0, 1), (1, 1)):
            w = (f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1])
            np.add.at(img, (i[:, 1] + dy + 1, i[:, 0] + dx + 1), w)
    return np.minimum(img[1:-1, 1:-1], 1.0)


def views(kept, hole=None, size=96, reach=1.0, least=0.15):
    # what the model sees: the strokes kept and the hole, twice, all of them and around the hole (reach sides of it on
    # each side, as the pad crops); each view its ink, its hole and its frame, flat, as the model's Eye reads them
    boxes = ([around(kept)] if kept else []) + ([np.asarray(hole, float)] if hole is not None else [])
    def square(lo, hi, grow):
        side = max(np.ptp([lo, hi], 0).max() * grow, least)
        return (lo + hi) / 2 - side / 2, side
    frames = [square(np.min([b[0] for b in boxes], 0), np.max([b[1] for b in boxes], 0), 1.1) if boxes else (np.zeros(2), 1.0)]
    frames.append(square(*np.asarray(hole, float), 1 + 2 * reach) if hole is not None else frames[0])
    out, where = [], []
    for lo, side in frames:
        img = np.zeros((2, size, size), np.float32)
        img[0] = ink(kept, lo, side, size)
        if hole is not None:
            (a, b), (c, d) = np.clip(np.rint((np.asarray(hole, float) - lo) / side * size), 0, size).astype(int)
            img[1, b:d, a:c] = 1.0
        out.append(img.ravel()), where.append(np.r_[lo, side])
    return np.concatenate(out + where).astype(np.float32)


def kept_near(st, kept, hole, most):
    # the strokes kept nearest the hole that fit in most tokens before merges, in their order
    if hole is None or not kept:
        return kept
    c = np.asarray(hole, float).mean(0)
    far = [np.min(np.hypot(*(s[:, :2] - c).T)) for s in kept]
    sizes = [len(b) for b in st.encode_bases([to_points([s]) for s in kept])]
    take, used = set(), 0
    for k in np.argsort(far):
        if used + sizes[k] > most:
            break
        take.add(k)
        used += sizes[k]
    return [s for k, s in enumerate(kept) if k in take]


def set_on(first, second, rng, least=0.2, most=0.6):
    # the second drawing shrunk, squeezed a little and put somewhere on the first's box (or a little past its edges)
    a, b = np.concatenate(first), np.concatenate(second)
    lo, hi = a.min(0), a.max(0)
    k = rng.uniform(least, most) * max(np.ptp(a, 0).max(), 1e-6) / max(np.ptp(b, 0).max(), 1e-6)
    k = k * np.exp(rng.uniform(-0.3, 0.3, 2))
    at = lo + rng.uniform(-0.2, 1.2, 2) * (hi - lo)
    mid = (b.min(0) + b.max(0)) / 2
    return [(s - mid) * k + at for s in second]


def beside(first, second, rng, least=0.4, most=2.0):
    # the second drawing next to the first, more often at its left or right than above or below it, smaller or larger
    a, b = np.concatenate(first), np.concatenate(second)
    lo, hi, side = a.min(0), a.max(0), max(np.ptp(a, 0).max(), 1e-6)
    k = np.exp(rng.uniform(np.log(least), np.log(most))) * side / max(np.ptp(b, 0).max(), 1e-6)
    at, d, way = lo + rng.uniform(0, 1, 2) * (hi - lo), int(rng.random() < 0.3), rng.choice([-1, 1])
    at[d] = (lo if way < 0 else hi)[d] + way * (k * np.ptp(b, 0)[d] / 2 + rng.uniform(-0.05, 0.4) * side)
    return [(s - (b.min(0) + b.max(0)) / 2) * k + at for s in second]


class InpaintDataset(P.PenDataset):
    plain, add, hole, scene = 0.15, 0.35, 0.85, 0.5
    image_size, image_kept = 0, -1  # the model's: pictures of the scene, and which strokes kept go in the sequence

    def batch(self, indices):
        plans = [self.plan(np.random.default_rng([self.seed, int(i)])) for i in indices]
        tokens = merged(self.stroke_tok, [base for base, *_ in plans])
        return tuple(torch.stack(t) for t in zip(*[self.item(t, *rest) for t, (_, *rest) in zip(tokens, plans)]))

    def plan(self, rng):
        chosen, words, rng = self.draw(rng)
        chosen, points, st = chosen[:1], words[0], self.stroke_tok
        where = lambda new: around(new, rng.uniform(0.01, 0.08, (2, 2))) if rng.random() < self.hole else None
        roll, first = rng.random(), to_strokes(points)
        split = None if self.add <= roll < self.add + self.plain else (first, []) if roll < self.add else cut(points, rng)
        if split is None:
            return st.encode_bases([points])[0], points, chosen, rng, self.blank()
        mine = next(g for g in self.groups if self.source_ids[g[0]] == self.source_ids[chosen[0]])
        kept, new = split
        if rng.random() < self.scene:
            rest = []
            for _ in range(1 + (rng.random() < 0.3)):
                rest.append(beside(first + sum(rest, []), to_strokes(self.bank_points[mine[rng.integers(len(mine))]]), rng))
            box = around(first + sum(rest, []))  # the scene takes the place and the size of one drawing
            fit = lambda strokes: [(s - box.mean(0)) / max(np.ptp(box, 0).max(), 1e-6) for s in strokes]
            first, new, rest = fit(first), fit(new), [fit(r) for r in rest]
            rest.insert(rng.integers(len(rest) + 1), fit(kept))
            kept = sum(rest, [])
        if roll < self.add:
            other = mine[rng.integers(len(mine))]
            if self.bank_texts[other] == self.bank_texts[chosen[0]]:
                return st.encode_bases([points])[0], points, chosen, rng, self.blank()
            new, chosen = set_on(first if rng.random() < 0.5 else kept, to_strokes(self.bank_points[other]), rng), [other]
        hole = where(new)
        if not self.image_size:
            return marked_bases(st, kept, new, hole), to_points(new), chosen, rng, None
        k = self.image_kept
        told = kept if k < 0 else kept_near(st, kept, hole, 2 * k) if k and hole is not None else []
        return marked_bases(st, told, new, hole), to_points(new), chosen, rng, views(kept, hole, self.image_size)

    def blank(self):
        return views([], None, self.image_size) if self.image_size else None

    def encode_text(self, told, *hints):
        # with an Eye, words alone come with blank pictures: a drawing from nothing, wherever a context is made of words
        c = super().encode_text(told, *hints)
        return np.r_[c, self.blank()] if self.image_size else c

    def item(self, tokens, points, told, rng, seen=None):
        # told: the drawing whose words the model hears, the whole one for a part of it, or the one added; seen: the
        # pictures of the scene for a model with an Eye, blank for a drawing from nothing
        if len(tokens) > self.cfg.max_seq_length - 2:
            tokens, seen = self.stroke_tok.encode_many([self.bank_points[told[0]]])[0], self.blank()
        x, context, y, source = self.make_item(*self.join(told, [tokens], [points], rng))
        if seen is not None:
            context[-len(seen):] = torch.from_numpy(seen)
        marks = torch.nonzero(x == self.stroke_tok.WORD)
        if len(marks):
            y[:int(marks[-1])] = P.IGNORE_INDEX  # only the strokes to draw are learned, not the ones given
        return x, context, y, source


def inpainting(dataset, cfg=None):
    # the dataset's items become gap items; with a model config, pictures of the scene for a model with an Eye
    for part in (dataset, *getattr(dataset, "parts", {}).values(), *getattr(dataset, "seen", {}).values()):
        part.__class__ = InpaintDataset
        if cfg is not None:
            part.image_size, part.image_kept = cfg.image_size, cfg.image_kept
    return dataset


@torch.no_grad()
def draws(model, dataset, kept, text, hole=None, temperature=0.6, guidance=2.0, seed=0, source="", mark=True, tries=1, start=None):
    # the strokes the model draws behind the mark, after the strokes kept (in the frame of the whole drawing), in the
    # hole (two corners) if it is given, as many times as tries in one batch, each with whether it came to an end;
    # three in four are enough to stop, so one that runs away is not waited for; without the mark it only continues the
    # drawing, which is all the released model can do; start: a point where the pen is put down before the model takes
    # over, so that the first new stroke begins there (a free end a part erased leaves)
    st, device, cfg = dataset.stroke_tok, next(model.parameters()).device, getattr(model, "cfg", P.ModelConfig())
    kept, seen = list(kept), views(list(kept), hole, cfg.image_size) if cfg.image_size else np.zeros(0, np.float32)
    if cfg.image_size:
        kept = kept if cfg.image_kept < 0 else kept_near(st, kept, hole, 2 * cfg.image_kept) if cfg.image_kept and hole is not None else []
    pre = marked(st, kept, [], hole if mark else None) if kept or (mark and hole is not None) else np.full(int(mark), st.WORD, np.int64)
    pre = pre if mark else pre[pre != st.WORD]
    if start is not None:  # the pen moved to the point and put down, not lifted: the model goes on from there
        bases = marked_bases(st, kept, [np.asarray(start, float)[None, :2]], hole if mark else None)
        pre = st.apply_merges(bases[:-1] if bases[-1] == st.UP else bases)
    seq = torch.tensor([[st.BOS, *pre]] * tries, device=device)
    words = lambda c: c[:len(c) - len(seen)] if getattr(dataset, "image_size", 0) else c  # blank pictures off, the scene's on
    told = lambda text: torch.from_numpy(np.r_[words(dataset.encode_text(text)), seen])[None].to(device)
    out = model.generate(seq, told(text).expand(tries, -1), dataset.cfg.max_seq_length - 1 - seq.shape[1],
                         temperature=temperature, end_token=st.END, pad_token=st.PAD,
                         source=torch.tensor([P.source_id(dataset, source)] * tries, device=device), guidance=guidance,
                         blank=told(""), generator=torch.Generator(device).manual_seed(seed), enough=tries - tries // 4)
    strokes = lambda tokens: to_strokes(st.decode_word(tokens[tokens < st.PAD]))
    held = len(strokes(pre)) - (start is not None)  # the stroke begun at start is the model's first
    return [(strokes(np.r_[pre, st.before_end(new)])[held:], st.END in new) for new in out[:, seq.shape[1]:].cpu().numpy()]


def filled(strokes, hole, spare=0.02):
    # how well the box of some strokes matches the hole: the area they share over the area they cover together
    if not strokes:
        return 0.0
    a, b = around(strokes, spare), np.asarray(hole, float)
    area = lambda lo, hi: np.prod(np.maximum(hi - lo, 0.0))
    both = area(np.maximum(a[0], b[0]), np.minimum(a[1], b[1]))
    return both / max(area(*a) + area(*b) - both, 1e-9)


def redraw(model, dataset, kept, text, hole=None, **how):
    # the try that came to an end and fills the hole best: now and then one runs away in a trail of dashes
    return max(draws(model, dataset, kept, text, hole, **how),
               key=lambda t: (t[1], bool(t[0]) if hole is None else filled(t[0], hole)))[0]


def text_tower(path):
    # the release's 8-bit SigLIP 2 text tower (inference/words.py) in place of the full model, for captions
    import vectors
    from words import Words
    enc = Words(path)

    class Tower:
        def texts(self, texts):
            return np.stack([enc(t) for t in texts])
    vectors.encoder = lambda name="siglip": Tower()
    P.Vectors.encoder = Tower()


def finetune(init, data_overrides, train_cfg, model_overrides=None):
    # train from a released checkpoint on other data: its model, merges, sources and data config, the files and
    # options given; the datasets learn to inpaint; model_overrides may give it an Eye, which starts new
    ckpt = P.read_checkpoint(init)
    data_cfg = replace(P.restore(ckpt["data_config"]), **data_overrides)
    model_cfg = replace(ckpt["model_config"], **(model_overrides or {}))
    make, build = P.create_datasets, P.build

    def datasets(cfg, merges=None, sources=None):
        train, test, st = make(cfg, merges or ckpt["merges"], sources or ckpt["sources"])
        for part in (p for rows in getattr(train.told, "columns", {}).values() for p in rows.parts):
            part.group, part.block = len(part), (0, np.asarray(part))  # in memory: random rows are slow to read from the file
        return inpainting(train, model_cfg), inpainting(test, model_cfg), st

    def started(cfg):
        model = build(cfg)
        missing, unexpected = model.load_state_dict(ckpt["model"], strict=False)
        assert not unexpected and all(k.startswith("eye.") for k in missing), (missing, unexpected)
        return model
    P.create_datasets, P.build = datasets, (lambda cfg: started(cfg) if not train_cfg.resume else build(cfg))
    try:
        P.need_vectors(data_cfg) if data_cfg.vectors else None
        P.train(data_cfg, model_cfg, train_cfg)
    finally:
        P.create_datasets, P.build = make, build


def write_vectors(path, label, image):
    # the vector table beside a drawing file, laid out as vectors.py reads it: int8 rows, one column each
    import json
    import pyarrow as pa
    import pyarrow.parquet as pq
    from strokes import StrokeFile
    from vectors import order, said, table_path
    f, cols = StrokeFile(path), {}
    for name, v in (("image", image), ("label", label)):
        a = np.rint(v / np.maximum(np.abs(v).max(-1, keepdims=True), 1e-12) * 127).astype(np.int8)
        cols[name] = pa.FixedSizeListArray.from_arrays(pa.array(a.ravel()), a.shape[1])
    table = pa.table({"id": pa.array([f.tables["id"][j] for j in f.cols["id"]]), **cols})
    meta = {"encoder": "siglip", "order": str(order(f)), "said": json.dumps({"image": said(f, "image"), "label": said(f, "label")})}
    pq.write_table(table.replace_schema_metadata(meta), table_path(path), row_group_size=1024)


def vectors_command(args):
    # label: each drawing's caption through the text tower; image: the drawing seen by the full SigLIP 2 image tower,
    # or with --text_only the caption again (for a quick run without the image tower)
    from strokes import StrokeFile
    f = StrokeFile(args.dataset)
    labels = [f.tables["label"][j] for j in f.cols["label"]]
    if args.text_tower:
        text_tower(args.text_tower)
    import vectors
    enc = vectors.encoder()
    kinds = sorted(set(labels))
    told = dict(zip(kinds, enc.texts(kinds).astype(np.float32)))
    label = np.stack([told[t] for t in labels])
    if args.text_only:
        image = label
    else:
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "tools"))
        from guidance import picture
        full = vectors.Siglip()
        image = []
        for k in range(0, len(f), 512):
            image.append(full.images(np.stack([picture(f.strokes(j)) for j in range(k, min(k + 512, len(f)))])).astype(np.float32))
            if k // 512 % 20 == 0:
                print(f"{k + len(image[-1]):,}/{len(f):,} pictures seen", flush=True)
        image = np.concatenate(image)
    write_vectors(args.dataset, label, image)
    print(f"wrote {'caption' if args.text_only else 'picture'} and caption vectors of {len(f):,} drawings beside {args.dataset}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    v = sub.add_parser("vectors", help="the vectors table a drawing file needs to train the drawing model")
    v.add_argument("--dataset", required=True)
    v.add_argument("--text_tower", default="out/release/siglip-text.npz", help="captions through this 8-bit tower; empty for the full model")
    v.add_argument("--text_only", action="store_true")
    t = sub.add_parser("train", help="fine-tune a released drawing model to inpaint")
    t.add_argument("--init", default="out/release/sketch.pt")
    t.add_argument("--dataset", required=True)
    t.add_argument("--holdout", type=int, default=50)
    t.add_argument("--max_train", type=int, default=0)
    t.add_argument("--text_tower", default="out/release/siglip-text.npz")
    for f in fields(P.TrainConfig):
        if f.name not in ("resume",):
            kind = type(f.default)
            t.add_argument(f"--{f.name}", type=(lambda s: s.lower() in ("1", "true", "yes")) if kind is bool else kind, default=f.default)
    t.add_argument("--resume", default="")
    t.add_argument("--image_size", type=int, default=0, help="give the model an Eye: pictures of the scene this many pixels a side")
    t.add_argument("--image_kept", type=int, default=-1, help="with an Eye, the strokes kept in the sequence too: all (-1), none (0), or up to this many tokens near the hole")
    args = p.parse_args(argv)
    if args.command == "vectors":
        return vectors_command(args)
    if args.text_tower:
        text_tower(args.text_tower)
    train_cfg = P.TrainConfig(**{f.name: getattr(args, f.name) for f in fields(P.TrainConfig)})
    finetune(args.init, {"dataset": args.dataset, "vocab": args.dataset, "tokens": "", "holdout": args.holdout, "max_train": args.max_train},
             train_cfg, {"image_size": args.image_size, "image_kept": args.image_kept} if args.image_size else None)


if __name__ == "__main__":
    main()
