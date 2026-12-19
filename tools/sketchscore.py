"""Rank the drawings of a .sketch.parquet by how well they are drawn and keep the best of each thing, as PenGPT's paper
does with a vision model and a CLIP probe, here with SigLIP 2 alone: how much closer a drawing is to its own thing than
to any other thing (margin), and how much closer to "a clean, simple line drawing of" it than to "a messy, unfinished
scribble of" it (clean). The quality is the two together, each in its own spread.

    python tools/sketchscore.py data/tuberlin.sketch.parquet --keep 0.5 --out data/real/tuberlin.sketch.parquet --vectors

The scores stay in the file written (margin, clean, first), so that a smaller share can be kept of it without looking
again. --vectors writes the table that training needs beside it, from the same look. --words gives the other things, a
file's labels: for a set of one or two things, or of so many that near synonyms are among them. Small runs on a CPU:
--model google/siglip2-base-patch16-224 --device cpu --limit 500.
"""
import argparse
import multiprocessing
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "tools")]
from strokes import StrokeFile, read_strokes, save_strokes


def z(v):
    return (v - v.mean()) / max(v.std(), 1e-6)


def pictures(drawings):
    from guidance import picture
    return np.stack([picture([np.asarray(s)[:, :2] for s in d]) for d in drawings])


def looks(drawings, enc, batch=1024, workers=0, log=None):
    # each drawing as SigLIP 2 sees it; the pictures are drawn by the workers, which a GPU would otherwise wait for
    parts = [drawings[k:k + batch] for k in range(0, len(drawings), batch)]
    pool = multiprocessing.Pool(workers) if workers else None
    seen = []
    try:
        for k, x in enumerate(pool.imap(pictures, parts) if pool else map(pictures, parts)):
            seen.append(enc.images(x).astype(np.float16))
            if log and k % 20 == 0:
                log(f"{min((k + 1) * batch, len(drawings)):,} of {len(drawings):,} drawings seen")
    finally:
        pool and pool.terminate()
    return np.concatenate(seen)


def scores(labels, seen, enc, words=None, batch=2048):
    # margin: closeness to its thing less the closest other; clean: closeness to a clean drawing less a scribble of it
    labels = [str(w) for w in labels]
    kinds = sorted(set(labels))
    others = sorted({str(w) for w in words}) if words is not None else kinds
    tell = lambda how, things: enc.texts([f"{how} of {w}" for w in things]).astype(np.float32)
    mine, told = tell("a drawing", kinds), tell("a drawing", others)
    better = tell("a clean, simple line drawing", kinds) - tell("a messy, unfinished scribble", kinds)
    place, where = {w: k for k, w in enumerate(kinds)}, {w.lower(): k for k, w in enumerate(others)}
    own, same = np.array([place[w] for w in labels]), np.array([where.get(w.lower(), -1) for w in labels])
    margin, clean = np.zeros(len(labels), np.float32), np.zeros(len(labels), np.float32)
    for k in range(0, len(labels), batch):
        part = slice(k, k + batch)
        x, o, s = np.asarray(seen[part], np.float32), own[part], same[part]
        close, there = x @ told.T, np.flatnonzero(s >= 0)
        close[there, s[there]] = -1  # its own thing is not another
        margin[part], clean[part] = (x * mine[o]).sum(1) - close.max(1), (x * better[o]).sum(1)
    return margin, clean


def quality(margin, clean):
    return z(margin) + z(clean)


def best(labels, score, keep=1.0, most=0):
    # the best share of each thing's drawings, at most `most` of each when given, in the order they came
    by, out = {}, []
    for i, w in enumerate(labels):
        by.setdefault(str(w), []).append(i)
    for of in map(np.array, by.values()):
        n = max(1, round(keep * len(of)))
        out += list(of[np.argsort(-score[of], kind="stable")[:min(n, most) if most else n]])
    return np.sort(np.array(out, int))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("file")
    p.add_argument("--out", required=True)
    p.add_argument("--model", default="", help="default: the encoder of the drawing model's vectors (vectors.py)")
    p.add_argument("--device", default=None)
    p.add_argument("--keep", type=float, default=1.0, help="the share of each thing's drawings kept, the best first")
    p.add_argument("--most", type=int, default=0, help="at most so many of each thing")
    p.add_argument("--first", action="store_true", help="only drawings closer to their own thing than to any other")
    p.add_argument("--words", default="", help="a .sketch.parquet whose labels are the other things (default: the file's own)")
    p.add_argument("--vectors", action="store_true", help="also write the vectors table, which training needs, beside --out")
    p.add_argument("--workers", type=int, default=0, help="processes that draw the pictures")
    p.add_argument("--limit", type=int, default=0, help="only so many drawings, at random (a quick look)")
    args = p.parse_args(argv)
    rows, about = read_strokes(args.file), StrokeFile(args.file).about()
    if args.limit and len(rows) > args.limit:
        rows = [rows[i] for i in np.sort(np.random.default_rng(0).choice(len(rows), args.limit, replace=False))]
    labels, enc, seen = [r["label"] for r in rows], None, None
    if args.vectors or not {"margin", "clean"} <= set(rows[0]):
        import vectors
        enc = vectors.Siglip(args.model or vectors.MODEL, args.device)
        seen = looks([r["strokes"] for r in rows], enc, workers=args.workers, log=lambda m: print(m, flush=True))
        words = StrokeFile(args.words).tables["label"] if args.words else None
        for r, m, c in zip(rows, *scores(labels, seen, enc, words)):
            r["margin"], r["clean"], r["first"] = float(m), float(c), int(m > 0)
    q = quality(np.array([r["margin"] for r in rows]), np.array([r["clean"] for r in rows]))
    first = np.array([r["first"] for r in rows], bool)
    pool = np.flatnonzero(first) if args.first else np.arange(len(rows))
    keep = pool[best([labels[i] for i in pool], q[pool], args.keep, args.most)]
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    save_strokes([rows[i] for i in keep], args.out, about={**about, "quality": "tools/sketchscore.py"})
    if args.vectors:
        from inpaint import write_vectors
        kinds = sorted({str(labels[i]) for i in keep})
        told = dict(zip(kinds, enc.texts(kinds).astype(np.float32)))
        write_vectors(args.out, np.stack([told[str(labels[i])] for i in keep]), seen[keep].astype(np.float32))
    print(f"kept {len(keep):,} of {len(rows):,} drawings, {100 * first.mean():.0f}% of them recognized first, in {args.out}")


if __name__ == "__main__":
    main()
