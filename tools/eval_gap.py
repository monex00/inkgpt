"""Fixed requests to compare models that fill a gap, answered the way the pad answers them.

make writes the requests once, before any model is trained on them: 64 large erasures (four parts of the notebook's
scenes and the tree, eight cuts each, the first 32 those of the erasure study of 2026-12-15; 24 held-out ControlSketch
drawings beside another one; 8 more from the tree), and 20 scenes of three or four held-out ControlSketch drawings, each
asked once to draw a part again and once to add a thing in an empty place. Ten of them are timed.

run answers them with one model through the pad's own steps (frame, crop or not, tries, judge, fitting) and keeps every
answer, the time each took, and for an erasure how close the first answer is to what was erased (F at 4% of the part).

    python tools/eval_gap.py make --out out/gapbench.json
    python tools/eval_gap.py run --model out/inpaint_v5/best.pt --bench out/gapbench.json --out out/gapbench_v5.pkl
"""
import argparse
import json
import os
import pickle
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [HERE, os.path.join(HERE, "inference"), os.path.join(HERE, "tools")]
import inpaint as I
from strokes import StrokeFile, held_out, to_points, to_strokes

STUDY = [("a cat", "cat"), ("an elephant and a house", "elephant"), ("an elephant and a house", "house"), ("a dog and a tree", "dog")]
ADD = ["sun", "cloud", "star", "bird", "hat", "flower", "tree", "butterfly", "ball", "heart"]


def plain(strokes):
    return [np.round(np.asarray(s, float)[:, :2], 1).tolist() for s in strokes if len(s) > 1]


def erasure(part, others, word, seed, least_kept=0.0, **cut):
    # a large part of one drawing erased; with least_kept, cut again until that share of its ink stays, so the part
    # erased is not the whole drawing
    ink = lambda strokes: sum(np.hypot(*np.diff(np.asarray(s, float)[:, :2], axis=0).T).sum() for s in strokes)
    for k in range(50):
        kp, gp = I.cut(to_points(part), np.random.default_rng(seed + 7919 * k), tail=0, **cut)
        if ink(kp) >= least_kept * ink(part):
            break
    span = float(np.ptp(np.concatenate(part), 0).max())
    return dict(kind="erase", word=word, kept=plain(others + kp), gone=plain(gp), box=None, span=span)


def on_pad(drawings, side=400.0, mid=240.0):
    # drawings in the data's units, set beside one another, then the whole scene in the middle of the pad
    p = np.concatenate([np.concatenate(d) for d in drawings])
    at, k = (p.min(0) + p.max(0)) / 2, side / max(np.ptp(p, 0).max(), 1e-6)
    return [[(s - at) * k + mid for s in d] for d in drawings]


def make(out, rows=None):
    f = StrokeFile(os.path.join(HERE, "data/controlsketch.sketch.parquet"))
    label = lambda j: f.tables["label"][f.cols["label"][j]]
    scenes = {s["name"]: s for s in json.load(open(os.path.join(HERE, "notebooks/public/scenes.json")))}
    reqs = []
    for name, word in STUDY + [("a dog and a tree", "tree")]:
        sc = scenes[name]
        _, i, j = next(p for p in sc["parts"] if p[0] == word)
        part, others = [np.array(s, float) for s in sc["strokes"][i:j]], [np.array(s, float) for s in sc["strokes"][:i] + sc["strokes"][j:]]
        reqs += [erasure(part, others, word, seed, 0.0 if (name, word) in STUDY else 0.4) for seed in range(1, 9)]  # the study's cuts as they were
    rng = np.random.default_rng(2026)
    pool = rng.permutation(np.flatnonzero(held_out(f, 50)) if rows is None else np.asarray(rows))
    take = iter(pool)  # 48 drawings for the erasures beside another, then the scenes'
    for _ in range(24):
        a, b = next(take), next(take)
        first = f.strokes(a)
        scene = on_pad([first, I.beside(first, f.strokes(b), rng)])
        reqs.append(erasure(scene[0], scene[1], label(a), int(rng.integers(1 << 30)), least_kept=0.4, least=0.25, most=0.4))
    for _ in range(20):
        rows_ = [next(take) for _ in range(3 + int(rng.random() < 0.5))]
        drawings = [f.strokes(rows_[0])]
        for r in rows_[1:]:
            drawings.append(I.beside(sum(drawings, []), f.strokes(r), rng))
        scene = on_pad(drawings)
        k = int(rng.integers(len(scene)))
        reqs.append(erasure(scene[k], sum(scene[:k] + scene[k + 1:], []), label(rows_[k]), int(rng.integers(1 << 30)), least_kept=0.4, least=0.25, most=0.4))
        ink = np.concatenate(sum(scene, []))
        for _ in range(500):  # an empty place, the size of a small thing, on the pad
            lo = rng.uniform(20, 480 - 20 - 72, 2)
            if not ((ink >= lo - 10) & (ink <= lo + 82)).all(1).any():
                break
        reqs.append(dict(kind="add", word=ADD[int(rng.integers(len(ADD)))], kept=plain(sum(scene, [])), gone=[],
                         box=np.round([lo, lo + 72], 1).tolist(), span=72.0))
    for i, r in enumerate(reqs):
        r["id"] = i
    timed = [0, 8, 16, 24, 32] + [i for i, r in enumerate(reqs) if r["kind"] == "add"][:5]
    json.dump({"requests": reqs, "timed": timed}, open(out, "w"))
    print(f"{len(reqs)} requests: {sum(r['kind'] == 'erase' for r in reqs)} erasures, {sum(r['kind'] == 'add' for r in reqs)} additions; "
          f"{len(timed)} timed -> {out}")


def dense(strokes, d):
    out = [np.zeros((0, 2))]
    for q in strokes:
        q = np.asarray(q, float)[:, :2]
        for a, b in zip(q[:-1], q[1:]):
            n = max(1, int(np.hypot(*(b - a)) / d))
            out.append(a + (b - a) * np.linspace(0, 1, n, endpoint=False)[:, None])
        out.append(q[-1:])
    return np.concatenate(out)


def f_score(ink, gone, span):
    # how close what was drawn is to what was erased: points of each within 4% of the part of the other
    tol = 0.04 * span
    a, b = dense(ink, tol / 4), dense(gone, tol / 4)
    if not len(a) or not len(b):
        return 0.0
    d = np.sqrt(((a[:, None] - b[None]) ** 2).sum(-1))
    p, r = (d.min(1) < tol).mean(), (d.min(0) < tol).mean()
    return float(2 * p * r / max(p + r, 1e-9))


def run(model_path, bench, out, judge=None, device="cpu", only=None):
    import pengpt as P
    import sketchpad as S
    I.text_tower(os.path.join(HERE, "out/release/siglip-text.npz"))
    model, ds, _, _ = P.load_for_sampling(model_path, device)
    model.eval()
    if judge:
        import vectors
        judge = S.Judge(encoder=vectors.Siglip(judge))
    pad = S.Pad({"m": (model, ds, True)}, judge=judge)
    b = json.load(open(bench))
    reqs = [r for r in b["requests"] if only is None or r["id"] in only]
    got = []
    for r in reqs:
        ask = dict(n=r["id"], model="m", words=r["word"], kept=r["kept"], gone=r["gone"], **({"box": r["box"]} if r["box"] else {}))
        t, err = time.perf_counter(), ""
        try:
            answers = pad.draw(ask)
        except Exception as e:  # a scene too long for the model, say: the pad shows the error, the bench counts a miss
            answers, err = [], f"{type(e).__name__}: {e}"
        sec = time.perf_counter() - t
        score = f_score(answers[0], r["gone"], r["span"]) if answers and r["kind"] == "erase" else None
        got.append(dict(id=r["id"], answers=[[np.asarray(s).tolist() for s in a] for a in answers], seconds=sec, error=err, f=score))
        print(f"{r['id']:3d} {r['kind']:5s} {r['word']:12s} {sec:5.1f}s {len(answers)} answers"
              + (f" F {score:.2f}" if score is not None else "") + (f" {err[:60]}" if err else ""), flush=True)
    pickle.dump({"model": model_path, "judge": bool(judge), "answers": got}, open(out, "wb"))
    timed = [g["seconds"] for g in got if g["id"] in b["timed"]]
    if timed:
        print(f"timed: median {np.median(timed):.2f}s over {len(timed)}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)
    m = sub.add_parser("make")
    m.add_argument("--out", default="out/gapbench.json")
    r = sub.add_parser("run")
    r.add_argument("--model", required=True)
    r.add_argument("--bench", default="out/gapbench.json")
    r.add_argument("--out", required=True)
    r.add_argument("--judge", default="", help="a SigLIP 2 model for the pad's judge, e.g. google/siglip2-base-patch16-224")
    r.add_argument("--device", default="cpu")
    r.add_argument("--timed", action="store_true", help="only the timed requests")
    args = p.parse_args(argv)
    if args.command == "make":
        return make(args.out)
    only = set(json.load(open(args.bench))["timed"]) if args.timed else None
    run(args.model, args.bench, args.out, args.judge or None, args.device, only)


if __name__ == "__main__":
    main()
