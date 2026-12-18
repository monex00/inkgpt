"""The drawings of the light notebook (notebooks/inkgpt.py), made in advance by the pad's own steps: things added in a box
and parts rubbed out, on the scenes of notebooks/public/scenes.json, with the pad as it is (a model that sees the scene,
SigLIP 2 as a judge, things fitted into their box) and, for things added, the pad before (--before: a model that reads the
scene only as pen moves, the whole of it, the try that fills the box best). Written to notebooks/public/drawn.json.

    python tools/inkgpt_demo.py                # needs SigLIP 2 base (1.5 GB) for the judge
    python tools/inkgpt_demo.py --no_judge     # a quick look, without it
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [HERE, os.path.join(HERE, "inference"), os.path.join(HERE, "tools")]
import inpaint as I
import pengpt as P
import sketchpad as S
from strokes import to_points

# what to add to each scene, and where; None is a box on top of the first thing drawn, a hand wide
ADD = {"a cat": {"hat": None, "butterfly": [360, 170, 430, 230], "sun": [380, 30, 450, 100], "flower": [355, 385, 420, 455],
                 "ball": [340, 400, 390, 450], "bird": [330, 60, 410, 120]},
       "an elephant and a house": {"hat": None, "sun": [390, 30, 460, 100], "cloud": [150, 40, 270, 100], "bird": [270, 90, 340, 140],
                                   "flower": [225, 400, 275, 460], "star": [40, 40, 90, 90]},
       "a dog and a tree": {"hat": None, "sun": [390, 20, 460, 90], "bird": [250, 90, 320, 140], "butterfly": [205, 150, 260, 200],
                            "ball": [230, 400, 280, 450], "cloud": [120, 40, 240, 100]}}
# what to rub out: a scene, which of its drawings, and the seed of the cut
# and the pad's seed: each picked by eye from eight cuts (about half come out well)
ERASE = [("a cat", "cat", 4, 4), ("an elephant and a house", "elephant", 7, 15), ("an elephant and a house", "house", 8, 24), ("a dog and a tree", "dog", 8, 32)]
TRIES_OF = ("a cat", "butterfly")  # the request whose four tries are shown
COMPARE = [["an elephant and a house", "bird"], ["a cat", "butterfly"], ["a cat", "sun"]]  # the pad before against the pad now


def hat_box(strokes):
    # a box on top of a drawing, centred on its highest part
    p = np.concatenate(strokes)
    top = p[:, 1].min()
    cx = p[p[:, 1] < top + 25][:, 0].mean()
    return [[cx - 45, top - 55], [cx + 45, top + 5]]


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--checkpoint", default="out/inpaint_v6b/best.pt")
    a.add_argument("--before", default="out/inpaint_v5/best.pt")
    a.add_argument("--text_tower", default="out/release/siglip-text.npz")
    a.add_argument("--judge", default="google/siglip2-base-patch16-224")
    a.add_argument("--no_judge", action="store_true")
    a.add_argument("--scenes", default="notebooks/public/scenes.json")
    a.add_argument("--out", default="notebooks/public/drawn.json")
    args = a.parse_args(argv)
    import vectors
    I.text_tower(args.text_tower)
    model, ds, _, _ = P.load_for_sampling(args.checkpoint, "cpu")
    judge = None if args.no_judge else S.Judge(encoder=vectors.Siglip(args.judge))
    scenes = json.load(open(args.scenes))
    old_model, old_ds, _, _ = P.load_for_sampling(args.before, "cpu")
    now, before = S.Pad({"m": (model.eval(), ds, True)}, judge=judge), S.Pad({"m": (old_model.eval(), old_ds, True)})
    near, ranked, draws, seen = S.near, S.ranked, S.draws, {}

    def ask(pad, n, words, kept, gone=(), box=None, old=False):
        # the pad's answer; old: the pad before a close look and a judge
        S.near, S.ranked = (lambda s, b, reach=0: s, lambda t, h, j=None, stay=True: [max(t, key=lambda x: (x[1], I.filled(x[0], h)))[0]]) if old else (near, ranked)
        try:
            pad.ask = {"n": n, "model": "m", "words": words, "kept": kept, "gone": list(gone), "box": box}
        finally:
            S.near, S.ranked = near, ranked
        return [np.round(s, 1).tolist() for s in pad.answer["strokes"]], pad.answer["note"].split(" in ")[0] if pad.answer["strokes"] else pad.answer["note"]

    def keep(*x, **k):
        seen["tries"] = draws(*x, **k)
        return seen["tries"]
    out, n = {"scenes": [], "erased": []}, 0
    for sc in scenes:
        added = []
        for word, box in ADD[sc["name"]].items():
            n += 1
            first = sc["parts"][0]
            box = hat_box([np.array(s) for s in sc["strokes"][first[1]:first[2]]]) if box is None else [box[:2], box[2:]]
            S.draws = keep
            new, note = ask(now, n, word, sc["strokes"], box=box)
            if not new:  # refused: asked once more, as a press of "try again" on the pad would
                new, note = ask(now, n + 1000, word, sc["strokes"], box=box)
            S.draws = draws
            if (sc["name"], word) == TRIES_OF:
                tries = [[np.asarray(s)[:, :2] for s in t] for t, _ in seen["tries"]]
                ranks = [r for _, r in judge.ranks(tries, word)] if judge else [0] * len(tries)
                shown = next((k for k, (t, e) in enumerate(seen["tries"]) if new and e and len(t)), 0)
                out["tries"] = {"word": word, "strokes": [[np.round(s * 100, 1).tolist() for s in t] for t in tries], "ranks": ranks,
                                "ended": [bool(e) for _, e in seen["tries"]], "shown": shown}
            old, _ = ask(before, n, word, sc["strokes"], box=box, old=True)
            added.append({"word": word, "box": [list(map(float, b)) for b in box], "now": new, "note": note, "whole": old})
            print(sc["name"], word, "|", note, flush=True)
        out["scenes"].append({**sc, "added": added})
    for name, word, seed, n in ERASE:
        sc = next(s for s in scenes if s["name"] == name)
        _, i, j = next(p for p in sc["parts"] if p[0] == word)
        part = [np.array(s, float) for s in sc["strokes"][i:j]]
        cut = I.cut(to_points(part), np.random.default_rng(seed), tail=0)
        kept, gone = cut
        others = sc["strokes"][:i] + sc["strokes"][j:]
        new, note = ask(now, n, word, others + [np.round(s, 1).tolist() for s in kept], gone=[np.round(s, 1).tolist() for s in gone])
        beside = [p[0] for p in sc["parts"] if p[0] != word]
        out["erased"].append({"name": word + (f", beside {'an' if beside[0][0] in 'aeiou' else 'a'} {beside[0]}" if beside else ""), "kept": others + [np.round(s, 1).tolist() for s in kept],
                              "gone": [np.round(s, 1).tolist() for s in gone], "now": new, "note": note})
        print(name, word, "erased |", note, flush=True)
    out["compare"] = COMPARE
    out["user_test"] = {"known": len(S.KNOWN), "requests": 40, "refused": 0}  # out/scripts/user_test_v6b_crop.py, 2026-12-18
    json.dump(out, open(args.out, "w"), separators=(",", ":"))
    print(f"wrote {args.out}, {os.path.getsize(args.out):,} bytes")


if __name__ == "__main__":
    main()
