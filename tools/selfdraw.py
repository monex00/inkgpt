"""Drawings made by a drawing checkpoint itself, as a .sketch.parquet to fine-tune on in its own style: many of each of
Quick, Draw!'s categories, the ones that SigLIP 2 finds closest to their word kept.

    python tools/selfdraw.py --checkpoint out/release/sketch.pt --per 150 --keep 0.7 --out data/selfdraw.sketch.parquet

With --source they are drawn in the style of one of the checkpoint's sources; --first also drops the drawings that SigLIP 2
finds closer to another of the words than to their own.
"""
import argparse
import os
import sys
import urllib.request

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "inference"), os.path.join(ROOT, "tools")]
import pengpt as P
from inpaint import text_tower
from quickdraw import CATEGORIES
from strokes import corners, save_strokes, to_strokes


@torch.no_grad()
def draw(model, dataset, texts, seed, temperature=0.6, guidance=2.0, tokens=0, source=""):
    # the strokes of one drawing for each text, the longer side 1; None where the model did not end its drawing
    st, device = dataset.stroke_tok, next(model.parameters()).device
    told = torch.from_numpy(np.stack([dataset.encode_text(t) for t in texts])).to(device)
    out = model.generate(torch.full((len(texts), 1), st.BOS, device=device), told, tokens or dataset.cfg.max_seq_length - 1,
                         temperature=temperature, end_token=st.END, pad_token=st.PAD, guidance=guidance,
                         source=torch.tensor([P.source_id(dataset, source)] * len(texts), device=device),
                         blank=torch.from_numpy(dataset.encode_text(""))[None].to(device),
                         generator=torch.Generator(device).manual_seed(seed))
    return [tidy(to_strokes(st.decode(t))) if (t == st.END).any() else None for t in out[:, 1:].cpu().numpy()]


def tidy(strokes):
    strokes = [s for s in strokes if len(s) > 1]
    if not strokes:
        return None
    p = np.concatenate(strokes)
    lo, side = p.min(0), np.ptp(p, 0).max()
    return [(s[corners(s, 0.004 * side)] - lo) / side for s in strokes] if side > 0.1 else None


def best(rows, scores, keep):
    # the share of each label's drawings with the highest scores, in the order they came
    labels, kept = np.array([r["label"] for r in rows]), []
    for label in dict.fromkeys(labels):
        of = np.flatnonzero(labels == label)
        kept += list(of[np.argsort(-scores[of], kind="stable")[:max(1, round(keep * len(of)))]])
    return [rows[i] for i in sorted(kept)]


def score(rows):
    # how close each drawing is to its word, and whether no other word is closer
    import vectors
    from guidance import picture
    enc, labels = vectors.Siglip(), sorted({r["label"] for r in rows})
    told, own = enc.texts([f"a drawing of {w}" for w in labels]).astype(np.float32), np.array([labels.index(r["label"]) for r in rows])
    seen = [enc.images(np.stack([picture(r["strokes"]) for r in rows[k:k + 512]])).astype(np.float32) for k in range(0, len(rows), 512)]
    close = np.concatenate(seen) @ told.T
    return close[np.arange(len(rows)), own], close.argmax(1) == own


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", default="out/release/sketch.pt")
    p.add_argument("--text_tower", default="out/release/siglip-text.npz")
    p.add_argument("--categories", default="", help="comma-separated; Quick, Draw!'s 345 when empty")
    p.add_argument("--per", type=int, default=150, help="drawings made of each category")
    p.add_argument("--keep", type=float, default=0.7, help="the share of them to keep; 1 keeps all and needs no SigLIP 2")
    p.add_argument("--first", action="store_true", help="drop the ones closer to another of the words than to their own")
    p.add_argument("--source", default="", help="a source of the checkpoint whose style to draw in")
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--tokens", type=int, default=0, help="the longest drawing, in tokens; 0 for the model's limit")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--out", default="data/selfdraw.sketch.parquet")
    args = p.parse_args(argv)
    words = [w for w in args.categories.split(",") if w] or urllib.request.urlopen(CATEGORIES).read().decode().split("\n")
    words = [w.strip() for w in words if w.strip()]
    text_tower(args.text_tower)
    model, dataset, _, _ = P.load_for_sampling(args.checkpoint, args.device)
    asked, rows = [w for w in words for _ in range(args.per)], []
    for k in range(0, len(asked), args.batch):
        some = asked[k:k + args.batch]
        made = draw(model.eval(), dataset, [w if (k + i) % 2 else f"a {w}" for i, w in enumerate(some)], args.seed + k, tokens=args.tokens,
                    source=args.source)
        rows += [{"id": f"selfdraw/{args.seed}/{k + i}", "label": w, "strokes": s} for i, (w, s) in enumerate(zip(some, made)) if s]
        print(f"{k + len(some):,}/{len(asked):,} drawn, {len(rows):,} finished", flush=True)
    if args.keep < 1 or args.first:
        del model
        close, first = score(rows)
        if args.first:
            rows, close = [r for r, ok in zip(rows, first) if ok], close[first]
        rows = best(rows, close, args.keep)
    save_strokes(rows, args.out, about={"source": f"drawn by {os.path.basename(args.checkpoint)}", "license": "the checkpoint's"})
    print(f"wrote {len(rows):,} drawings of {len({r['label'] for r in rows})} categories to {args.out}")


if __name__ == "__main__":
    main()
