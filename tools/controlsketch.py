"""ControlSketch drawings (SwiftSketch, Arar et al. 2025) as a .sketch.parquet: each is 32 cubic Bezier strokes, laid on the
main lines of a generated picture. Read from ControlSketch-Part (Du et al. 2026), its three splits together, the longer side 1.

    python tools/controlsketch.py --out data/controlsketch.sketch.parquet

Keep the file's name: the released drawing model knows "controlsketch" as one of its sources. --also adds drawings of other
words in this style (tools/selfdraw.py --source controlsketch), so that they are learned as one source.
"""
import argparse
import os
import sys
import urllib.request

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from strokes import corners, normalize, read_strokes, save_strokes

FILES = "https://huggingface.co/datasets/duxiaodan/ControlSketch-Part/resolve/f4ed6126ea9cd2f09823f133be2e2915220ad283/data/"
SPLITS = ("train", "validation", "test")  # the first two have the same 15 categories, the last the other 85
ABOUT = {"source": "ControlSketch (SwiftSketch), read from ControlSketch-Part",
         "license": "CC BY 4.0 says ControlSketch-Part; ControlSketch itself states none"}


def curve(p, n=24):
    # one row of 8 numbers, start, two handles and end of a cubic Bezier, as n + 1 points
    p, t = np.asarray(p, float).reshape(4, 2), np.linspace(0, 1, n + 1)[:, None]
    return ((1 - t) ** 3 * p[0] + 3 * (1 - t) ** 2 * t * p[1] + 3 * (1 - t) * t ** 2 * p[2] + t ** 3 * p[3]).round(6)


def drawing(row, tol=0.002):
    # y already points down; the points that a straight line can stand for go, and so do strokes too short to see
    strokes = normalize([curve(p) for p in row["path_data"]])
    strokes = [s[corners(s, tol)] for s in strokes or [] if np.ptp(s, 0).max() > 0.005]
    return {"id": f"controlsketch/{row['sketch_id']}", "label": row["category"], "strokes": strokes} if strokes else None


def split(name, cache):
    import pyarrow.parquet as pq
    path = os.path.join(cache, name + ".parquet")
    if not os.path.exists(path):
        os.makedirs(cache, exist_ok=True)
        urllib.request.urlretrieve(FILES + name + "-00000-of-00001.parquet", path + ".part")
        os.replace(path + ".part", path)
    return pq.read_table(path, columns=["category", "sketch_id", "path_data"]).to_pylist()


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--per", type=int, default=0, help="at most so many drawings a category; 0 keeps all")
    p.add_argument("--also", default="", help="another .sketch.parquet whose drawings are added")
    p.add_argument("--cache", default="data/controlsketch_raw", help="where the downloaded files are kept")
    p.add_argument("--out", default="data/controlsketch.sketch.parquet")
    args = p.parse_args(argv)
    rows, count = [], {}
    for name in SPLITS:
        for row in split(name, args.cache):
            if args.per and count.get(row["category"], 0) >= args.per:
                continue
            d = drawing(row)
            if d:
                rows.append(d)
                count[d["label"]] = count.get(d["label"], 0) + 1
        print(f"{name}: {len(rows):,} drawings so far", flush=True)
    about = dict(ABOUT)
    if args.also:
        rows += read_strokes(args.also)
        count.update(dict.fromkeys((r["label"] for r in rows), 1))
        about["source"] += f", and {os.path.basename(args.also)}"
    save_strokes(rows, args.out, about=about)
    print(f"wrote {len(rows):,} drawings of {len(count)} categories to {args.out}")


if __name__ == "__main__":
    main()
