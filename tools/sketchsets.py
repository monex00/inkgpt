"""The public sketch sets PenGPT's paper lists, rebuilt as .sketch.parquet files named for the source each one is to the
released drawing model (quickdraw, tuberlin, sketchy, creative, differsketching, photosketch, seva, icons). Each drawing
is read from its own form (pen points, SVG paths, line segments), its longer side 1, y down, and kept with the points a
straight line cannot stand for. Quick, Draw! keeps only drawings the game recognized whose ink and stroke count lie in the
middle of their thing's (the paper's percentiles); the quality filter that ranks the rest is tools/sketchscore.py.

    python tools/sketchsets.py tuberlin --raw data/raw/tuberlin --out data/tuberlin.sketch.parquet

Where each set came from and its terms: data/raw/SOURCES.md. Several are for non-commercial research only.
"""
import argparse
import ast
import csv
import json
import math
import multiprocessing
import os
import re
import sys
import zipfile
import xml.etree.ElementTree as ET

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from strokes import corners, ink_length, normalize, save_strokes

TOL = 0.002  # of the longer side: closer than this to a straight line, a point goes
NUMBER = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
TOKEN = re.compile(r"[MmLlHhVvCcSsQqTtAaZz]|[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
ARGS = dict(zip("MLHVCSQTAZ", (2, 2, 1, 1, 6, 4, 4, 2, 7, 0)))


def bezier(p, n):
    # n + 1 points of a Bezier curve of any order through its control points p
    t, p = np.linspace(0, 1, n + 1)[:, None], np.asarray(p, float)
    k = len(p) - 1
    return sum(math.comb(k, i) * (1 - t) ** (k - i) * t ** i * p[i] for i in range(k + 1))


def arc(a, b, rx, ry, phi, large, sweep, n=16):
    # the SVG elliptical arc from a to b, as points after a (the endpoint form turned into the centre form, SVG 1.1 F.6.5)
    if not rx or not ry or np.allclose(a, b):
        return np.array([b], float)
    c, s = math.cos(math.radians(phi)), math.sin(math.radians(phi))
    dx, dy = (a[0] - b[0]) / 2, (a[1] - b[1]) / 2
    x1, y1 = c * dx + s * dy, -s * dx + c * dy
    rx, ry = abs(rx), abs(ry)
    lam = x1 ** 2 / rx ** 2 + y1 ** 2 / ry ** 2
    if lam > 1:
        rx, ry = rx * math.sqrt(lam), ry * math.sqrt(lam)
    num = rx ** 2 * ry ** 2 - rx ** 2 * y1 ** 2 - ry ** 2 * x1 ** 2
    f = math.sqrt(max(0.0, num / (rx ** 2 * y1 ** 2 + ry ** 2 * x1 ** 2))) * (-1 if large == sweep else 1)
    cx1, cy1 = f * rx * y1 / ry, -f * ry * x1 / rx
    cx, cy = c * cx1 - s * cy1 + (a[0] + b[0]) / 2, s * cx1 + c * cy1 + (a[1] + b[1]) / 2
    ang = lambda u, v: math.atan2(u[0] * v[1] - u[1] * v[0], u[0] * v[0] + u[1] * v[1])
    t0 = ang((1, 0), ((x1 - cx1) / rx, (y1 - cy1) / ry))
    dt = ang(((x1 - cx1) / rx, (y1 - cy1) / ry), ((-x1 - cx1) / rx, (-y1 - cy1) / ry))
    dt = dt - 2 * math.pi if not sweep and dt > 0 else dt + 2 * math.pi if sweep and dt < 0 else dt
    t = t0 + dt * np.linspace(0, 1, max(2, int(n * abs(dt) / math.pi) + 1))[1:]
    return np.c_[cx + rx * np.cos(t) * c - ry * np.sin(t) * s, cy + rx * np.cos(t) * s + ry * np.sin(t) * c]


def path(d, n=12):
    # an SVG path's d -> its subpaths, each an array of points; curves as n segments
    out, cur, pen, start, last, prev = [], [], np.zeros(2), np.zeros(2), None, ""
    toks, i, cmd = TOKEN.findall(d or ""), 0, None
    while i < len(toks):
        if toks[i].isalpha():
            cmd, i = toks[i], i + 1
            if cmd in "Zz":
                if cur:
                    cur.append(start.copy())
                pen, last, prev = start.copy(), None, "Z"
                continue
        if cmd is None:
            break
        k = ARGS[cmd.upper()]
        if i + k > len(toks) or any(t.isalpha() for t in toks[i:i + k]):
            break
        v, i, rel = [float(t) for t in toks[i:i + k]], i + k, cmd.islower()
        C = cmd.upper()
        if C == "M":
            if len(cur) > 1:
                out.append(np.array(cur))
            pen = pen + v if rel else np.array(v)
            start, cur, last = pen.copy(), [pen.copy()], None
            cmd = "l" if rel else "L"  # pairs after a move are lines
        elif C in "LHV":
            p = pen.copy()
            if C == "L":
                p = pen + v if rel else np.array(v)
            elif C == "H":
                p[0] = pen[0] + v[0] if rel else v[0]
            else:
                p[1] = pen[1] + v[0] if rel else v[0]
            cur, pen, last = cur + [p], p, None
        elif C in "CSQT":
            pts = np.array(v, float).reshape(-1, 2) + (pen if rel else 0)
            if C in "ST":  # the first handle mirrors the last one of a curve of the same kind
                h = 2 * pen - last if last is not None and prev in ("CS" if C == "S" else "QT") else pen
                pts = np.r_[[h], pts]
            ctrl = np.r_[[pen], pts]
            cur += list(bezier(ctrl, n)[1:])
            last, pen = ctrl[-2], ctrl[-1]
        elif C == "A":
            b = pen + v[5:7] if rel else np.array(v[5:7])
            cur += list(arc(pen, b, v[0], v[1], v[2], int(v[3]), int(v[4])))
            pen, last = b, None
        if not cur:
            cur = [pen.copy()]
        prev = C
    if len(cur) > 1:
        out.append(np.array(cur))
    return out


def ellipse(cx, cy, rx, ry, n=24):
    t = np.linspace(0, 2 * math.pi, n + 1)
    return np.c_[cx + rx * np.cos(t), cy + ry * np.sin(t)]


def matrix(spec):
    # an SVG transform attribute -> a 3x3 matrix
    m = np.eye(3)
    for name, args in re.findall(r"(\w+)\s*\(([^)]*)\)", spec or ""):
        a = [float(x) for x in NUMBER.findall(args)]
        if name == "matrix" and len(a) == 6:
            t = np.array([[a[0], a[2], a[4]], [a[1], a[3], a[5]], [0, 0, 1]])
        elif name == "translate":
            t = np.array([[1, 0, a[0]], [0, 1, a[1] if len(a) > 1 else 0], [0, 0, 1]])
        elif name == "scale":
            t = np.diag([a[0], a[1] if len(a) > 1 else a[0], 1])
        elif name == "rotate":
            c, s = math.cos(math.radians(a[0])), math.sin(math.radians(a[0]))
            t = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
            if len(a) == 3:
                t = matrix(f"translate({a[1]},{a[2]})") @ t @ matrix(f"translate({-a[1]},{-a[2]})")
        else:
            continue
        m = m @ t
    return m


def hidden(el):
    # drawn by nobody: switched off, or with neither line nor fill (a photo's frame, an icon's empty square)
    style = dict(re.findall(r"([\w-]+)\s*:\s*([^;]+)", el.get("style") or ""))
    has = lambda k: (style.get(k) or el.get(k) or "").strip()
    return has("display") == "none" or has("visibility") == "hidden" or has("stroke") == has("fill") == "none"


def shapes(svg):
    # an SVG document (text) -> its strokes, in document order, each shape's own and its groups' transforms applied;
    # what is hidden is left out
    try:
        root = ET.fromstring(svg)
    except ET.ParseError:  # prefixes of drawing programs (inkscape:, sodipodi:) that the file never declares
        root = ET.fromstring(re.sub(r'(<\/?|\s)[\w.-]+:(?=[\w.-]+[\s=>/])', r"\1", re.sub(r'\sxmlns:[\w.-]+="[^"]*"', "", svg)))
    out = []

    def walk(el, m):
        m = m @ matrix(el.get("transform"))
        tag, g = el.tag.split("}")[-1], lambda k: float(NUMBER.findall(el.get(k) or "0")[0] if NUMBER.findall(el.get(k) or "0") else 0)
        lines = []
        if tag == "path":
            lines = path(el.get("d"))
        elif tag in ("polyline", "polygon"):
            p = np.array([float(x) for x in NUMBER.findall(el.get("points") or "")]).reshape(-1, 2)
            lines = [np.r_[p, p[:1]] if tag == "polygon" and len(p) else p]
        elif tag == "line":
            lines = [np.array([[g("x1"), g("y1")], [g("x2"), g("y2")]])]
        elif tag in ("circle", "ellipse"):
            r = g("r")
            lines = [ellipse(g("cx"), g("cy"), r or g("rx"), r or g("ry"))]
        elif tag == "rect":
            x, y, w, h = g("x"), g("y"), g("width"), g("height")
            lines = [np.array([[x, y], [x + w, y], [x + w, y + h], [x, y + h], [x, y]])]
        for s in lines:
            if len(s) > 1:
                out.append((np.c_[s, np.ones(len(s))] @ m.T)[:, :2])
        for child in el:
            if child.tag.split("}")[-1] not in ("defs", "title", "desc", "metadata", "clipPath", "mask", "style") and not hidden(child):
                walk(child, m)

    walk(root, np.eye(3))
    return out


def drawing(ident, label, strokes, tol=TOL, least=0.005):
    # strokes in any units -> the record kept, or None: the longer side 1, the points a line stands for gone, specks gone
    strokes = normalize([s for s in strokes if len(s) > 1])
    if not strokes:
        return None
    strokes = [s[corners(s, tol)] for s in strokes if np.ptp(s, 0).max() > least]
    return {"id": ident, "label": label, "strokes": strokes} if strokes else None


# ---- the sets -------------------------------------------------------------------------------------------------------

def parallel(work, jobs):
    # the drawings of each job (a file, a folder), read by half of the machine's cores at once, in the jobs' order
    with multiprocessing.Pool(min(len(jobs), max(1, (os.cpu_count() or 2) // 2)) or 1) as pool:
        for got in pool.imap(work, jobs):
            yield from got


def quickdraw_thing(job, ink=(50, 98), count=(25, 99)):
    # one thing's recognized drawings whose ink length and stroke count lie between the paper's percentiles of that
    # thing's; per > 0 keeps so many of them at random. The lines are kept as text: parsed, a file is a gigabyte
    file, per = job
    lines, sizes, n = [], [], []
    with open(file, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("recognized"):
                lines.append(line)
                sizes.append(sum(math.hypot(a - b, c - d) for x, y in r["drawing"] for a, b, c, d in zip(x[1:], x, y[1:], y)))
                n.append(len(r["drawing"]))
    if not lines:
        return []
    sizes, n = np.array(sizes), np.array(n)
    lo, hi = np.percentile(sizes, ink), np.percentile(n, count)
    keep = np.flatnonzero((sizes >= lo[0]) & (sizes <= lo[1]) & (n >= hi[0]) & (n <= hi[1]))
    if per and len(keep) > per:
        keep = np.sort(np.random.default_rng(0).choice(keep, per, replace=False))
    rows = (json.loads(lines[k]) for k in keep)
    return [d for d in (drawing(f"quickdraw/{r['key_id']}", r["word"], [np.c_[x, y] for x, y in r["drawing"]]) for r in rows) if d]


def quickdraw(raw, per=0):
    yield from parallel(quickdraw_thing, [(os.path.join(raw, f), per) for f in sorted(os.listdir(raw)) if f.endswith(".ndjson")])


def tuberlin(raw):
    # TU-Berlin, 250 things x 80, SVG; read from a Hugging Face copy (kmewhort/tu-berlin-svgs): parquet files of svg and a
    # label number, whose names are in the copy's README.md
    import pyarrow.parquet as pq
    labels = dict(re.findall(r"^\s+'(\d+)': (.+)$", open(os.path.join(raw, "README.md"), encoding="utf-8").read(), re.M))
    for name in sorted(f for f in os.listdir(raw) if f.endswith(".parquet")):
        t = pq.read_table(os.path.join(raw, name))
        for k, (svg, lab) in enumerate(zip(t.column("svg").to_pylist(), t.column("label").to_pylist())):
            word = labels[str(lab)].strip().strip("'\"")
            d = drawing(f"tuberlin/{name.split('.')[0]}/{k}", re.sub(r"\s*\(.*\)", "", word), shapes(svg))
            if d:
                yield d


def sketchy_thing(folder):
    # one thing's sketches but those its authors marked invalid, and a few files that are cut short
    thing, out, bad = os.path.basename(folder), [], set()
    for f in os.listdir(folder):
        if f.startswith("invalid") and f.endswith(".txt"):
            with open(os.path.join(folder, f), encoding="utf-8") as t:
                bad |= set(t.read().split())
    for f in sorted(os.listdir(folder)):
        if f.endswith(".svg") and f[:-4] not in bad:
            try:
                with open(os.path.join(folder, f), encoding="utf-8") as t:
                    strokes = shapes(t.read())
            except ET.ParseError:
                continue
            out.append(drawing(f"sketchy/{thing}/{f[:-4]}", re.sub(r"\s*\(.*\)", "", thing.replace("_", " ")), strokes))
    return [d for d in out if d]


def sketchy(raw):
    # Sketchy (sketches-06-04), a folder of SVG files a thing
    root = os.path.join(raw, "sketches")
    yield from parallel(sketchy_thing, [e.path for e in sorted(os.scandir(root), key=lambda e: e.name) if e.is_dir()])


def creative(raw):
    # Creative Birds and Creative Creatures: each stroke a list of [x, y, next x, next y]; only reliable workers' sketches
    z = zipfile.ZipFile(next(os.path.join(raw, f) for f in os.listdir(raw) if f.endswith(".zip")))
    for name, word in (("creative_birds_json.txt", "bird"), ("creative_creatures_json.txt", "creature")):
        rows = json.load(z.open(next(n for n in z.namelist() if n.endswith(name))))
        for k, r in enumerate(rows):
            if not r.get("good_sample"):
                continue
            strokes = [np.r_[np.asarray(s, float)[:1, :2], np.asarray(s, float)[:, 2:]] for step in r["all_strokes"] for s in step if len(s)]
            d = drawing(f"creative/{word}/{k}", word, strokes)
            if d:
                d["description"] = r.get("description") or ""
                yield d
        del rows


def differsketching(raw):
    # DifferSketching (non-commercial research only): the freehand sketches, a json of strokes per sketch
    z = zipfile.ZipFile(next(os.path.join(raw, f) for f in os.listdir(raw) if f.endswith(".zip")))
    for name in sorted(n for n in z.namelist() if n.endswith(".json") and "/original_json/" in n and not n.startswith("__MACOSX")):
        r = json.load(z.open(name))
        strokes = [np.array([p[:2] for p in s["path"] if len(p) >= 2], float) for s in r["strokes"] if s.get("path")]
        thing = " ".join(os.path.basename(name)[:-5].split("_")[4:-1])  # N025_6_0_ABO_lamp_2: participant, view, try, source, thing, model
        d = drawing(f"differsketching/{os.path.basename(name)[:-5]}", thing or name.split("/")[-3].replace("_", " ").lower(), strokes)
        if d:
            yield d


def photosketch(raw):
    # Photo-Sketching (CC BY-NC-SA): contour drawings of outdoor photos, SVG; they have no thing, only "outdoor scene"
    z = zipfile.ZipFile(next(os.path.join(raw, f) for f in os.listdir(raw) if f.endswith(".zip")))
    for name in sorted(n for n in z.namelist() if n.startswith("sketch/") and n.endswith(".svg")):
        d = drawing(f"photosketch/{os.path.basename(name)[:-4]}", "outdoor scene", shapes(z.read(name).decode("utf-8", "replace")))
        if d:
            yield d


def seva(raw):
    # SEVA: drawings of THINGS concepts under time limits; the pen's points with start and move
    csv.field_size_limit(1 << 30)
    with open(next(os.path.join(raw, f) for f in os.listdir(raw) if f.endswith(".csv")), encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            try:
                pts = ast.literal_eval(r["strokes"])
            except (ValueError, SyntaxError):
                continue
            strokes = [np.array([[p["x"], p["y"]] for p in s if "x" in p], float) for s in pts]
            d = drawing(f"seva/{r['_id']}", r["concept"].replace("_", " "), strokes)
            if d:
                d["seconds"] = float(re.sub(r"\D", "", r["filename"].split("_")[-1]) or 0)
                yield d


FREE = {"MIT", "ISC", "Apache-2.0", "CC0-1.0", "CC-BY-4.0", "CC-BY-3.0", "Unlicense", "BSD-2-Clause", "BSD-3-Clause"}
# words of an icon's name that make it a sign of an interface, or a style with gaps or helping lines, not a drawing of a thing
GLYPHS = set("""a account add agent ai align alert api archive arrow arrows audio back badge bar block blueprint border bottom
brand broken category center chart check checkbox checked chevron chevrons circle clear close closed code col column columns
contract control copy corner cross currency cursor cut dash dashboard dashed data database decrease delete desc disabled
document dot dots double down download duo duocolor duotone edit empty end error event exclamation exit expand export file
files filter first flip folder format forward frame full git graph grid group half hexagon hide high history horizontal id
import in inbox increase indent info input insert interface label last layer layers layout left letter line link list load
loader log login logo logout low mark maximize mcp menu merge message minimize minus mode model more move network new next no
number octagon off on one open option order out page panel paragraph pause payment percent pin play plus point previous
question queue rate rectangle redo refresh reload remove report request reset resize right rotate row rows save scan search
section select selection send service set settings share sharp show sign signal slash small sort split square stack start
status step stop stroke sync tab tag test text three to toggle tone top transfer triangle turn two type u undo unlock up
update upload user users vertical view volume warning wifi x zodiac zoom""".split())


def icons(raw, licences=FREE):
    # the line icons of the open sets Iconify collects (drawn with strokes, not filled), from sets whose licence lets
    # them be used freely; an icon's name is its thing, its variants (outline, filled, numbers) and the interface's signs left out
    import tarfile
    t = tarfile.open(next(os.path.join(raw, f) for f in os.listdir(raw) if f.endswith(".tgz")))
    for member in sorted(m for m in t.getnames() if m.startswith("package/json/") and m.endswith(".json")):
        s = json.load(t.extractfile(member))
        info = s.get("info", {})
        if info.get("license", {}).get("spdx") not in licences:
            continue
        w, h = s.get("width", info.get("height", 24)), s.get("height", info.get("height", 24))
        seen = set()
        for name, icon in s.get("icons", {}).items():
            body = icon["body"]
            if 'stroke="currentColor"' not in body or 'fill="currentColor"' in body:
                continue  # drawn with lines only
            word = re.sub(r"(-(outline|line|linear|thin|light|regular|bold|filled|fill|solid|sharp|rounded|round|alt|sketch|\d+))+$", "", name)
            parts = word.split("-")
            if word in seen or len(word) < 3 or len(parts) > 3 or any(w in GLYPHS or re.search(r"\d", w) for w in parts):
                continue
            seen.add(word)
            svg = f'<svg viewBox="0 0 {icon.get("width", w)} {icon.get("height", h)}">{body}</svg>'
            try:
                d = drawing(f"icons/{s.get('prefix', member)}/{name}", word.replace("-", " "), shapes(svg))
            except ET.ParseError:
                continue
            if d:
                d["licence"] = info["license"]["spdx"]
                yield d


SETS = {f.__name__: f for f in (quickdraw, tuberlin, sketchy, creative, differsketching, photosketch, seva, icons)}
LICENCE = {"quickdraw": "CC BY 4.0", "tuberlin": "CC BY 4.0", "sketchy": "not found", "creative": "none stated",
           "differsketching": "non-commercial research only", "photosketch": "CC BY-NC-SA 4.0", "seva": "not stated (repo MIT)",
           "icons": "per icon set: MIT, ISC, Apache-2.0, CC0, CC BY, BSD"}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("set", choices=sorted(SETS))
    p.add_argument("--raw", default="", help="the downloaded set's folder, data/raw/<set> by default")
    p.add_argument("--per", type=int, default=0, help="Quick, Draw! only: so many candidates a thing (0 keeps all)")
    p.add_argument("--limit", type=int, default=0, help="stop after so many drawings (a quick look)")
    p.add_argument("--out", default="")
    args = p.parse_args(argv)
    raw = args.raw or os.path.join("data", "raw", "iconify" if args.set == "icons" else args.set)
    out = args.out or os.path.join("data", f"{args.set}.sketch.parquet")
    rows = []
    for d in SETS[args.set](raw, **({"per": args.per} if args.set == "quickdraw" else {})):
        rows.append(d)
        if len(rows) % 20000 == 0:
            print(f"{len(rows):,} drawings", flush=True)
        if args.limit and len(rows) >= args.limit:
            break
    save_strokes(rows, out, about={"source": f"{args.set}, read by tools/sketchsets.py", "license": LICENCE[args.set]})
    print(f"wrote {len(rows):,} drawings of {len({r['label'] for r in rows}):,} things to {out}")


if __name__ == "__main__":
    main()
