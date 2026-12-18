"""A pad to try the drawing models in a notebook: draw or ask for a drawing, rub out strokes, and have a model draw
what is missing, or what the words ask for in the place marked for it.

    pad = Pad({"sketch.pt": (model, dataset, False), "inpaint": (model, dataset, True)})   # True: it knows marks and holes
    pad = Pad(models, judge=Judge())   # shows only a try that SigLIP 2 takes for the words, or says it could not draw them
"""
import difflib
import os
import sys
import time

import anywidget
import numpy as np
import traitlets

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from inpaint import around, draws, filled
from strokes import corners

TRIES = 4  # drawings made at once for each request, the best one shown
SIDE = 480  # the pad's side in pixels; a drawing asked from nothing fills 70% of it
REACH = 1.0  # the strokes the model sees: those within this many sides of the place marked, so a small thing gets the grid's detail
TOP = 5  # a try is taken for the words when no more than this many known words are closer to it
ERASE_TRIES = 8  # for a part erased, whose tries differ most in how they join what is left
JOIN = 0.02  # a free end is reached when new ink comes this close to it (a share of the model's frame)
STITCH = 0.05  # a new stroke that ends this close to a free end it does not reach is drawn on to it
STARTS = 2  # of the tries for a part erased, this many free ends each get two that start there, the pen put down on it
KNOWN = [w.strip() for w in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "words.txt"), encoding="utf-8") if w.strip()]

JS = """
function render({ model, el }) {
  const W = SIDE, add = (tag, props, to) => to.appendChild(Object.assign(document.createElement(tag), props))
  const bar = add('div', {}, el), cv = add('canvas', {width: 2 * W, height: 2 * W}, el), note = add('div', {}, el)
  const mono = 'var(--marimo-monospace-font, ui-monospace, monospace)'
  bar.style.cssText = `display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin-bottom:6px;font:13px ${mono}`
  cv.style.cssText = `width:min(${W}px,100%);aspect-ratio:1;height:auto;border:1px solid #d8d2c6;border-radius:8px;background:#fbf9f4;touch-action:none;cursor:crosshair;display:block`
  note.style.cssText = `font:12px ${mono};color:#6d6f71;margin-top:4px;min-height:1.4em`
  const who = add('select', {}, bar)
  for (const n of model.get('models')) add('option', {value: n, textContent: n}, who)
  who.value = model.get('models').at(-1)
  const words = add('input', {placeholder: 'what to draw: cat, then hat', size: 24}, bar), known = add('datalist', {id: 'known' + Math.random()}, el)
  for (const w of model.get('known')) add('option', {value: w}, known)
  words.setAttribute('list', known.id)
  const go = add('button', {textContent: 'draw'}, bar), tool = add('button', {textContent: 'eraser'}, bar), spot = add('button', {textContent: 'where'}, bar)
  const undo = add('button', {textContent: 'undo'}, bar), clear = add('button', {textContent: 'clear'}, bar)
  const example = add('button', {textContent: 'example'}, bar), scenes = model.get('examples')
  const other = add('button', {textContent: 'another'}, bar)
  for (const b of bar.children) b.style.cssText = `border:1px solid #c9c2b4;border-radius:6px;padding:3px 10px;background:#fbf9f4;color:#383b3e;font:inherit`
  if (model.get('models').length < 2) who.style.display = 'none'  // one model: nothing to choose
  if (!scenes.length) example.style.display = 'none'
  other.style.display = 'none'
  let ink = [], fresh = [], gone = [], box = null, past = [], cur = null, rub = false, place = false, busy = false
  const cx = cv.getContext('2d')
  cx.scale(2, 2), cx.lineWidth = 2, cx.lineCap = cx.lineJoin = 'round'
  const trace = (s, color) => {
    cx.strokeStyle = color, cx.beginPath(), cx.moveTo(...s[0])
    for (const p of s) cx.lineTo(...p)
    cx.stroke()
  }
  const paint = () => {
    cx.clearRect(0, 0, W, W)
    for (const s of gone) trace(s, '#e6e0d4')
    for (const s of ink) trace(s, '#383b3e')
    for (const s of fresh) trace(s, '#d6336c')
    if (cur && !rub && !place) trace(cur, '#383b3e')
    if (box) cx.setLineDash([5, 5]), cx.strokeStyle = '#d6336c', cx.strokeRect(...box[0], box[1][0] - box[0][0], box[1][1] - box[0][1]), cx.setLineDash([])
  }
  const keep = () => past.push([ink, fresh, gone, box])
  const at = e => { const r = cv.getBoundingClientRect(); return [(e.clientX - r.left) * W / r.width, (e.clientY - r.top) * W / r.height] }
  const near = (s, [x, y]) => s.some(([a, b], i) => {
    const [c, d] = s[Math.max(0, i - 1)], L = (a - c) ** 2 + (b - d) ** 2
    const t = L ? Math.min(1, Math.max(0, ((x - c) * (a - c) + (y - d) * (b - d)) / L)) : 0
    return Math.hypot(x - c - t * (a - c), y - d - t * (b - d)) < 8
  })
  const erase = p => {  // whole strokes: the model is taught with whole strokes missing
    const hit = [...ink, ...fresh].filter(s => near(s, p))
    if (!hit.length) return
    gone = [...gone, ...hit], ink = ink.filter(s => !hit.includes(s)), fresh = fresh.filter(s => !hit.includes(s))
  }
  cv.onpointerdown = e => {
    if (busy) return
    keep(), cur = [at(e)]
    try { cv.setPointerCapture(e.pointerId) } catch {}
    if (rub) erase(cur[0])
    if (place) box = null
    paint()
  }
  cv.onpointermove = e => {
    if (!cur) return
    const p = at(e), q = cur.at(-1), n = rub ? Math.ceil(Math.hypot(p[0] - q[0], p[1] - q[1]) / 6) : 0
    for (let k = 1; k <= n; k++) erase([q[0] + (p[0] - q[0]) * k / n, q[1] + (p[1] - q[1]) * k / n])  // a fast eraser skips nothing
    cur.push(p)
    if (place) box = [0, 1].map(k => [0, 1].map(d => Math[k ? 'max' : 'min'](cur[0][d], p[d])))
    paint()
  }
  cv.onpointerup = cv.onpointercancel = () => {
    if (cur && !rub && !place && cur.length > 1) ink = [...ink, cur]
    if (cur && place && box && Math.max(box[1][0] - box[0][0], box[1][1] - box[0][1]) < 12) box = null
    cur = null, paint()
  }
  const hold = (r, p) => { rub = r, place = p, tool.style.background = r ? '#ffd8e4' : '#fff', spot.style.background = p ? '#ffd8e4' : '#fff' }
  tool.onclick = () => hold(!rub, false)
  spot.onclick = () => hold(false, !place)
  undo.onclick = () => { if (past.length) [ink, fresh, gone, box] = past.pop(), paint() }
  clear.onclick = () => { keep(), ink = [], fresh = [], gone = [], box = null, paint() }
  let shown = 0  // the drawings to start from, in turn
  example.onclick = () => { keep(), ink = scenes[shown++ % scenes.length].map(s => s.map(p => [...p])), fresh = [], gone = [], box = null, paint() }
  go.onclick = () => {
    if (busy) return
    keep(), ink = [...ink, ...fresh], fresh = [], busy = true, note.textContent = 'drawing\\u2026', paint()
    model.set('ask', {n: Date.now(), model: who.value, words: words.value, kept: ink, gone, box})
    model.save_changes()
  }
  words.onkeydown = e => { if (e.key === 'Enter') go.click() }
  let tries = [], seen = 0  // the tries worth showing: "another" goes through them without drawing again
  model.on('change:answer', () => {
    const a = model.get('answer')
    busy = false, note.textContent = a.note, fresh = a.strokes
    tries = a.strokes.length ? [a.strokes, ...(a.others || [])] : [], seen = 0
    other.style.display = tries.length > 1 ? '' : 'none'
    if (tries.length > 1) note.textContent += ` \u00b7 1 of ${tries.length}: press another for the next`
    if (a.strokes.length) gone = [], box = null, hold(false, false)  // done: the next touch draws again
    paint()
  })
  other.onclick = () => {
    if (busy || tries.length < 2 || !tries.includes(fresh)) return  // only while the last answer is still on the pad
    seen = (seen + 1) % tries.length, fresh = tries[seen]
    note.textContent = note.textContent.replace(/\\d+ of (\\d+)/, `${seen + 1} of $1`), paint()
  }
  paint()
}
export default { render }
"""


def spelled(words, known=KNOWN, close=0.85):
    # each word of four letters or more that is not in the known words but a letter or two from one of them is taken
    # for it: word by word, since a whole phrase near a known one (sleeping dog, sleeping bag) is often another thing
    parts = {p for w in known for p in w.lower().split()}
    fix = lambda w: w if len(w) < 4 or w.lower() in parts else (difflib.get_close_matches(w.lower(), parts, 1, close) or [w])[0]
    return " ".join(fix(w) for w in words.split())


def near(strokes, box, reach=REACH):
    # the strokes with a point within reach sides of the box, the side its longer one
    lo, hi = np.asarray(box, float)
    wide = reach * max(np.ptp([lo, hi], 0).max(), 1e-9)
    return [s for s in strokes if ((s >= lo - wide) & (s <= hi + wide)).all(1).any()]


class Judge:
    # SigLIP 2 looks at each try: how close it is to the words, and whether no more than top known words are closer
    def __init__(self, known=KNOWN, top=TOP, encoder=None):
        import vectors
        self.enc, self.top, self.known = encoder or vectors.Siglip(), top, list(known)
        self.told = self.texts(self.known)

    def texts(self, words):
        return self.enc.texts([f"a drawing of {w}" for w in words]).astype(np.float32)

    def ranks(self, drawings, words):
        # how close each drawing is to the words, and how many known words are closer
        from guidance import picture
        seen = self.enc.images(np.stack([picture([np.asarray(s)[:, :2] for s in d]) for d in drawings])).astype(np.float32)
        own, others = seen @ self.texts([words])[0], seen @ self.told[[w.lower() != words.lower() for w in self.known]].T
        return [(float(o), int((t > o).sum())) for o, t in zip(own, others)]

    def __call__(self, drawings, words):
        return [(o, r < self.top) for o, r in self.ranks(drawings, words)]


def inside(strokes, hole, spare=0.25):
    # the share of the ink within the hole, widened by spare of its longer side
    p, (lo, hi) = np.concatenate([np.asarray(s)[:, :2] for s in strokes]), np.asarray(hole, float)
    wide = spare * np.ptp([lo, hi], 0).max()
    return float(((p >= lo - wide) & (p <= hi + wide)).all(1).mean())


def fitted(strokes, box, spare=0.1):
    # a thing drawn larger than its box, or beside it, made small enough and moved to the middle of it
    p, (lo, hi) = np.concatenate([np.asarray(s)[:, :2] for s in strokes]), np.asarray(box, float)
    k = min(1.0, ((hi - lo) * (1 + 2 * spare) / np.maximum(np.ptp(p, 0), 1e-9)).min())
    if k == 1.0 and inside(strokes, box, spare) == 1.0:
        return strokes
    mid, to = (p.min(0) + p.max(0)) / 2, (lo + hi) / 2
    return [np.c_[(np.asarray(s)[:, :2] - mid) * k + to, np.asarray(s)[:, 2:]] for s in strokes]


def dense(stroke, step):
    # the points of a stroke, one every step at least
    q = np.asarray(stroke, float)[:, :2]
    out = [q[:1]]
    for a, b in zip(q[:-1], q[1:]):
        n = max(1, int(np.ceil(np.hypot(*(b - a)) / step)))
        out.append(a + (b - a) * np.linspace(0, 1, n + 1)[1:, None])
    return np.concatenate(out)


def ends(strokes, gone, near=JOIN):
    # the free ends a part erased leaves: the ends of the strokes kept where erased ink went on, so where the eraser cut
    if not len(strokes) or not len(gone):
        return np.zeros((0, 2))
    e, g = np.array([p for t in strokes for p in (t[0, :2], t[-1, :2])]), np.concatenate([dense(t, near / 2) for t in gone])
    return e[np.sqrt(((e[:, None] - g[None]) ** 2).sum(-1)).min(1) < near]


def joined(strokes, free, near=JOIN):
    # the share of the free ends the new strokes reach
    if not len(free):
        return 1.0
    if not strokes:
        return 0.0
    p = np.concatenate([dense(t, near / 2) for t in strokes])
    return float((np.sqrt(((free[:, None] - p[None]) ** 2).sum(-1)).min(1) < near).mean())


def stitched(strokes, free, near=JOIN, reach=STITCH):
    # each free end the new strokes miss by a little is joined to the nearest end of a new stroke: that stroke is drawn on to it
    out = [np.asarray(t, float)[:, :2].copy() for t in strokes]
    for f in free:
        if not out or min(np.sqrt(((dense(t, near / 2) - f) ** 2).sum(1)).min() for t in out) < near:
            continue
        gap, i, at = min((np.hypot(*(t[k] - f)), i, k) for i, t in enumerate(out) for k in (0, -1))
        if gap < reach:
            out[i] = np.r_[out[i], f[None]] if at == -1 else np.r_[f[None], out[i]]
    return out


def apart(points, n):
    # up to n of the points, far from one another: the first, then each time the one farthest from those taken
    if not len(points) or n <= 0:
        return []
    taken = [0]
    while len(taken) < min(n, len(points)):
        taken.append(int(np.argmax(np.sqrt(((points[:, None] - points[taken][None]) ** 2).sum(-1)).min(1))))
    return [points[i] for i in taken]


def ranked(tries, hole, judged=None, stay=True, free=None):
    # the tries worth showing, best first: of those that came to an end (a few run away in a trail of dashes) and, if
    # they must stay, stayed in the hole, those the judge takes for the words, the closest first; without a judge, those
    # that fill the hole best first, or the best of the rest if none is fit; none when the judge takes none of them.
    # With free ends (a part erased), those that reach more of them come first: a drawing that looks right but
    # floats apart from what is left is what the eye minds most, and the judge does not see it
    fill = lambda t: bool(t[0]) if hole is None else filled(t[0], hole)
    fit = lambda t: bool(t[1] and t[0] and (hole is None or not stay or inside(t[0], hole) >= 0.9))
    join = (lambda t: 0.0) if free is None else (lambda t: joined(t[0], free))
    if judged is None:
        order = sorted(tries, key=lambda t: (fit(t), t[1], join(t), fill(t)), reverse=True)
        return [t[0] for t in order if fit(t)] or [order[0][0]]
    good = sorted([(t, j) for t, j in zip(tries, judged) if j[1] and fit(t)], key=lambda g: (join(g[0]), g[1][0]), reverse=True)
    return [t[0] for t, _ in good]


def chosen(tries, hole, judged=None, stay=True):
    # the try to show first; None when the judge takes none
    return (ranked(tries, hole, judged, stay) or [None])[0]


def frame(strokes):
    # the model's frame for ink on the pad: the middle and the longer side of everything drawn, or the middle of the pad
    if not strokes:
        return np.array([SIDE / 2, SIDE / 2]), 0.7 * SIDE
    p = np.concatenate(strokes)
    return (p.min(0) + p.max(0)) / 2, max(np.ptp(p, 0).max(), 40.0)


class Pad(anywidget.AnyWidget):
    _esm = JS.replace("SIDE", str(SIDE))
    models = traitlets.List().tag(sync=True)
    known = traitlets.List().tag(sync=True)
    examples = traitlets.List().tag(sync=True)
    ask = traitlets.Dict().tag(sync=True)
    answer = traitlets.Dict().tag(sync=True)

    def __init__(self, models, judge=None, known=KNOWN, examples=(), **kw):
        # examples: drawings to start from, each a list of strokes in the pad's pixels
        self.by_name, self.judge = models, judge
        super().__init__(models=list(models), known=list(known), examples=[[np.round(s, 1).tolist() for s in e] for e in examples], **kw)
        self.observe(lambda change: self.reply(change["new"]), names="ask")

    def reply(self, ask):
        t0 = time.time()
        try:
            words = spelled(ask["words"], self.known)
            new, *more = self.draw({**ask, "words": words}) or [[]]
            took = f" (taken for \u201c{words}\u201d)" if words != ask["words"].strip() else ""
            note = (f"{len(new)} strokes in {time.time() - t0:.1f} s{took}" if new else
                    f"could not draw \u201c{words}\u201d well here{took}: try again, a larger place, or other words" if self.judge and words else
                    "the model added nothing: ask again, or change the words")
        except Exception as e:
            new, more, note = [], [], f"{type(e).__name__}: {e}"
        # the other tries worth showing, for the pad's "another" button: nothing to draw again
        self.answer = {"n": ask["n"], "strokes": [np.round(s, 1).tolist() for s in new], "note": note,
                       "others": [[np.round(s, 1).tolist() for s in m] for m in more if m]}

    def draw(self, ask):
        # the drawings to show, best first, each a list of strokes in the pad's pixels; none when nothing passed
        model, dataset, mark, source = (*self.by_name[ask["model"]], "")[:4]  # the source whose style it draws in, if given
        kept, gone = ([np.array(s, float) for s in ask[k] if len(s) > 1] for k in ("kept", "gone"))
        # where to draw: the place marked, or the one the erased strokes leave
        hole = np.array(ask["box"], float) if ask.get("box") else around(gone, 4.0) if gone else None
        # a thing added sees only what is around its place: the rest is far, and costs the grid's detail; a part erased
        # keeps all, since its own drawing is what it has to join (cropped, held-out parts came out no better); a model
        # with an Eye sees all of it, and the place close up, in its pictures
        kept = near(kept, hole) if ask.get("box") and mark else kept  # a model that sees the scene too: 0 of 40 refused cropped, 7 not
        if not kept:  # nothing to keep: the whole drawing, at the size of the place marked
            gone, hole = ([hole], None) if hole is not None else ([], None)
        mid, side = frame(kept + gone + ([hole] if hole is not None else []))
        # a pen leaves a point every few pixels; the drawings the model learned from keep only the corners
        plain = [s[sorted(corners(s, 2 * side / 255))] for s in kept]
        fit, words, box = [(s - mid) / side for s in plain], ask["words"].strip(), bool(ask.get("box"))
        place = None if hole is None else (hole - mid) / side
        free = ends(fit, [(s - mid) / side for s in gone]) if gone and place is not None else None  # where what is left stops
        for k in range(2 if self.judge and words else 1):  # a second batch when the judge takes none of the first
            seed, starts = (ask["n"] + 7919 * k) % 2 ** 31, apart(free, STARTS) if free is not None else []
            tries = draws(model, dataset, fit, words, place, seed=seed, mark=mark, source=source,
                          tries=(ERASE_TRIES - 2 * len(starts)) if free is not None else TRIES)
            for i, at in enumerate(starts):
                tries += draws(model, dataset, fit, words, place, seed=seed + i + 1, mark=mark, tries=2, source=source, start=at)
            # a thing added is judged alone; a part drawn again, with the drawing around it
            judged = self.judge([t if box or not fit else fit + t for t, _ in tries], words) if self.judge and words else None
            # a thing added may come out larger than its box: it is the thing that matters, and the box says where and how large
            good = ranked(tries, place, judged, stay=not box, free=free)
            if good:
                break
        good = [fitted(t, place) if t and box and place is not None else t for t in good]
        good = [stitched(t, free) if free is not None and len(free) else t for t in good]
        return [[s[:, :2] * side + mid for s in t if len(s) > 1] for t in good]
