# /// script
# requires-python = ">=3.12"
# dependencies = ["marimo", "numpy"]
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="medium",
    app_title="InkGPT: erase it, and the pen draws it back",
    css_file="notebook.css",
)

with app.setup:
    # The light notebook: it runs in a browser (Pyodide) with numpy alone. The handwriting model writes live; the
    # drawings were made in advance by tools/inkgpt_demo.py and are read from public/drawn.json. inkgpt_pad.py, the
    # notebook with the drawing model and a pad, imports the functions below.
    import json
    import sys
    from pathlib import Path

    import numpy as np

    try:
        ROOT = Path(__file__).parent
    except NameError:
        ROOT = Path.cwd()
    WASM = sys.platform == "emscripten"
    PAPER, INK, NEW = "#f4f0e8", "#383b3e", "#d6336c"  # ink on paper; the one accent is what the model draws
    WEIGHTS = "https://huggingface.co/monex00/inkgpt/resolve/main/"  # public: hand.npz, inpaint_v6b.pt
    PAD = "https://molab.marimo.io/github/monex00/inkgpt/blob/sketch-inpaint/notebooks/inkgpt_pad.py"
    # ten of the 1,192 hands, picked for being easy to read; any other is one press of "another hand" away
    HANDS = {"cursive, Sam": "sam", "cursive, large": "ptobv", "cursive, slanted": "a6qej", "cursive, quick": "v9xbz",
             "print, neat": "7ecpv", "print, upright": "q7mdi", "print, light": "081ei", "print, round": "66lkx",
             "print, tall": "z7dmk", "print, narrow": "pfek9"}


@app.function
async def asset(name):
    """The bytes of a file the notebook needs: from this checkout if it is here, else from the page's public/ folder,
    else from the public weights repo."""
    for p in (ROOT / "public" / name, ROOT.parent / "inference" / name, ROOT.parent / "out" / "release" / name):
        if p.exists():
            return p.read_bytes()
    import marimo as mo
    urls = [str(mo.notebook_location() / "public" / name), WEIGHTS + name]
    for url in urls:
        try:
            if WASM:
                from pyodide.http import pyfetch
                r = await pyfetch(url)
                if r.ok:
                    return await r.bytes()
            else:
                import urllib.request
                with urllib.request.urlopen(url) as r:
                    return r.read()
        except Exception:
            continue
    raise FileNotFoundError(f"{name}: not in this checkout, nor at {', '.join(urls)}")


@app.function
async def load_pen():
    """The numpy pen (upstream's inference/pen.py) with the handwriting model, 6 MB."""
    import importlib
    import tempfile
    here = Path(tempfile.gettempdir()) / "inkgpt"
    here.mkdir(exist_ok=True)
    for name in ("pen.py", "hand.npz"):
        if not (here / name).exists():
            (here / name).write_bytes(await asset(name))
    if str(here) not in sys.path:
        sys.path.insert(0, str(here))
    pen = importlib.import_module("pen")
    return pen, pen.Pen(str(here / "hand.npz"))


@app.function
def written(pen, model, text, hand, loose=0.3, seed=0, width=6.0):
    """The strokes of a text in a hand, laid out in lines, y pointing down: a list of (n, 2) arrays."""
    words = model.write(" ".join(text.split()), hand, temperature=loose, seed=seed)
    out = []
    for p in pen.layout(words, line_width=width, line_height=0.75):
        out += [p[a:b, :2] for a, b in pen.strokes(p) if b - a > 0]
    return out


@app.function
def svg(still=(), moving=(), box=None, view=None, px=480, line=2.0, speed=900.0, color=NEW, faint=(), key=0):
    """An SVG that draws `moving` stroke by stroke in `color` over `still` in ink and `faint` in a pale ink, at
    `speed` units of `view` a second; `view` is (x, y, w, h), else the box of everything. Strokes are (n, 2) arrays."""
    pts = [np.asarray(s, float)[:, :2] for s in [*still, *moving, *faint] if len(s)]
    if box is not None:
        pts.append(np.asarray(box, float))
    if view is None:
        p = np.concatenate(pts) if pts else np.zeros((1, 2))
        lo, hi = p.min(0), p.max(0)
        m = 0.06 * max((hi - lo).max(), 1e-9)
        view = (lo[0] - m, lo[1] - m, hi[0] - lo[0] + 2 * m, hi[1] - lo[1] + 2 * m)
    x, y, w, h = view
    k = line * w / px  # the line keeps its width in pixels whatever the view
    path = lambda s: "M" + " L".join(f"{a:.2f} {b:.2f}" for a, b in (s if len(s) > 1 else np.r_[s, s + 1e-3]))
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{x:.2f} {y:.2f} {w:.2f} {h:.2f}" '
           f'style="width:100%;max-width:{px}px;height:auto;display:block;margin:0 auto;overflow:hidden" fill="none" '
           f'stroke-linecap="round" stroke-linejoin="round" stroke-width="{k:.3f}">',
           f"<style>@keyframes inkgpt{key}{{to{{stroke-dashoffset:0}}}}</style>"]
    out += [f'<path d="{path(np.asarray(s, float)[:, :2])}" stroke="{INK}" stroke-opacity="0.22"/>' for s in faint if len(s)]
    out += [f'<path d="{path(np.asarray(s, float)[:, :2])}" stroke="{INK}"/>' for s in still if len(s)]
    if box is not None:
        (a, b), (c, d) = np.asarray(box, float)
        out.append(f'<rect x="{a:.2f}" y="{b:.2f}" width="{c - a:.2f}" height="{d - b:.2f}" stroke="{NEW}" '
                   f'stroke-opacity="0.5" stroke-dasharray="{4 * k:.2f} {4 * k:.2f}" stroke-width="{0.6 * k:.3f}"/>')
    t = 0.0
    for s in moving:
        s = np.asarray(s, float)[:, :2]
        if not len(s):
            continue
        L = float(np.hypot(*np.diff(s, axis=0).T).sum()) if len(s) > 1 else 0.0
        dur = max(L / speed, 0.04)
        out.append(f'<path d="{path(s)}" stroke="{color}" pathLength="1" stroke-dasharray="1" stroke-dashoffset="1" '
                   f'style="animation:inkgpt{key} {dur:.3f}s linear {t:.3f}s forwards"/>')
        t += dur + 0.05  # the pen lifts between strokes
    return "".join(out) + "</svg>"


@app.function
def small(text):
    """A caption in the type of labels and numbers."""
    import marimo as mo
    return mo.Html(f"<div style='font-family:var(--marimo-monospace-font);font-size:12px;opacity:.75;text-align:center'>{text}</div>")


@app.cell(hide_code=True)
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(rf"""
    # InkGPT

    ### erase a stroke, and a small pen model draws it back

    A small transformer that holds a pen (Sam Greydanus's
    [PenGPT](https://github.com/greydanus/pengpt)) writes and draws the way a
    language model writes text: one pen move at a time, each chosen after all
    the ones before it. Its handwriting model writes any line in any of 1,192
    hands; its drawing model draws what a phrase describes.

    InkGPT is PenGPT with ink that can be taken back. Its drawing model
    learns to draw **into a gap**: rub out part of a drawing and it draws the part
    again so that it joins what is left; mark an empty place and say what goes
    there, and it draws that, in the style of the drawing around it.

    Try it first. Then the sections below take it apart one idea at a time.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Try it

    ### Write

    Type a line and pick a hand. The pen writes it here, in your browser: the
    handwriting model is a 6 MB file and runs on numpy. The first line takes a
    few seconds while the model arrives.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    text = mo.ui.text(value="Erase a word and the pen writes it back", label="line", full_width=True, max_length=160)
    hand = mo.ui.dropdown(options={**HANDS, "any of the 1,192, at random": "*"}, value="cursive, Sam", label="hand")
    loose = mo.ui.slider(0.0, 1.0, step=0.1, value=0.3, label="neat to loose", show_value=True)
    again = mo.ui.button(label="write it again", value=0, on_click=lambda v: v + 1)
    mo.vstack([text, mo.hstack([hand, loose, again], justify="start", wrap=True)])
    return again, hand, loose, text


@app.cell(hide_code=True)
def _(hand, mo):
    other = mo.ui.button(label="another hand", value=0, on_click=lambda v: v + 1)
    other if hand.value == "*" else None
    return (other,)


@app.cell(hide_code=True)
async def _():
    pen, hand_model = await load_pen()
    return hand_model, pen


@app.cell(hide_code=True)
def _(again, hand, hand_model, loose, mo, other, pen, text):
    # at random: "another hand" walks through all 1,192 in a fixed shuffled order
    _all = np.random.default_rng(7).permutation(hand_model.writers[1:])
    _who = str(_all[other.value % len(_all)]) if hand.value == "*" else hand.value
    _line = text.value.strip() or "Erase a word and the pen writes it back"
    _strokes = written(pen, hand_model, _line, _who, loose.value, seed=again.value)
    mo.vstack([mo.Html(svg(moving=_strokes, color=INK, px=560, line=1.8, speed=6.0, key=again.value)),
               small(f"hand {_who} of {len(_all):,} · {sum(len(s) for s in _strokes):,} points")])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(rf"""
    ### Add something

    Pick a drawing and what to add in the dashed box. The pink strokes are the
    model's. These were drawn in advance, by the same steps the pad takes: the
    drawing model is a 230 MB file and wants a real computer. To draw on your own,
    open [the pad on molab]({PAD}): sign in, press *Run*, and draw.
    """)
    return


@app.cell(hide_code=True)
async def _():
    drawn = json.loads(await asset("drawn.json"))
    return (drawn,)


@app.cell(hide_code=True)
def _(drawn, mo):
    scene = mo.ui.dropdown(options=[s["name"] for s in drawn["scenes"]], value=drawn["scenes"][0]["name"], label="drawing")
    scene
    return (scene,)


@app.cell(hide_code=True)
def _(drawn, mo, scene):
    here = next(s for s in drawn["scenes"] if s["name"] == scene.value)
    thing = mo.ui.dropdown(options=[a["word"] for a in here["added"]], value=here["added"][0]["word"], label="add")
    replay = mo.ui.button(label="draw it again", value=0, on_click=lambda v: v + 1)
    mo.hstack([thing, replay], justify="start", wrap=True)
    return here, replay, thing


@app.cell(hide_code=True)
def _(here, mo, replay, thing):
    _a = next(a for a in here["added"] if a["word"] == thing.value)
    _out = (svg(here["strokes"], _a["now"], _a["box"], view=(0, 0, 480, 480), key=1000 + replay.value) if _a["now"] else
            svg(here["strokes"], [], _a["box"], view=(0, 0, 480, 480)))
    mo.vstack([mo.Html(_out), small(f"{len(_a['now'])} strokes by the model" if _a["now"] else _a["note"])])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Rub something out

    The pale strokes were rubbed out; the pink ones are what the model drew in
    their place, told only what the whole drawing is of. Each was picked from
    eight cuts of the same drawing: a third to a half come out this well, and
    the rest are clumsy. Small parts go better than large ones.
    """)
    return


@app.cell(hide_code=True)
def _(drawn, mo):
    erased = mo.ui.dropdown(options=[e["name"] for e in drawn["erased"]], value=drawn["erased"][0]["name"], label="drawing")
    again_erase = mo.ui.button(label="draw it again", value=0, on_click=lambda v: v + 1)
    mo.hstack([erased, again_erase], justify="start", wrap=True)
    return again_erase, erased


@app.cell(hide_code=True)
def _(again_erase, drawn, erased, mo):
    _e = next(e for e in drawn["erased"] if e["name"] == erased.value)
    mo.Html(svg(_e["kept"], _e["now"], faint=_e["gone"], view=(0, 0, 480, 480), key=2000 + again_erase.value))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 1. A drawing is a sentence of pen moves

    The pen sits on a fine grid. Each token moves it one step in one of eight
    directions, or lifts it, or puts it down; frequent runs of steps are merged
    into single tokens, the way a language model's tokenizer merges letters
    into pieces of words. A drawing of a cat is a few hundred tokens, a written
    word a few dozen. The model reads the tokens so far and gives odds for the
    next one; drawing is picking from those odds again and again until it picks
    *end*.

    What it draws is set by what it is told: for handwriting, the text and a
    vector for the hand; for drawings, a vector for the words (from SigLIP 2, a
    model that puts pictures and phrases in one space). Below, the strokes of
    one drawing in the order the model drew them.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    order = mo.ui.button(label="draw it again", value=0, on_click=lambda v: v + 1)
    order
    return (order,)


@app.cell(hide_code=True)
def _(drawn, mo, order):
    _cat = drawn["scenes"][0]["strokes"]
    mo.Html(svg(moving=_cat, color=INK, view=(40, 150, 300, 300), px=360, speed=260, key=3000 + order.value))
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 2. Learning to draw into a gap

    A model that draws one move after another can only go on from where it is:
    it cannot be told *"the middle is missing"*. So the gap is written into the
    sentence itself. The strokes that stay come first, then a mark, then the
    box the new strokes must fill, a second mark, and then the strokes to draw:

    `kept strokes · mark · box · mark · new strokes`

    The model is trained on drawings cut in two this way. A part of a drawing
    is erased at random (a patch, or the last strokes), and the model is asked
    for exactly that part; or a whole second drawing goes into an empty box
    beside the first, or on top of it, like a hat on a cat. It starts from the
    released drawing model, which already knows how to draw, and learns only
    the new grammar: about twenty minutes on one GPU, and an hour more for the
    eyes of the next section.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 3. The model sees the scene, and looks close

    The first versions knew the scene only as pen moves: every stroke that
    stays, read one token after another before the first new move. A full
    scene is hundreds of tokens, slow to read and close to the most the model
    can hold.

    This one also looks. A small image network, trained with it, reads two
    pictures of the scene 96 pixels a side, all of it and the place to draw
    close up, and turns them into 288 patches, each knowing where it sits in
    the drawing. At every move the pen can look at those patches beside the
    words. Only the strokes nearest the gap are still read as moves, for the
    exact ends the new strokes must join. It redraws as well as before, better
    on simple drawings, two to five times faster, and a full scene no longer
    has to fit in its sequence.

    Small things still need a close look. The pen moves on a grid laid over
    the whole drawing, and a small box gets only a few squares of it. So
    before it draws something added, the pad hands the model only the strokes
    around the box, which makes the box large in the model's eyes and on its
    grid. Left, the pad before: the third model, the whole scene; right, the
    pad now.
    """)
    return


@app.cell(hide_code=True)
def _(drawn, mo):
    _pairs = [(s, a) for s in drawn["scenes"] for a in s["added"] if [s["name"], a["word"]] in drawn["compare"]]
    _cell = lambda strokes, new, box, label: mo.vstack([mo.Html(svg(strokes, new, box, view=_zoom(box), px=220, key=0)), small(label)])

    def _zoom(box, k=1.7):
        (a, b), (c, d) = box
        r = max(c - a, d - b) * k
        return ((a + c) / 2 - r, (b + d) / 2 - r, 2 * r, 2 * r)
    mo.vstack([mo.hstack([_cell(s["strokes"], a["whole"], a["box"], f"{a['word']}, before"),
                          _cell(s["strokes"], a["now"], a["box"], f"{a['word']}, now")], justify="center", widths="equal")
               for s, a in _pairs])
    return


@app.cell(hide_code=True)
def _(drawn, mo):
    _ui = drawn["user_test"]
    mo.md(rf"""
    ## 4. Four tries, one shown

    The model is not always right. For each request it makes four drawings at
    once and the pad shows only one. A drawing that never ended (now and then
    one runs away in a trail of dashes) is passed over. The others are shown to
    SigLIP 2 again, this time as pictures: a drawing is kept only if, among
    {_ui['known']} things the model knows, no more than four are closer to it than
    the words asked for. The closest such drawing is shown, shrunk into the box
    if it came out larger; the others that passed are a press of *another*
    away. If none of the four passes, it tries four more; if none of those
    pass either, the pad says so rather than show a scribble.

    A part rubbed out is harder to judge: the drawing around it still looks
    like what it is, however clumsy the new strokes. What the eye minds most
    is new ink that floats apart from what is left. So for a part rubbed out
    the pad finds the free ends, the places where the eraser cut a stroke,
    and makes eight tries: four on their own, and four that begin with the pen
    put down on a free end, so that their first stroke starts there. It shows
    first the try whose strokes reach most of the free ends, and a stroke that
    stops a few pixels short of one is drawn on to it. On 84 rubbed-out parts
    this took the free ends reached from a third to nearly all of them in a
    drawing alone, and to more than half in a full scene. *another* shows the
    next try, with nothing to wait for.

    Misspelt words are mended first: *buttefly* is taken for *butterfly*.

    These steps were tried on {_ui['requests']} requests in two scenes that had
    no part in choosing them; the pad refused {_ui['refused']} of them.
    """)
    return


@app.cell(hide_code=True)
def _(drawn, mo):
    _t = drawn["tries"]
    _tiles = []
    for _k, (_s, _r) in enumerate(zip(_t["strokes"], _t["ranks"])):
        _mark = "shown" if _k == _t["shown"] else ("never ended" if not _t["ended"][_k] else f"{_r} closer")
        _tiles.append(mo.vstack([mo.Html(svg(moving=_s, color=NEW if _k == _t["shown"] else INK, px=150, key=0)), small(_mark)]))
    mo.vstack([mo.md(f"The four tries for *{_t['word']}*, and how many known things SigLIP 2 put closer than *{_t['word']}*:"),
               mo.hstack(_tiles, justify="center", widths="equal")])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## 5. What it learned from

    The first version learned from simple drawings: some made by the drawing
    model itself, some from Google's *Quick, Draw!*. It drew back what was
    rubbed out well, but in their doodle style. The second learned from
    ControlSketch, drawings of a hundred things in the long, loose line of an
    illustrator; it drew those far better, and the simple ones far worse. The
    third learned from both at once, each drawing labelled with where it
    came from, and never two kinds in one scene; told nothing about style, it
    follows the drawing it is given. The one here is the third with the eyes
    of section 3, on the same drawings.

    How much of the erased part each one drew back, and how little it drew
    besides (higher is better; 60 drawings it never saw in each row, a part
    erased, alone or beside another drawing):

    | drawings | | first | second | third | this one |
    |---|---|---|---|---|---|
    | illustrator | alone | 0.79 | 0.86 | **0.87** | 0.86 |
    | illustrator | in a scene | 0.73 | 0.82 | **0.84** | 0.82 |
    | made by the model | alone | 0.83 | 0.63 | 0.79 | **0.88** |
    | made by the model | in a scene | 0.72 | 0.46 | 0.71 | **0.80** |
    | Quick, Draw! | alone | 0.73 | 0.52 | 0.77 | **0.78** |
    | Quick, Draw! | in a scene | 0.71 | 0.32 | 0.66 | **0.78** |

    Seeing the scene helped most with simple drawings, and in scenes; on the
    illustrator's drawings it is as good as the third, within the noise of 60
    drawings.

    ## 6. What it does not do yet

    Redrawing a large rubbed-out part, a whole head or half a house, goes right
    a third to half of the time; the judge cannot catch the misses, since the
    drawing around them still looks like what it is. It knows a few hundred
    things well and others less, and now and then it refuses a thing added: a
    second try usually draws it. Faces and hands are poor, as they are in the
    model it started from. The drawing model needs a computer: in the pad on molab a
    drawing takes a second or two on a GPU and several without one.

    ## Credits

    The pen models, the tokens and the numpy pen are
    [PenGPT](https://github.com/greydanus/pengpt) by Sam Greydanus (Apache
    2.0). Drawings to learn from: ControlSketch (SwiftSketch, Arar et al.,
    2025, read from ControlSketch-Part, Du et al., 2026), and
    [Quick, Draw!](https://quickdraw.withgoogle.com/data) (Google, CC BY 4.0),
    whose drawings appear in the examples above. SigLIP 2 is Google's. Fonts:
    Instrument Serif and IBM Plex Mono (SIL OFL).
    """)
    return


if __name__ == "__main__":
    app.run()
