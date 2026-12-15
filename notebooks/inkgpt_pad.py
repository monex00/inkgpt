# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo",
#     "torch>=2.7",
#     "numpy",
#     "pyarrow",
#     "pillow",
#     "huggingface_hub",
#     "anywidget",
#     "transformers>=4.49",
#     "sentencepiece",
#     "protobuf",
# ]
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App(
    width="medium",
    app_title="InkGPT: the pad",
    css_file="notebook.css",
)

with app.setup:
    # The companion of inkgpt.py that runs the drawing model: a pad to draw on, rub out and add to. On molab it clones
    # monex00/inkgpt for the code (INKGPT_DIR points at a checkout instead) and fetches the weights the first time.
    import json
    import os
    import subprocess
    import sys
    import urllib.request
    from pathlib import Path

    BRANCH = "sketch-inpaint"
    MODEL = "inpaint_v5.pt"  # on the public weights repo, monex00/inkgpt
    JUDGE = "google/siglip2-base-patch16-224"
    RELEASE = "https://github.com/greydanus/pengpt/releases/download/models-2026-11-16/"  # the text tower, the hand


@app.cell(hide_code=True)
def _():
    import marimo as mo

    return (mo,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # InkGPT · the pad

    Draw something, rub part of it out, or mark an empty place and say what
    goes there: a small pen model draws the missing strokes so that they join
    what is around them. How it works is told in
    [the other notebook](https://monex00.github.io/inkgpt/), which runs in any
    browser; this one runs the drawing model itself.

    The first run fetches the code and about 2 GB of weights: a few minutes.
    With a GPU (molab's *specs* button, if your account has one) a drawing
    takes a second or two; without one, about ten.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    with mo.status.spinner(title="Fetching the code and the weights", subtitle="the first time only: a few minutes"):
        REPO = Path(os.environ.get("INKGPT_DIR", Path.home() / "inkgpt")).resolve()
        if not (REPO / ".git").exists() and "INKGPT_DIR" not in os.environ:
            subprocess.run(["git", "clone", "--depth", "1", "--branch", BRANCH, "https://github.com/monex00/inkgpt.git", str(REPO)], check=True)
        sys.path[:0] = [str(REPO / p) for p in ("", "inference", "tools", "notebooks") if str(REPO / p) not in sys.path]
        for _name in ("siglip-text.npz", "hand.npz"):
            _path = REPO / "out" / "release" / _name
            if not _path.exists():
                _path.parent.mkdir(parents=True, exist_ok=True)
                urllib.request.urlretrieve(RELEASE + _name, f"{_path}.part")
                os.replace(f"{_path}.part", _path)
        _local = REPO / "out" / "inpaint_v5" / "best.pt"  # a checkout that trained it
        if _local.exists():
            WEIGHTS = _local
        else:
            from huggingface_hub import hf_hub_download
            WEIGHTS = Path(hf_hub_download("monex00/inkgpt", MODEL))
    return REPO, WEIGHTS


@app.cell(hide_code=True)
def _(REPO, WEIGHTS, mo):
    with mo.status.spinner(title="Loading the drawing model and the judge"):
        import torch
        import inpaint as I
        import pengpt as P
        import vectors
        from sketchpad import Judge, Pad

        DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
        I.text_tower(str(REPO / "out" / "release" / "siglip-text.npz"))
        _model, _ds, _, _ = P.load_for_sampling(str(WEIGHTS), DEVICE)
        _judge = Judge(encoder=vectors.Siglip(JUDGE))
        _scenes = json.loads((REPO / "notebooks" / "public" / "scenes.json").read_text())
        pad = mo.ui.anywidget(Pad({"InkGPT": (_model.eval(), _ds, True, "")}, judge=_judge,
                                  examples=[s["strokes"] for s in _scenes]))
    _where = torch.cuda.get_device_name(0) if DEVICE == "cuda" else "the CPU: about ten seconds a drawing"
    mo.md(f"<span style='font-family:var(--marimo-monospace-font);font-size:12px'>ready · on {_where}</span>")
    return (pad,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Try it

    1. **Draw** with the mouse or a finger, or press *example* for a drawing
       to start from. Or write what you want, `a cat`, and press *draw* on the
       empty pad.
    2. **Rub out**: press *eraser*, touch the strokes to take away, then
       *draw*. The new ink is pink. Not right? Press *another*: the model drew
       a few at once, and this shows the next.
    3. **Add**: press *where*, drag a box where the new thing goes, write only
       the thing (`hat`, `sun`, `bird`), and press *draw*. A box a little
       larger than the thing works best.

    If it says it could not draw something, press *draw* again, make the box
    larger, or ask for another thing: it only shows drawings it can tell are
    what you asked for. Rubbing out small parts works better than large ones.
    """)
    return


@app.cell(hide_code=True)
def _(pad):
    pad
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Write

    The handwriting model, the same as in the other notebook: any line, in
    any of 1,192 hands.
    """)
    return


@app.cell(hide_code=True)
def _(REPO, mo):
    from inkgpt import HANDS, INK, load_pen, small, svg, written

    text = mo.ui.text(value="Erase a word and the pen writes it back", label="line", full_width=True, max_length=160)
    hand = mo.ui.dropdown(options=HANDS, value="cursive, Sam", label="hand")
    loose = mo.ui.slider(0.0, 1.0, step=0.1, value=0.3, label="neat to loose", show_value=True)
    again = mo.ui.button(label="write it again", value=0, on_click=lambda v: v + 1)
    mo.vstack([text, mo.hstack([hand, loose, again], justify="start", wrap=True)])
    return INK, again, hand, load_pen, loose, small, svg, text, written


@app.cell(hide_code=True)
async def _(load_pen):
    pen, hand_model = await load_pen()
    return hand_model, pen


@app.cell(hide_code=True)
def _(INK, again, hand, hand_model, loose, mo, pen, small, svg, text, written):
    _strokes = written(pen, hand_model, text.value.strip() or "Erase a word and the pen writes it back", hand.value, loose.value,
                       seed=again.value)
    mo.vstack([mo.Html(svg(moving=_strokes, color=INK, px=560, line=1.8, speed=6.0, key=again.value)), small(f"hand {hand.value}")])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## What happens when you press *draw*

    The strokes you keep, a mark, the box to fill and the words go to the
    model, which draws four tries at once. For something added it sees only
    the strokes near the box, so that a small thing is drawn with care. A try
    that never ended is dropped; SigLIP 2 looks at the others and keeps one
    only if few known things look more like it than the words you wrote. The
    closest is shown, fitted into the box; if none passes it tries four more,
    then says it could not. Misspelt words are mended first.

    The model is PenGPT's drawing model (Sam Greydanus, Apache 2.0),
    fine-tuned on ControlSketch drawings and on simple ones from Quick, Draw!
    (Google, CC BY 4.0) and from the model itself.
    """)
    return


if __name__ == "__main__":
    app.run()
