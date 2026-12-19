# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "marimo",
#     "torch>=2.7",
#     "numpy",
#     "matplotlib",
#     "pyarrow",
#     "scipy",
#     "pillow",
#     "huggingface_hub",
#     "transformers>=4.49",
#     "sentencepiece",
#     "protobuf",
# ]
# ///

import marimo

__generated_with = "0.17.0"
app = marimo.App(width="medium")


@app.cell
def _():
    import marimo as mo

    mo.md(
        r"""
        # InkGPT · the real drawings, the best of each thing

        People's drawings of eight sets, read into pen strokes by `tools/sketchsets.py`, are looked at by SigLIP 2
        (`tools/sketchscore.py`): how much closer each one is to its own thing than to any other, and to a clean line
        drawing than to a scribble. The best of each thing are kept, with the vectors that training needs.

        The sets are fetched from a private data repo and go back there: several are for research only, or state no
        licence. Only drawings of Quick, Draw! (Google) and TU-Berlin (Eitz et al. 2012), both CC BY 4.0, are shown
        here; the sheets of the others go to the private repo.
        """
    )
    return (mo,)


@app.cell
def _():
    import os
    import shutil
    import subprocess
    import sys
    from pathlib import Path
    return Path, os, shutil, subprocess, sys


@app.cell
def _(mo):
    branch = mo.ui.text(value="sketch-eye", label="branch of monex00/inkgpt")
    token_box = mo.ui.text(kind="password", label="HF token (only if HF_TOKEN is not set)")
    mo.hstack([branch, token_box])
    return branch, token_box


@app.cell
def _(os, token_box):
    def hf_token():
        token = os.environ.get("HF_TOKEN") or token_box.value
        if not token:
            raise RuntimeError("no Hugging Face token: set HF_TOKEN or fill the password field")
        return token
    return (hf_token,)


@app.cell
def _(Path, branch, os, shutil, subprocess):
    # INKGPT_DIR points at an existing checkout (a local run); otherwise the branch is cloned or updated in ~/inkgpt
    REPO = Path(os.environ.get("INKGPT_DIR", Path.home() / "inkgpt")).resolve()
    if "INKGPT_DIR" not in os.environ:
        if not (REPO / ".git").exists():
            shutil.rmtree(REPO, ignore_errors=True)
            subprocess.run(["git", "clone", "--branch", branch.value, "https://github.com/monex00/inkgpt.git", str(REPO)], check=True)
        else:
            subprocess.run(["git", "-C", str(REPO), "fetch", "origin", branch.value], check=True)
            subprocess.run(["git", "-C", str(REPO), "checkout", "-B", branch.value, f"origin/{branch.value}"], check=True)
    subprocess.run(["git", "-C", str(REPO), "log", "-1", "--format=%h %s"], capture_output=True, text=True).stdout.strip()
    return (REPO,)


@app.cell
def _(mo):
    # what is kept of each set: the share of each thing's drawings, at most so many of each, only those recognized first
    SETS = {
        "quickdraw": ["--most", "730", "--first"],
        "sketchy": [],
        "tuberlin": [],
        "seva": ["--first"],  # drawn in seconds, and many tell nothing: the best share of a thing nobody could draw is no better
        "creative": ["--words", "data/raw_sets/tuberlin.sketch.parquet"],
        "photosketch": ["--words", "data/raw_sets/tuberlin.sketch.parquet"],
        "differsketching": [],
        "icons": ["--words", "data/raw_sets/quickdraw.sketch.parquet", "--first", "--most", "4"],  # about half of them: names of acts and ideas go
    }
    SHOWN = ("quickdraw", "tuberlin")  # CC BY 4.0: their drawings may be seen in a public notebook
    chosen = mo.ui.multiselect(list(SETS), value=list(SETS), label="sets")
    score_button = mo.ui.switch(label="score")
    mo.vstack([mo.md("**Score.** Turn the switch on, then run the cell below if it does not start by itself. A set whose "
                     "result is already on the data repo is fetched, not made again."), mo.hstack([chosen, score_button])])
    return SETS, SHOWN, chosen, score_button


@app.cell
def _(REPO, SETS, chosen, hf_token, mo, os, score_button, shutil, subprocess, sys):
    mo.stop(not score_button.value)
    from huggingface_hub import HfApi, hf_hub_download

    DATA, _api = "monex00/kesu-data", HfApi(token=hf_token())
    (REPO / "data/raw_sets").mkdir(parents=True, exist_ok=True)
    (REPO / "data/real").mkdir(parents=True, exist_ok=True)
    _fetch = lambda path, to: shutil.copy(hf_hub_download(DATA, path, repo_type="dataset", token=hf_token()), REPO / to)
    _need = set(chosen.value) | {_w for _s in chosen.value for _w in ("quickdraw", "tuberlin") if any(_w in _a for _a in SETS[_s])}
    for _s in _need:
        _fetch(f"raw/{_s}.sketch.parquet", f"data/raw_sets/{_s}.sketch.parquet")
    _there, READY, _log = set(_api.list_repo_files(DATA, repo_type="dataset")), [], []
    for _s in chosen.value:
        _files = [f"{_s}.sketch.parquet", f"{_s}.vectors.parquet"]
        if all(f"real/{_f}" in _there for _f in _files):
            for _f in _files:
                _fetch(f"real/{_f}", f"data/real/{_f}")
            _log.append(f"`{_s}`: fetched")
        else:
            mo.output.replace(mo.md("  \n".join(_log + [f"`{_s}`: SigLIP 2 is looking"])))
            _out = subprocess.run([sys.executable, "tools/sketchscore.py", f"data/raw_sets/{_files[0]}", "--out", f"data/real/{_files[0]}",
                                   "--vectors", "--workers", str(min(16, os.cpu_count() or 1)), *SETS[_s]], cwd=REPO, capture_output=True, text=True)
            if _out.returncode:
                raise RuntimeError(f"{_s}: {_out.stderr[-3000:]}")
            for _f in _files:
                _api.upload_file(path_or_fileobj=str(REPO / "data/real" / _f), path_in_repo=f"real/{_f}", repo_id=DATA, repo_type="dataset")
            _log.append(f"`{_s}`: {_out.stdout.strip().splitlines()[-1]}, uploaded")
        READY.append(_s)
    mo.md("  \n".join(_log))
    return DATA, READY


@app.cell
def _(DATA, READY, REPO, SHOWN, hf_token, mo, sys):
    # two rows of each set at random; the sheets of the sets that may not be shown go to the private repo
    import matplotlib.pyplot as plt
    import numpy as np
    from huggingface_hub import HfApi as _Api

    sys.path[:0] = [str(REPO)] if str(REPO) not in sys.path else []
    from strokes import StrokeFile

    _shown = []
    for _s in READY:
        _f = StrokeFile(str(REPO / f"data/real/{_s}.sketch.parquet"))
        _fig, _axes = plt.subplots(2, 12, figsize=(14, 2.8))
        for _ax, _j in zip(_axes.flat, np.random.default_rng(0).choice(len(_f), min(24, len(_f)), replace=False)):
            for _q in _f.strokes(int(_j)):
                _ax.plot(_q[:, 0], -_q[:, 1], color="k", lw=0.8)
            _ax.set_title(str(_f.tables["label"][_f.cols["label"][_j]])[:18], fontsize=7), _ax.set_aspect("equal")
        [_ax.axis("off") for _ax in _axes.flat]
        _fig.suptitle(f"{_s}: {len(_f):,} drawings", fontsize=9)
        _path = REPO / f"data/real/{_s}.png"
        _fig.savefig(_path, dpi=110), plt.close(_fig)
        _Api(token=hf_token()).upload_file(path_or_fileobj=str(_path), path_in_repo=f"real/{_s}.png", repo_id=DATA, repo_type="dataset")
        _shown += [mo.image(str(_path))] if _s in SHOWN else []
    mo.vstack(_shown or [mo.md("none of the sets may be shown here; the sheets are on the data repo, under `real/`")])
    return


if __name__ == "__main__":
    app.run()
