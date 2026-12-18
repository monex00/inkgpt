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
#     "anywidget",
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
        # InkGPT · erase and redraw, on molab

        The drawing model (`sketch.pt`, 54M) is fine-tuned to draw what is missing from a drawing: the strokes that
        stay come first, then a mark, the place to draw in, and the strokes to draw (`inpaint.py`). It learns from
        ControlSketch, 34,989 drawings of 100 things laid out in 32 curves each (SwiftSketch, Arar et al. 2025, read from
        ControlSketch-Part, Du et al. 2026), with a part erased or a second drawing added, alone or in a scene of two or
        three things. A smaller share are simple drawings, made by `sketch.pt` itself and from Quick, Draw! (Google, CC BY 4.0),
        so that it still completes those: each drawing comes with its source, and a scene never mixes two.

        1. clone `monex00/inkgpt` at a branch, fetch `sketch.pt` and the text tower from the release;
        2. the drawings (`tools/controlsketch.py`, `tools/selfdraw.py`, `tools/quickdraw.py`) and their vectors (SigLIP 2);
        3. fine-tune, checkpoints to a private Hugging Face repo;
        4. try it: a pad to draw on, rub strokes out or mark a place, and have a model draw there (works before training
           too, with `sketch.pt`, which only continues what it sees);
        5. held-out drawings with a part erased, redrawn by both models.

        The Hugging Face token comes from the `HF_TOKEN` environment variable or the password field below; it is never
        printed or saved in the notebook.
        """
    )
    return (mo,)


@app.cell
def _():
    import os
    import shutil
    import signal
    import subprocess
    import sys
    import time
    import urllib.request
    import zipfile
    from pathlib import Path
    return Path, os, shutil, signal, subprocess, sys, time, urllib, zipfile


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
    commit = subprocess.run(["git", "-C", str(REPO), "log", "-1", "--format=%h %s"], capture_output=True, text=True).stdout.strip()
    commit
    return (REPO,)


@app.cell
def _(REPO, hf_token, mo, urllib, zipfile):
    import torch
    from huggingface_hub import HfApi, hf_hub_download

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    _release = "https://github.com/greydanus/pengpt/releases/download/models-2026-11-16/"
    for _f in ("sketch.pt", "siglip-text.npz"):
        if not zipfile.is_zipfile(REPO / "out/release" / _f):  # both are zip files: one cut short by a stopped cell is fetched again
            (REPO / "out/release").mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(_release + _f, REPO / "out/release" / _f)
    DATA, CHECKPOINTS = "monex00/kesu-data", "monex00/kesu-checkpoints"
    hf_api = lambda: HfApi(token=hf_token())
    mo.md(f"torch {torch.__version__} · {torch.cuda.get_device_name(0) if DEVICE == 'cuda' else 'no GPU'} · `sketch.pt` and the "
          f"text tower ready")
    return CHECKPOINTS, DATA, DEVICE, hf_api, hf_hub_download


@app.cell
def _(mo):
    per = mo.ui.number(start=10, stop=2000, value=400, label="ControlSketch drawings a category, at most")
    simple = mo.ui.number(start=0.0, stop=0.9, step=0.05, value=0.8, label="share of simple drawings")
    quick = mo.ui.number(start=0.0, stop=1.0, step=0.025, value=0.125, label="of them, Quick, Draw! (the rest the model's own)")
    data_button = mo.ui.switch(label="get the drawings")
    mo.vstack([mo.md("**The drawings.** They are fetched from the private data repo if they are there; otherwise they are made, seen by "
                     "SigLIP 2 (`inpaint.py vectors`) and uploaded. Turn the switch on, then run the cell below if it does not start "
                     "by itself. v7 learns mostly from the model's own drawings, clean and simple, as v3 did: 70% of them, 10% Quick, Draw!, 20% "
                     "ControlSketch."), mo.hstack([per, simple, quick, data_button])])
    return data_button, per, quick, simple


@app.cell
def _(DATA, REPO, data_button, hf_api, hf_hub_download, hf_token, mo, per, quick, shutil, simple, subprocess, sys):
    mo.stop(not data_button.value)
    hf_token()  # a missing token stops here, before the work
    sys.path[:0] = [str(REPO)] if str(REPO) not in sys.path else []
    from strokes import StrokeFile

    # the file's name is the source of its drawings: sketch.pt knows controlsketch and quickdraw, and takes selfdraw as no source
    _sets = [("controlsketch", per.value, 1 - simple.value), ("selfdraw", 150, simple.value * (1 - quick.value)), ("quickdraw", 500, simple.value * quick.value)]
    FILES, _spec, _done = [], [], []
    (REPO / "data").mkdir(exist_ok=True)
    for _name, _per, _share in _sets:
        if not _share:
            continue
        _file = f"data/{_name}.sketch.parquet"
        _both = [_file, _file.replace(".sketch.", ".vectors.")]
        try:
            for _path in _both:
                shutil.copy(hf_hub_download(DATA, f"{_name}/{_per}/{_path[5:]}", repo_type="dataset", token=hf_token()), REPO / _path)
            _how = "fetched from the data repo"
        except Exception:
            for _make in ([f"tools/{_name}.py", "--per", str(_per), "--out", _file], ["inpaint.py", "vectors", "--dataset", _file]):
                print(*_make, flush=True)
                subprocess.run([sys.executable, *_make], cwd=REPO, check=True)
            for _path in _both:
                hf_api().upload_file(path_or_fileobj=str(REPO / _path), path_in_repo=f"{_name}/{_per}/{_path[5:]}", repo_id=DATA,
                                     repo_type="dataset")
            _how = "made, seen by SigLIP 2 and uploaded"
        _n = len(StrokeFile(str(REPO / _file)))
        FILES.append(_file), _spec.append(f"{_file}:{1e5 * _share / _n:.4f}")  # a weight is of one drawing, a share of the whole file
        _done.append(f"`{_file}`: {_n:,} drawings, {_share:.0%} of what the model sees, {_how}")
    DATASET = ",".join(_spec)
    mo.md("  \n".join(_done))
    return DATASET, FILES, StrokeFile


@app.cell
def _(FILES, REPO, StrokeFile, mo):
    # what the model will learn from, at random: two rows of each file
    import matplotlib.pyplot as plt
    import numpy as np

    _fig, _axes = plt.subplots(2 * len(FILES), 12, figsize=(14, 2.6 * len(FILES)))
    for _k, _file in enumerate(FILES):
        _f = StrokeFile(str(REPO / _file))
        for _ax, _j in zip(_axes[2 * _k:2 * _k + 2].flat, np.random.default_rng(0).choice(len(_f), 24, replace=False)):
            for _s in _f.strokes(int(_j)):
                _ax.plot(_s[:, 0], -_s[:, 1], color="k", lw=0.8)
            _ax.set_title(_f.tables["label"][_f.cols["label"][_j]], fontsize=7), _ax.axis("off"), _ax.set_aspect("equal")
    plt.tight_layout()
    _fig
    return np, plt


@app.cell
def _(mo):
    run_name = mo.ui.text(value="inpaint_v7", label="run")
    init = mo.ui.text(value="inpaint_v6b", label="start from (a run on the checkpoints repo, or sketch.pt)")
    steps = mo.ui.number(start=10, stop=100_000, value=6_000, label="steps")
    lr_scale = mo.ui.number(start=0.01, stop=1.0, step=0.01, value=0.1, label="learning rate x")
    image_size = mo.ui.number(start=0, stop=256, value=96, label="Eye: pixels a side (0: none)")
    image_kept = mo.ui.number(start=-1, stop=768, value=256, label="Eye: strokes kept as tokens (A: 0, B: 256, all: -1)")
    upload_every = mo.ui.number(start=1, stop=120, value=10, label="upload every (minutes)")
    train_button = mo.ui.switch(label="train")
    mo.vstack([mo.md("**Fine-tune** to inpaint (`inpaint.py train`), its learning rates scaled down. v6 starts from `inpaint_v5` "
                     "and gives it an Eye: pictures of the scene, the strokes kept as tokens too in arm B "
                     "(`inpaint_v6a`: 0, `inpaint_v6b`: 256). v7 starts from `inpaint_v6b`, its Eye already trained, on the cleaner mix. Turn the switch on, then run the cell below if it does not start "
                     "by itself; turn it off when done."),
               mo.hstack([run_name, init, steps, lr_scale]), mo.hstack([image_size, image_kept, upload_every]), train_button])
    return image_kept, image_size, init, lr_scale, run_name, steps, train_button, upload_every


@app.cell
def _(CHECKPOINTS, DATASET, DEVICE, REPO, hf_api, image_kept, image_size, init, lr_scale, mo, os, run_name, signal, steps, subprocess, sys, time, train_button, upload_every):
    mo.stop(not train_button.value)
    _out = f"out/{run_name.value}"
    _k = lr_scale.value
    _init = "out/release/sketch.pt" if init.value in ("", "sketch.pt") else f"out/{init.value}/best.pt"
    if not (REPO / _init).exists():
        hf_api().hf_hub_download(CHECKPOINTS, f"{init.value}/best.pt", local_dir=str(REPO / "out"))
    _args = [sys.executable, "inpaint.py", "train", "--init", _init, "--dataset", DATASET, "--out_dir", _out, "--steps", str(steps.value),
             "--batch_tokens", "65536", "--pad", "16", "--learning_rate", str(6e-3 * _k), "--embedding_lr", str(6e-3 * _k),
             "--matrix_lr", str(0.04 * _k), "--warmup", "100", "--eval_every", "500", "--sample_every", "1000",
             "--showcase", "cat|bicycle|house", "--keep", "true", "--device", DEVICE]
    if image_size.value:
        _args += ["--image_size", str(image_size.value), "--image_kept", str(image_kept.value)]
    if (REPO / _out / "last.pt").exists():
        _args += ["--resume", f"{_out}/last.pt"]
    _api, _log = hf_api(), REPO / _out / "train.log"
    _log.parent.mkdir(parents=True, exist_ok=True)

    def _upload(final=False):
        _api.upload_folder(repo_id=CHECKPOINTS, folder_path=str(REPO / _out), path_in_repo=run_name.value,
                           allow_patterns=["best.pt", "last.pt", "metrics.jsonl", "train.log", "progress/*.png"],
                           commit_message=f"{run_name.value}: {'final' if final else 'progress'} at {time.strftime('%Y-%m-%d %H:%M:%S')}")

    with open(_log, "a") as _f:
        _p = subprocess.Popen(_args, cwd=REPO, stdout=_f, stderr=subprocess.STDOUT, start_new_session=True,
                              env={**os.environ, "PYTHONUNBUFFERED": "1"})
        _last = time.time()
        try:
            while _p.poll() is None:
                time.sleep(20)
                _steps = [_l for _l in _log.read_text(errors="replace").splitlines() if _l.startswith("step ")]
                mo.output.replace(mo.md(f"`{_steps[-1]}`" if _steps else "starting"))
                if time.time() - _last > 60 * upload_every.value:
                    _upload()
                    _last = time.time()
        finally:  # stopping the cell stops the training and its loaders; the next run resumes from last.pt
            if _p.poll() is None:
                os.killpg(_p.pid, signal.SIGTERM)
    _upload(final=True)
    mo.md(f"run `{run_name.value}` ended with code {_p.returncode}; the last lines of its log:\n\n```\n"
          + "\n".join(_log.read_text(errors="replace").splitlines()[-12:]) + "\n```")
    return


@app.cell
def _(mo):
    bench_runs = mo.ui.text(value="inpaint_v3,inpaint_v7", label="runs to answer the bench")
    bench_button = mo.ui.switch(label="bench")
    mo.vstack([mo.md("**Bench** (`tools/eval_gap.py run`): the fixed requests of `gapbench.json` on the data repo, 84 erasures "
                     "and 20 additions, answered by each run through the pad's own steps with the SigLIP 2 judge; the answers "
                     "go to the checkpoints repo, under `bench/`."), mo.hstack([bench_runs, bench_button])])
    return bench_button, bench_runs


@app.cell
def _(CHECKPOINTS, DATA, DEVICE, REPO, bench_button, bench_runs, hf_api, mo, subprocess, sys):
    mo.stop(not bench_button.value)
    _api, _done = hf_api(), []
    _bench = _api.hf_hub_download(DATA, "bench/gapbench.json", repo_type="dataset", local_dir=str(REPO / "out"))
    for _run in [r.strip() for r in bench_runs.value.split(",") if r.strip()]:
        _model = REPO / "out" / _run / "best.pt"
        if not _model.exists():
            _api.hf_hub_download(CHECKPOINTS, f"{_run}/best.pt", local_dir=str(REPO / "out"))
        _out = REPO / "out" / f"gapbench_{_run}.pkl"
        _r = subprocess.run([sys.executable, "tools/eval_gap.py", "run", "--model", str(_model), "--bench", _bench, "--out", str(_out),
                             "--judge", "google/siglip2-base-patch16-224", "--device", DEVICE], cwd=REPO, capture_output=True, text=True)
        _api.upload_file(path_or_fileobj=str(_out), path_in_repo=f"bench/{_out.name}", repo_id=CHECKPOINTS)
        _done.append(f"{_run}: " + (_r.stdout.strip().splitlines() or ["no output"])[-1] + (f" (exit {_r.returncode})" if _r.returncode else ""))
    mo.md("\n\n".join(_done))
    return


@app.cell
def _(mo):
    pad_button = mo.ui.switch(label="open the pad", value=True)
    judge_button = mo.ui.switch(label="show only a drawing SigLIP 2 takes for the words (1.5 GB the first time)", value=True)
    mo.vstack([mo.md("**Try it.** Draw, or write what you want and press *draw* on the empty pad. With the *eraser* touch the strokes to "
                     "take away, then press *draw* again: the new ink is pink. To add something, press *where*, drag a box, and write "
                     "only the new thing (`hat`). *illustrator* and *simple* are one model asked for two styles: take the one of your drawing. "
                     "Run the cell below again after training: the new model joins the list. A word a letter or two off is "
                     "taken for the known word it is near."), pad_button, judge_button])
    return judge_button, pad_button


@app.cell
def _(CHECKPOINTS, DEVICE, REPO, hf_hub_download, hf_token, judge_button, mo, pad_button, run_name, shutil, sys):
    mo.stop(not pad_button.value)
    sys.path[:0] = [str(REPO), str(REPO / "inference"), str(REPO / "tools")]
    import inpaint as I
    import pengpt as P
    import vectors
    from sketchpad import Judge, Pad

    I.text_tower(str(REPO / "out/release/siglip-text.npz"))
    MODELS = {}
    for _name in ("sketch.pt", "inpaint_v3", "inpaint_v4", run_name.value):
        _mark = _name != "sketch.pt"
        _path = REPO / (f"out/{_name}/best.pt" if _mark else "out/release/sketch.pt")
        if not _path.exists():
            try:
                _got = hf_hub_download(CHECKPOINTS, f"{_name}/best.pt", token=hf_token())
                _path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(_got, _path)
            except Exception:
                pass  # not trained yet
        if _path.exists():
            _model, _ds, _, _ = P.load_for_sampling(str(_path), DEVICE)
            _styles = {"sketch.pt": {"": "controlsketch"}, "inpaint_v3": {"": ""}, "inpaint_v4": {"": "controlsketch"}}
            for _style, _source in _styles.get(_name, {" illustrator": "controlsketch", " simple": ""}).items():
                MODELS[_name + _style] = (_model.eval(), _ds, _mark, _source)
    _judge = Judge(encoder=vectors.Siglip("google/siglip2-base-patch16-224")) if judge_button.value else None
    pad = mo.ui.anywidget(Pad(MODELS, judge=_judge))
    pad
    return I, MODELS, P


@app.cell
def _(mo):
    show_button = mo.ui.switch(label="redraw held-out drawings")
    mo.vstack([mo.md("**Look.** Held-out drawings with a part erased, drawn again by each model on the pad's list. The figure goes to "
                     "the run's folder in the checkpoint repo."), show_button])
    return (show_button,)


@app.cell
def _(CHECKPOINTS, FILES, I, MODELS, P, REPO, StrokeFile, hf_api, mo, np, plt, run_name, show_button):
    mo.stop(not show_button.value)
    from strokes import held_out, to_points, to_strokes

    _rows = []
    for _file in FILES[:2]:
        _f = StrokeFile(str(REPO / _file))
        _ids = np.random.default_rng(0).permutation(np.flatnonzero(held_out(_f, 50)))
        _all = [(_f.tables["label"][_f.cols["label"][_j]], to_strokes(P.centred(_f.strokes(int(_j)))), int(_j)) for _j in _ids[:40]]
        _cuts = [(_l, *_split, f"{_l}: the part erased") for _l, _s, _j in _all
                 if (_split := I.cut(to_points(_s), np.random.default_rng(_j), tail=0))]
        _scenes = []
        for (_l, _kept, _gone, _), (_, _s, _j) in zip(_cuts[5:8], _all[30:33]):
            _other = I.beside(_kept + _gone, _s, np.random.default_rng(_j), least=0.7, most=1.4)
            _box = I.around(_kept + _gone + _other)
            _fit = lambda strokes, box=_box: [(s - box.mean(0)) / np.ptp(box, 0).max() for s in strokes]
            _scenes.append((_l, _fit(_other + _kept), _fit(_gone), f"{_l}: the part erased, in a scene"))
        _rows += _cuts[:5] + _scenes + [(_b[0], _a[1], I.set_on(_a[1], _b[1], np.random.default_rng(_b[2])), f"{_a[0]}, {_b[0]} to add")
                              for _a, _b in zip(_all[20:23], _all[23:26])]
    _fig, _axes = plt.subplots(len(_rows), 1 + len(MODELS), figsize=(2.8 * (1 + len(MODELS)), 2.6 * len(_rows)), squeeze=False)
    for _line, (_label, _kept, _gone, _what) in zip(_axes, _rows):
        _drawn = [(_what, _gone, "#bbbbbb")]
        _drawn += [(_name, I.redraw(_m, _ds, _kept, _label, I.around(_gone, 0.04), seed=1, mark=_mark, tries=4, source=_source), "#d6336c")
                   for _name, (_m, _ds, _mark, _source) in MODELS.items()]
        for _ax, (_title, _ink, _color) in zip(_line, _drawn):
            for _strokes, _c in ((_kept, "k"), (_ink, _color)):
                for _s in _strokes:
                    _ax.plot(_s[:, 0], -_s[:, 1], color=_c, lw=1.2)
            _ax.set_title(_title, fontsize=8), _ax.set_aspect("equal"), _ax.axis("off")
    _path = REPO / f"out/{run_name.value}/redraw.png"
    _path.parent.mkdir(parents=True, exist_ok=True)
    plt.tight_layout(), plt.savefig(_path, dpi=110)
    hf_api().upload_file(path_or_fileobj=str(_path), path_in_repo=f"{run_name.value}/redraw.png", repo_id=CHECKPOINTS)
    _fig
    return


if __name__ == "__main__":
    app.run()
