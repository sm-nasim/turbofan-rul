"""Interactive demo: pick a test engine (or upload one) and get its RUL from both frameworks.

    python app/app.py        # then open http://127.0.0.1:7860

Requires the dataset (scripts/download_data.py) and trained models (scripts/run_benchmark.py).
"""

from __future__ import annotations

import sys
from functools import lru_cache
from pathlib import Path

import gradio as gr
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rul.data import SUBSETS, add_test_rul, load_subset, read_cmapss_file  # noqa: E402
from rul.inference import RULPredictor  # noqa: E402
from rul.runner import FRAMEWORKS, MODELS, load_config  # noqa: E402

RUNS = ROOT / "outputs" / "runs"
CFG_PATH = ROOT / "configs" / "default.yaml"
STYLE = {"pytorch": ("#257de0", "PyTorch"), "tensorflow": ("#f47230", "TensorFlow")}
AVAILABLE = [s for s in SUBSETS if (RUNS / s / "preprocessor.json").exists()]


@lru_cache(maxsize=16)
def predictor(subset: str, model: str, framework: str) -> RULPredictor:
    return RULPredictor(RUNS, subset, model, framework, config=CFG_PATH)


@lru_cache(maxsize=4)
def test_set(subset: str) -> pd.DataFrame:
    cfg = load_config(CFG_PATH)
    _, test, rul_end = load_subset(ROOT / cfg["data"]["dir"], subset)
    return add_test_rul(test, rul_end, max_rul=None)


def run(subset: str, model: str, unit: int, upload):
    if upload is not None:
        engine = read_cmapss_file(upload)
        engine = engine[engine.unit == engine.unit.iloc[0]]
        truth, title = None, f"Uploaded engine ({len(engine)} cycles)"
    else:
        df = test_set(subset)
        engine = df[df.unit == int(unit)]
        if engine.empty:
            raise gr.Error(f"{subset} has engines 1-{df.unit.max()}")
        truth, title = engine["rul"].to_numpy(), f"{subset} test engine {int(unit)}"

    fig, ax = plt.subplots(figsize=(9, 4))
    rows = []
    for fw in FRAMEWORKS:
        try:
            out = predictor(subset, model, fw).predict(engine)
        except FileNotFoundError:
            continue
        color, label = STYLE[fw]
        ax.fill_between(out["cycle"], out["lower"], out["upper"], color=color, alpha=0.18, lw=0)
        ax.plot(out["cycle"], out["mean"], color=color, lw=2, label=f"{label} (95% band shaded)")
        rows.append({"Framework": label, "Predicted RUL": f"{out['mean'][-1]:.0f}",
                     "95% interval": f"{out['lower'][-1]:.0f} - {out['upper'][-1]:.0f}",
                     "Plan maintenance within": f"{out['lower'][-1]:.0f} cycles"})
    if truth is not None:
        ax.plot(engine["cycle"], truth, color="#191919", ls="--", lw=1.5, label="true RUL")
        for r in rows:
            r["True RUL"] = f"{truth[-1]:.0f}"
    if not rows:
        raise gr.Error("No trained models found for this subset/model. Run scripts/run_benchmark.py first.")
    ax.set_xlabel("cycle")
    ax.set_ylabel("remaining useful life (cycles)")
    ax.set_title(f"{title}: {model.upper()} with MC-dropout uncertainty", loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#ececec")
    ax.legend(frameon=False)
    ax.set_ylim(bottom=0)
    fig.tight_layout()
    return fig, pd.DataFrame(rows)


def build() -> gr.Blocks:
    with gr.Blocks(title="Turbofan RUL") as demo:
        gr.Markdown(
            "## Turbofan engine remaining-useful-life (RUL) estimator\n"
            "Same model architecture trained in **PyTorch** and **TensorFlow** on NASA C-MAPSS. "
            "Shaded bands are 95% MC-dropout intervals (scaled by a factor calibrated on validation engines "
            "where `scripts/uncertainty.py` has been run; FD001 LSTM by default). The *plan maintenance within* "
            "column uses the lower bound (conservative). Models were trained with RUL capped at 125 cycles, so "
            "estimates near or above 125 mean *no visible degradation yet* rather than an exact count."
        )
        with gr.Row():
            subset = gr.Dropdown(AVAILABLE or list(SUBSETS), value=(AVAILABLE or ["FD001"])[0], label="Dataset")
            model = gr.Dropdown(list(MODELS), value="lstm", label="Model")
            unit = gr.Number(value=31, precision=0, label="Test engine #")
        upload = gr.File(label="...or upload one engine in raw C-MAPSS format (.txt)", type="filepath")
        go = gr.Button("Predict", variant="primary")
        plot = gr.Plot()
        table = gr.Dataframe(interactive=False)
        go.click(run, [subset, model, unit, upload], [plot, table])
        demo.load(run, [subset, model, unit, upload], [plot, table])
    return demo


if __name__ == "__main__":
    if not AVAILABLE:
        print("No trained models found: run scripts/download_data.py and scripts/run_benchmark.py first.")
    np.seterr(all="ignore")
    build().launch()
