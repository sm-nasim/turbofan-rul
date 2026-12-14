"""Create every figure used in the README (saved to reports/figures/).

    python scripts/make_figures.py

Needs the downloaded data; result figures appear once run_benchmark.py / uncertainty.py have run.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from rul.data import Preprocessor, add_train_rul, load_subset  # noqa: E402
from rul.runner import load_config  # noqa: E402

# Validated two-series palette (blue / orange); markers give a second, non-colour cue.
FW_STYLE = {
    "pytorch": {"color": "#257de0", "marker": "o", "label": "PyTorch"},
    "tensorflow": {"color": "#f47230", "marker": "^", "label": "TensorFlow"},
}
INK, MUTED, FAINT = "#191919", "#666666", "#c8c8c8"
MODEL_LABEL = {"cnn": "1D-CNN", "lstm": "LSTM", "transformer": "Transformer"}

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 100, "savefig.bbox": "tight", "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": MUTED,
    "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.8,
    "legend.frameon": False, "lines.linewidth": 2,
})


def save(fig, out: Path, name: str) -> None:
    fig.savefig(out / name)
    plt.close(fig)
    print("wrote", out / name)


# --------------------------------------------------------------------------- #
# Data figures
# --------------------------------------------------------------------------- #
def fig_sensor_trends(cfg, out):
    train, _, _ = load_subset(cfg["data"]["dir"], "FD001")
    train = add_train_rul(train, None)
    sensors = {"s2": "LPC outlet temp. (s2)", "s7": "HPC outlet pressure (s7)",
               "s11": "HPC static pressure (s11)", "s12": "Fuel flow / Ps30 (s12)"}
    fig, axes = plt.subplots(1, 4, figsize=(14, 3.2), sharex=True)
    for ax, (s, title) in zip(axes, sensors.items(), strict=True):
        for _, g in train.groupby("unit"):
            ax.plot(-g["rul"], g[s], color=FAINT, lw=0.5, alpha=0.6)
        mean = train.groupby("rul")[s].mean().sort_index()
        mean = mean[mean.index <= 300]
        ax.plot(-mean.index, mean.values, color=INK, lw=2, label="fleet mean")
        ax.set_title(title, loc="left")
        ax.set_xlabel("cycles before failure")
    axes[0].legend(loc="upper left")
    fig.suptitle("FD001: sensors drift as the engines approach failure (100 training engines)",
                 x=0.01, ha="left", fontsize=12, fontweight="bold", y=1.04)
    save(fig, out, "sensor_trends.png")


def fig_rul_target(cfg, out):
    train, _, _ = load_subset(cfg["data"]["dir"], "FD001")
    g = add_train_rul(train, None).query("unit == 1")
    cap = cfg["data"]["max_rul"]
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    ax.plot(g["cycle"], g["rul"], color=MUTED, lw=1.5, ls="--", label="true RUL (linear)")
    ax.plot(g["cycle"], g["rul"].clip(upper=cap), color=INK, lw=2, label=f"training target (capped at {cap:g})")
    ax.set_xlabel("cycle")
    ax.set_ylabel("remaining useful life (cycles)")
    ax.set_title("Piece-wise linear RUL target (engine 1, FD001)", loc="left")
    ax.legend()
    save(fig, out, "rul_target.png")


def fig_condition_normalisation(cfg, out):
    train, _, _ = load_subset(cfg["data"]["dir"], "FD002")
    pre = Preprocessor(sensors=cfg["data"]["sensors"], n_conditions=6).fit(train)
    norm = pre.transform(train)
    g_raw, g_norm = train.query("unit == 1"), norm.query("unit == 1")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.2))
    axes[0].plot(g_raw["cycle"], g_raw["s2"], color=INK, lw=1)
    axes[0].set_title("Raw sensor s2: jumps between 6 flight conditions", loc="left")
    axes[1].plot(g_norm["cycle"], g_norm["s2"], color=INK, lw=1)
    axes[1].set_title("After per-condition z-scoring: degradation trend visible", loc="left")
    for ax in axes:
        ax.set_xlabel("cycle")
    axes[0].set_ylabel("value")
    axes[1].set_ylabel("z-score")
    fig.suptitle("FD002, engine 1", x=0.01, ha="left", y=1.03, fontsize=12, fontweight="bold")
    save(fig, out, "condition_normalisation.png")


# --------------------------------------------------------------------------- #
# Result figures
# --------------------------------------------------------------------------- #
def fig_rmse_comparison(results: pd.DataFrame, out):
    subsets = sorted(results.subset.unique())
    models = [m for m in MODEL_LABEL if m in set(results.model)]
    fig, axes = plt.subplots(1, len(subsets), figsize=(3.4 * len(subsets), 3.4), sharey=True, squeeze=False)
    w = 0.38
    for ax, s in zip(axes[0], subsets, strict=True):
        sub = results[results.subset == s]
        for j, fw in enumerate(FW_STYLE):
            vals = [sub[(sub.model == m) & (sub.framework == fw)].test_rmse.mean() for m in models]
            x = np.arange(len(models)) + (j - 0.5) * w
            bars = ax.bar(x, vals, w - 0.03, color=FW_STYLE[fw]["color"], label=FW_STYLE[fw]["label"])
            ax.bar_label(bars, fmt="%.1f", fontsize=8, color=INK, padding=2)
        ax.set_xticks(range(len(models)), [MODEL_LABEL[m] for m in models])
        ax.set_title(s, loc="left")
        ax.grid(axis="x", visible=False)
    axes[0][0].set_ylabel("test RMSE (cycles, lower is better)")
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", ncol=2, bbox_to_anchor=(0.99, 1.06))
    fig.suptitle("Same architecture, same data, two frameworks", x=0.01, ha="left", y=1.03,
                 fontsize=12, fontweight="bold")
    save(fig, out, "rmse_comparison.png")


def fig_training_curves(runs: Path, subset: str, out):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.3), sharey=True)
    for ax, m in zip(axes, MODEL_LABEL, strict=True):
        for fw, st in FW_STYLE.items():
            f = runs / subset / f"{fw}_{m}_seed42" / "history.csv"
            if f.exists():
                h = pd.read_csv(f)
                ax.plot(h.epoch, h.val_rmse, color=st["color"], label=st["label"])
                best = h.val_rmse.idxmin()
                ax.plot(h.epoch[best], h.val_rmse[best], st["marker"], color=st["color"], ms=8,
                        markeredgecolor="white", markeredgewidth=1.5)
        ax.set_title(MODEL_LABEL[m], loc="left")
        ax.set_xlabel("epoch")
    axes[0].set_ylabel("validation RMSE")
    axes[0].set_ylim(top=40)
    axes[-1].legend()
    fig.suptitle(f"{subset}: validation curves (marker = best epoch restored by early stopping)",
                 x=0.01, ha="left", y=1.04, fontsize=12, fontweight="bold")
    save(fig, out, "training_curves.png")


def fig_test_predictions(runs: Path, subset: str, model: str, out):
    fig, ax = plt.subplots(figsize=(11, 3.6))
    truth = None
    for fw, st in FW_STYLE.items():
        f = runs / subset / f"{fw}_{model}_seed42" / "test_predictions.csv"
        if not f.exists():
            continue
        d = pd.read_csv(f).sort_values("rul_true", kind="stable").reset_index(drop=True)
        truth = d.rul_true
        ax.plot(d.index, d.rul_pred, st["marker"], color=st["color"], ms=4.5, alpha=0.85, label=st["label"],
                markeredgecolor="white", markeredgewidth=0.5)
    if truth is not None:
        ax.plot(truth.index, truth, color=INK, lw=2, label="true RUL", zorder=0)
    ax.set_xlabel("test engines, sorted by true RUL")
    ax.set_ylabel("RUL (cycles)")
    ax.set_title(f"{subset} test set: {MODEL_LABEL[model]} predictions vs. truth", loc="left")
    ax.legend(ncol=3, loc="upper left")
    save(fig, out, "test_predictions.png")


def fig_uncertainty(unc_dir: Path, subset: str, model: str, out):
    files = {fw: unc_dir / f"{subset}_{model}_{fw}.npz" for fw in FW_STYLE}
    files = {k: v for k, v in files.items() if v.exists()}
    if not files:
        return
    first = np.load(next(iter(files.values())))
    units = np.unique(first["unit_traj"])
    fig, axes = plt.subplots(len(files), len(units), figsize=(4.3 * len(units), 3.0 * len(files)),
                             sharey=True, squeeze=False)
    for i, (fw, f) in enumerate(files.items()):
        z = np.load(f)
        mc = z["mc_traj"]  # (M, T, N)
        mean = mc.mean((0, 1))
        # Ensemble + MC-dropout std, rescaled by the factor calibrated on validation engines.
        std = np.sqrt(mc.var(1).mean(0) + mc.mean(1).var(0)) * float(z.get("calib_ensemble_mc", 1.0))
        st = FW_STYLE[fw]
        for j, u in enumerate(units):
            ax, k = axes[i][j], z["unit_traj"] == u
            cyc = z["cycle_traj"][k]
            ax.fill_between(cyc, mean[k] - 1.96 * std[k], mean[k] + 1.96 * std[k], color=st["color"],
                            alpha=0.18, lw=0, label="calibrated 95% interval")
            ax.plot(cyc, mean[k], color=st["color"], lw=2, label=f"{st['label']} prediction")
            ax.plot(cyc, z["y_traj"][k], color=INK, lw=1.5, ls="--", label="true RUL")
            ax.set_title(f"{st['label']}: test engine {int(u)}", loc="left")
            if i == len(files) - 1:
                ax.set_xlabel("cycle")
        axes[i][0].set_ylabel("RUL (cycles)")
        axes[i][-1].legend(loc="lower left", fontsize=8)
    fig.subplots_adjust(hspace=0.38)
    fig.suptitle(f"{subset}: RUL over each engine's observed life with ensemble + MC-dropout uncertainty",
                 x=0.01, ha="left", y=0.97, fontsize=12, fontweight="bold")
    save(fig, out, "uncertainty_trajectories.png")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--runs", default="outputs/runs")
    p.add_argument("--unc", default="outputs/uncertainty")
    p.add_argument("--reports", default="reports")
    p.add_argument("--subset", default="FD001")
    p.add_argument("--model", default=None, help="model for prediction/UQ plots (default: best on --subset)")
    a = p.parse_args()

    cfg = load_config(a.config)
    out = Path(a.reports) / "figures"
    out.mkdir(parents=True, exist_ok=True)
    runs = Path(a.runs)

    fig_sensor_trends(cfg, out)
    fig_rul_target(cfg, out)
    fig_condition_normalisation(cfg, out)

    rows = [json.loads(f.read_text()) for f in runs.glob("*/*_seed42/metrics.json")]
    if rows:
        res = pd.DataFrame(rows)
        model = a.model or res[res.subset == a.subset].groupby("model").test_rmse.mean().idxmin()
        fig_rmse_comparison(res, out)
        fig_training_curves(runs, a.subset, out)
        fig_test_predictions(runs, a.subset, model, out)
    fig_uncertainty(Path(a.unc), a.subset, a.model or "lstm", out)


if __name__ == "__main__":
    main()
