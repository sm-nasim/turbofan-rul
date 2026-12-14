"""Animated README figures (GIF), built only from measured C-MAPSS data and model predictions.

    python scripts/make_animations.py

1. engine_health.gif: schematic turbofan gas path coloured by the drift of the measured station
   temperatures (T24 LPC exit, T30 HPC exit, T50 LPT exit) from the engine's own early-life baseline,
   alongside the live RUL prediction and its uncertainty band. Values between stations are
   interpolated; the combustor / HPT section is not instrumented and is marked as such. The moving
   dots only indicate flow direction.
2. fleet_health.gif: predicted health index (RUL / 125) of every FD001 test engine, filled in cycle by cycle.

Needs the dataset and the seed-42 LSTM from run_benchmark.py.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rul.data import add_test_rul, load_subset  # noqa: E402
from rul.inference import RULPredictor  # noqa: E402
from rul.runner import load_config  # noqa: E402

INK, MUTED = "#191919", "#666666"
BLUE = "#257de0"

# Axial positions (arbitrary units) of the instrumented stations and the annulus shape.
STATIONS = {"T2 fan inlet": (0.6, "s1"), "T24 LPC exit": (2.8, "s2"), "T30 HPC exit": (5.0, "s3"),
            "T50 LPT exit": (9.4, "s4")}
COMBUSTOR = (5.2, 7.4)  # not instrumented


def annulus(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Hub and casing radius of a simple two-spool turbofan core along x in [0, 10]."""
    tip = np.interp(x, [0, 0.8, 1.2, 3, 5, 5.3, 7.3, 7.6, 10], [2.6, 2.6, 1.6, 1.25, 0.95, 1.15, 1.15, 1.0, 1.45])
    hub = np.interp(x, [0, 0.8, 1.2, 3, 5, 5.3, 7.3, 7.6, 10], [0.35, 0.5, 0.65, 0.75, 0.75, 0.6, 0.6, 0.7, 0.75])
    return hub, tip


def engine_health(cfg, out: Path, subset: str, unit: int, frames: int, fps: int) -> None:
    _, test_raw, rul_end = load_subset(ROOT / cfg["data"]["dir"], subset)
    test = add_test_rul(test_raw, rul_end, None)
    eng = test[test.unit == unit].sort_values("cycle").reset_index(drop=True)

    pred = RULPredictor(ROOT / "outputs" / "runs", subset, "lstm", "pytorch",
                        config=ROOT / "configs" / "default.yaml").predict(eng, mc_samples=30)
    cyc_p, mu, lo, hi = pred["cycle"], pred["mean"], pred["lower"], pred["upper"]

    # Drift of each station temperature from this engine's first 30 cycles, in units of its early-life std,
    # smoothed with a 10-cycle moving average so the colours are not dominated by sensor noise.
    drift = {}
    for name, (_, s) in STATIONS.items():
        v = eng[s].rolling(10, min_periods=1).mean().to_numpy()
        base, sd = eng[s].iloc[:30].mean(), eng[s].iloc[:30].std()
        drift[name] = (v - base) / sd if sd > 1e-9 else np.zeros_like(v)
    xs_st = np.array([p for p, _ in STATIONS.values()])

    x = np.linspace(0, 10, 300)
    y = np.linspace(-2.8, 2.8, 220)
    X, Y = np.meshgrid(x, y)
    hub, tip = annulus(x)
    inside = (np.abs(Y) >= hub[None, :]) & (np.abs(Y) <= tip[None, :])
    vmax = 6.0
    norm = TwoSlopeNorm(vmin=-vmax, vcenter=0, vmax=vmax)

    fig = plt.figure(figsize=(11, 4.2))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.35, 1], wspace=0.18, left=0.01, right=0.98, top=0.9, bottom=0.12)
    ax, ar = fig.add_subplot(gs[0]), fig.add_subplot(gs[1])

    # flow tracers (illustrative: direction only)
    rng = np.random.default_rng(0)
    n_tr = 90
    tr_x = rng.uniform(0, 10, n_tr)
    tr_f = rng.uniform(0.1, 0.9, n_tr) * rng.choice([-1, 1], n_tr)  # fraction across annulus, upper/lower half

    ts = np.linspace(cyc_p[0], eng.cycle.iloc[-1], frames).astype(int)

    def field(t):
        i = int(np.searchsorted(eng.cycle.to_numpy(), t))
        vals = np.array([drift[n][min(i, len(eng) - 1)] for n in STATIONS])
        return np.where(inside, np.interp(X, xs_st, vals), np.nan), vals

    f0, _ = field(ts[0])
    mesh = ax.pcolormesh(X, Y, f0, cmap="RdBu_r", norm=norm, shading="auto", rasterized=True)
    ax.plot(x, tip, x, -tip, x, hub, x, -hub, color=INK, lw=1)
    ax.fill_between(x, -hub, hub, color="#d9d9d9", lw=0)  # shaft / spinner
    ax.axvspan(*COMBUSTOR, ymin=0.05, ymax=0.95, facecolor="none", edgecolor=MUTED, hatch="///", lw=0, alpha=0.5)
    ax.text(np.mean(COMBUSTOR), 0, "combustor / HPT\n(not instrumented,\ninterpolated)", ha="center", va="center",
            fontsize=7, color=MUTED)
    for name, (px, _) in STATIONS.items():
        ax.axvline(px, color=INK, lw=0.6, ls=":", ymin=0.06, ymax=0.94)
        ax.text(px, 2.75, name.split()[0], ha="center", va="bottom", fontsize=8, color=INK)
    dots = ax.scatter([], [], s=4, color="white", edgecolors="none", alpha=0.8)
    ax.set_xlim(0, 10)
    ax.set_ylim(-2.8, 3.1)
    ax.set_aspect("equal")
    ax.axis("off")
    cb = fig.colorbar(mesh, ax=ax, orientation="horizontal", fraction=0.05, pad=0.02, shrink=0.7)
    cb.set_label("temperature drift from the engine's healthy baseline (early-life std units)", fontsize=8)
    title = ax.set_title("", loc="left", fontsize=11, fontweight="bold")

    ar.plot(eng.cycle, eng.rul, color=INK, lw=1.4, ls="--", label="true RUL")
    band = [ar.fill_between([], [], [], color=BLUE, alpha=0.2, lw=0)]
    (line,) = ar.plot([], [], color=BLUE, lw=2, label="predicted (95% band)")
    (now,) = ar.plot([], [], "o", color=BLUE, ms=6, markeredgecolor="white")
    ar.set_xlim(eng.cycle.iloc[0], eng.cycle.iloc[-1] + 5)
    ar.set_ylim(0, max(140, float(eng.rul.max()) * 0.55))
    ar.set_xlabel("cycle")
    ar.set_ylabel("remaining useful life (cycles)")
    ar.spines[["top", "right"]].set_visible(False)
    ar.grid(color="#ececec")
    ar.legend(frameon=False, loc="upper right", fontsize=8)
    txt = ar.text(0.02, 0.04, "", transform=ar.transAxes, fontsize=9, color=INK)

    def update(k):
        t = ts[k]
        f, vals = field(t)
        mesh.set_array(f.ravel())
        # move tracers downstream
        tr_x[:] = (tr_x + 0.18) % 10
        h, tp = annulus(tr_x)
        dots.set_offsets(np.c_[tr_x, np.sign(tr_f) * (h + np.abs(tr_f) * (tp - h))])
        title.set_text(f"{subset} test engine {unit} | cycle {t}")
        j = int(np.searchsorted(cyc_p, t, side="right"))
        if j > 0:
            line.set_data(cyc_p[:j], mu[:j])
            now.set_data([cyc_p[j - 1]], [mu[j - 1]])
            band[0].remove()
            band[0] = ar.fill_between(cyc_p[:j], lo[:j], hi[:j], color=BLUE, alpha=0.2, lw=0)
            true_now = float(eng.rul[eng.cycle == cyc_p[j - 1]].iloc[0])
            txt.set_text(f"predicted {mu[j - 1]:.0f} cycles ({lo[j - 1]:.0f}-{hi[j - 1]:.0f})   true {true_now:.0f}")
        return mesh, dots, line, now, txt

    anim = FuncAnimation(fig, update, frames=frames, blit=False)
    path = out / "engine_health.gif"
    anim.save(path, writer=PillowWriter(fps=fps), dpi=90)
    plt.close(fig)
    print("wrote", path, f"{path.stat().st_size / 1e6:.2f} MB")


def fleet_health(cfg, out: Path, subset: str, frames: int, fps: int) -> None:
    _, test_raw, rul_end = load_subset(ROOT / cfg["data"]["dir"], subset)
    test = add_test_rul(test_raw, rul_end, None)
    pred = RULPredictor(ROOT / "outputs" / "runs", subset, "lstm", "pytorch", config=ROOT / "configs" / "default.yaml")
    units = test.groupby("unit")["cycle"].max().sort_values().index.to_numpy()
    max_c = int(test.cycle.max())
    H = np.full((len(units), max_c + 1), np.nan)
    for r, u in enumerate(units):
        p = pred.predict(test[test.unit == u], mc_samples=1)
        H[r, p["cycle"]] = np.clip(p["mean"] / cfg["data"]["max_rul"], 0, 1)

    fig, ax = plt.subplots(figsize=(10, 4.2))
    show = np.full_like(H, np.nan)
    im = ax.imshow(show, aspect="auto", cmap="RdYlGn", vmin=0, vmax=1, origin="lower", interpolation="nearest",
                   extent=[0, max_c, 0, len(units)])
    cb = fig.colorbar(im, ax=ax, pad=0.01)
    cb.set_label("predicted health (RUL / 125)")
    ax.set_xlabel("cycle")
    ax.set_ylabel("test engines (sorted by observed length)")
    ax.spines[["top", "right"]].set_visible(False)
    title = ax.set_title("", loc="left", fontsize=11, fontweight="bold")
    ts = np.linspace(30, max_c, frames).astype(int)

    def update(k):
        t = ts[k]
        show[:, : t + 1] = H[:, : t + 1]
        im.set_data(show)
        title.set_text(f"{subset}: fleet health as the engines run | cycle {t}")
        return (im,)

    anim = FuncAnimation(fig, update, frames=frames, blit=False)
    path = out / "fleet_health.gif"
    anim.save(path, writer=PillowWriter(fps=fps), dpi=90)
    plt.close(fig)
    print("wrote", path, f"{path.stat().st_size / 1e6:.2f} MB")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--subset", default="FD001")
    p.add_argument("--unit", type=int, default=49, help="test engine for engine_health.gif")
    p.add_argument("--frames", type=int, default=60)
    p.add_argument("--fps", type=int, default=10)
    a = p.parse_args()
    cfg = load_config(ROOT / "configs" / "default.yaml")
    out = ROOT / "reports" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    engine_health(cfg, out, a.subset, a.unit, a.frames, a.fps)
    fleet_health(cfg, out, a.subset, a.frames, a.fps)


if __name__ == "__main__":
    main()
