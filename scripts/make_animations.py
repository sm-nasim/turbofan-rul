"""Animated README figures (GIF), built only from measured C-MAPSS data and model predictions.

    python scripts/make_animations.py

1. engine_health.gif
   (a) Meridional section of a two-spool high-bypass turbofan (upper half, schematic geometry). The core
       flow path is coloured by the measured temperature rise above the engine's healthy baseline,
       dT [degR], at stations 24 (LPC exit), 30 (HPC exit) and 50 (LPT exit), linearly interpolated
       between stations. The combustor / HPT is not instrumented in C-MAPSS and is hatched.
   (b) Station temperature rise vs. cycle.  (c) Predicted RUL with 95% band vs. true RUL.
2. fleet_health.gif: predicted health index (RUL / 125) of every FD001 test engine vs. cycle.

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
from matplotlib.colors import BoundaryNorm  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rul.data import add_test_rul, load_subset  # noqa: E402
from rul.inference import RULPredictor  # noqa: E402
from rul.runner import load_config  # noqa: E402

# Journal-style formatting
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
    "axes.linewidth": 0.8, "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True,
    "ytick.right": True, "xtick.major.size": 3.5, "ytick.major.size": 3.5, "legend.fontsize": 8,
    "legend.frameon": True, "legend.edgecolor": "0.3", "legend.fancybox": False,
})
INK = "#1a1a1a"
C_PT = "#1f4e9c"  # prediction colour
C_ST = {"24": "#1f4e9c", "30": "#d1495b", "50": "#2a9d8f"}

# ---------------------------------------------------------------------------- #
# Schematic two-spool turbofan geometry (metres, upper half; r = 0 is the axis)
# ---------------------------------------------------------------------------- #
XS = {"2": 0.44, "24": 1.12, "30": 1.90, "50": 3.02}  # station axial positions
HOT = (1.93, 2.55)  # combustor + HPT (+ LPT inlet): not instrumented
SENSOR = {"24": "s2", "30": "s3", "50": "s4"}  # T24, T30, T50 [degR]

_hub_pts = ([0.0, 0.08, 0.25, 0.40, 0.65, 1.10, 1.90, 1.95, 2.50, 3.05, 3.20],
            [0.00, 0.12, 0.23, 0.27, 0.30, 0.34, 0.40, 0.36, 0.35, 0.30, 0.22])
_case_pts = ([0.65, 0.80, 1.10, 1.15, 1.90, 1.95, 2.25, 2.50, 3.05, 3.20],
             [0.56, 0.55, 0.50, 0.48, 0.44, 0.50, 0.52, 0.50, 0.62, 0.58])
_nac_in = ([0.00, 0.30, 0.45, 1.60], [1.06, 1.08, 1.07, 0.98])
_nac_out = ([0.00, 0.20, 0.80, 1.60], [1.06, 1.17, 1.18, 1.02])


def hub(x):
    return np.interp(x, *_hub_pts)


def casing(x):
    # upstream of the splitter the "casing" of the colored region is the fan duct (nacelle inner wall)
    return np.where(x < 0.65, np.interp(x, *_nac_in), np.interp(x, *_case_pts))


def blade_rows():
    """Axial positions of blade rows (fan, 3 LPC, 9 HPC, 2 HPT, 5 LPT stages)."""
    return {"fan": [0.45], "lpc": list(np.linspace(0.78, 1.05, 3)), "hpc": list(np.linspace(1.22, 1.84, 9)),
            "hpt": [2.30, 2.44], "lpt": list(np.linspace(2.62, 2.95, 5))}


def draw_engine(ax):
    x = np.linspace(0, 3.2, 600)
    # nacelle and spinner
    xn = np.linspace(0, 1.6, 200)
    ax.fill_between(xn, np.interp(xn, *_nac_in), np.interp(xn, *_nac_out), color="0.72", lw=0, zorder=3)
    xs = np.linspace(0, 0.65, 100)
    ax.fill_between(xs, 0, hub(xs), color="0.55", lw=0, zorder=3)
    # core casing (splitter -> nozzle) as a thick wall
    xc = np.linspace(0.65, 3.2, 300)
    ax.fill_between(xc, np.interp(xc, *_case_pts), np.interp(xc, *_case_pts) + 0.03, color="0.45", lw=0, zorder=3)
    ax.fill_between(x[x > 0.4], 0, hub(x[x > 0.4]), color="0.82", lw=0, zorder=2)  # shafts / hub
    ax.plot(x, hub(x), color=INK, lw=0.7, zorder=4)
    ax.plot(xc, np.interp(xc, *_case_pts), color=INK, lw=0.7, zorder=4)
    # bypass duct (not instrumented)
    xb = np.linspace(0.65, 1.6, 200)
    ax.fill_between(xb, np.interp(xb, *_case_pts) + 0.03, np.interp(xb, *_nac_in), color="#e8edf3", lw=0, zorder=1)
    ax.text(1.12, 0.80, "bypass duct", ha="center", va="center", fontsize=7.5, style="italic", color="0.35")
    # blade rows
    for name, xs_ in blade_rows().items():
        for xb_ in xs_:
            r0, r1 = hub(xb_), (np.interp(xb_, *_nac_in) if name == "fan" else casing(xb_))
            ax.plot([xb_, xb_], [r0, r1], color=INK, lw=1.4 if name == "fan" else 0.6, zorder=5)
    # hot section hatch
    xh = np.linspace(*HOT, 50)
    ax.fill_between(xh, hub(xh), casing(xh), facecolor="0.92", edgecolor="0.45", hatch="////", lw=0, zorder=4)
    ax.text(np.mean(HOT), 0.62, "combustor / HPT\n(not instrumented)", ha="center", va="bottom", fontsize=7,
            color="0.3")
    # meridional streamlines through the core (schematic)
    for f in (0.25, 0.5, 0.75):
        xx = np.linspace(0.3, 3.15, 300)
        rr = hub(xx) + f * (casing(xx) - hub(xx))
        ok = (xx < HOT[0]) | (xx > HOT[1])
        ax.plot(np.where(ok, xx, np.nan), np.where(ok, rr, np.nan), color="white", lw=0.5, alpha=0.7, zorder=4)
    # stations
    for st, xp in XS.items():
        ax.plot([xp, xp], [0.02, 1.25], color=INK, lw=0.5, ls=(0, (4, 2)), zorder=6)
        ax.text(xp, 1.27, st, ha="center", va="bottom", fontsize=8, fontweight="bold")
    ax.text(-0.02, 1.27, "Station", ha="right", va="bottom", fontsize=8)
    ax.plot([0, 3.25], [0, 0], color=INK, lw=0.6, ls=(0, (8, 3, 2, 3)))  # axis of symmetry
    ax.annotate("", xy=(0.28, 0.55), xytext=(0.02, 0.55), arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.8))
    ax.text(0.02, 0.60, "flow", fontsize=7.5)
    ax.set_xlim(-0.05, 3.25)
    ax.set_ylim(-0.03, 1.40)
    ax.set_aspect("equal")
    ax.set_xlabel("axial position $x$ [m] (schematic)")
    ax.set_ylabel("radius $r$ [m]")


def engine_health(cfg, out: Path, subset: str, unit: int, frames: int, fps: int, dpi: int) -> None:
    _, test_raw, rul_end = load_subset(ROOT / cfg["data"]["dir"], subset)
    test = add_test_rul(test_raw, rul_end, None)
    eng = test[test.unit == unit].sort_values("cycle").reset_index(drop=True)
    pred = RULPredictor(ROOT / "outputs" / "runs", subset, "lstm", "pytorch",
                        config=ROOT / "configs" / "default.yaml").predict(eng, mc_samples=30)
    cyc_p, mu, lo, hi = pred["cycle"], pred["mean"], pred["lower"], pred["upper"]
    cycles = eng.cycle.to_numpy()

    # Temperature rise above the engine's own first 30 cycles, 10-cycle moving average [degR]
    dT = {st: (eng[s].rolling(10, min_periods=1).mean() - eng[s].iloc[:30].mean()).to_numpy()
          for st, s in SENSOR.items()}
    vmax = np.ceil(max(np.max(v) for v in dT.values()) / 2) * 2
    levels = np.linspace(-vmax / 4, vmax, 21)
    cmap = plt.get_cmap("inferno").copy()

    x = np.linspace(0.30, 3.12, 360)
    r = np.linspace(0, 1.1, 160)
    Xg, Rg = np.meshgrid(x, r)
    core = (Rg >= hub(Xg)) & (Rg <= casing(Xg)) & ((Xg < HOT[0]) | (Xg > HOT[1]))
    core &= ~((Xg < 0.65) & (Rg > 0.55))  # upstream of the splitter only the core stream tube

    def field(i):
        v24, v30, v50 = dT["24"][i], dT["30"][i], dT["50"][i]
        f = np.interp(Xg, [XS["2"], XS["24"], XS["30"]], [0.0, v24, v30])  # T2 is constant in C-MAPSS
        f = np.where(Xg > HOT[1], v50, f)  # LPT / nozzle: T50
        return np.where(core, f, np.nan)

    fig = plt.figure(figsize=(9.6, 6.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1], hspace=0.38, wspace=0.26, left=0.07, right=0.87,
                          top=0.93, bottom=0.08)
    ax = fig.add_subplot(gs[0, :])
    axT, axR = fig.add_subplot(gs[1, 0]), fig.add_subplot(gs[1, 1])
    draw_engine(ax)
    norm = BoundaryNorm(levels, cmap.N, extend="both")
    state = {"cf": ax.contourf(Xg, Rg, field(0), levels=levels, cmap=cmap, norm=norm, extend="both", zorder=2.5),
             "cl": ax.contour(Xg, Rg, field(0), levels=levels[::2], colors="k", linewidths=0.3, zorder=2.6)}
    cax = fig.add_axes([0.885, 0.57, 0.013, 0.32])
    cb = fig.colorbar(state["cf"], cax=cax)
    cb.set_label(r"$\Delta T$ above healthy baseline [$^\circ$R]")
    cb.ax.tick_params(direction="in")
    title = ax.set_title("", loc="left")

    for st in SENSOR:
        axT.plot(cycles, dT[st], color=C_ST[st], lw=0.6, alpha=0.25)
    tr_lines = {st: axT.plot([], [], color=C_ST[st], lw=1.4, label=f"$T_{{{st}}}$")[0] for st in SENSOR}
    axT.set_xlim(cycles[0], cycles[-1])
    axT.set_ylim(min(-1, min(np.min(v) for v in dT.values())), vmax * 1.08)
    axT.set_xlabel("cycle")
    axT.set_ylabel(r"$\Delta T$ [$^\circ$R]")
    axT.set_title("(b) Measured station temperature rise", loc="left")
    axT.legend(loc="upper left", ncol=3)

    axR.plot(cycles, eng.rul, color=INK, lw=1.0, ls="--", label="true RUL")
    state["band"] = axR.fill_between([], [], [], color=C_PT, alpha=0.18, lw=0)
    (line,) = axR.plot([], [], color=C_PT, lw=1.4, label="LSTM prediction")
    axR.fill_between([], [], [], color=C_PT, alpha=0.18, lw=0, label="95% interval")
    (now,) = axR.plot([], [], "o", color=C_PT, ms=4)
    axR.set_xlim(cycles[0], cycles[-1] + 5)
    axR.set_ylim(0, 160)
    axR.set_xlabel("cycle")
    axR.set_ylabel("remaining useful life [cycles]")
    axR.set_title("(c) Remaining-useful-life estimate", loc="left")
    axR.legend(loc="upper right")
    txt = axR.text(0.03, 0.05, "", transform=axR.transAxes, fontsize=8,
                   bbox=dict(boxstyle="square,pad=0.3", fc="white", ec="0.3", lw=0.6))

    ts = np.linspace(cyc_p[0], cycles[-1], frames).astype(int)

    def update(k):
        t = ts[k]
        i = int(np.searchsorted(cycles, t))
        i = min(i, len(cycles) - 1)
        for key in ("cf", "cl"):
            state[key].remove()
        f = field(i)
        state["cf"] = ax.contourf(Xg, Rg, f, levels=levels, cmap=cmap, norm=norm, extend="both", zorder=2.5)
        state["cl"] = ax.contour(Xg, Rg, f, levels=levels[::2], colors="k", linewidths=0.3, zorder=2.6)
        title.set_text(f"(a) Core-flow temperature rise, {subset} test engine {unit}, cycle {t}")
        for st, ln in tr_lines.items():
            ln.set_data(cycles[: i + 1], dT[st][: i + 1])
        j = int(np.searchsorted(cyc_p, t, side="right"))
        if j > 0:
            line.set_data(cyc_p[:j], mu[:j])
            now.set_data([cyc_p[j - 1]], [mu[j - 1]])
            state["band"].remove()
            state["band"] = axR.fill_between(cyc_p[:j], lo[:j], hi[:j], color=C_PT, alpha=0.18, lw=0)
            true_now = float(eng.rul[eng.cycle == cyc_p[j - 1]].iloc[0])
            txt.set_text(f"predicted {mu[j - 1]:.0f} [{lo[j - 1]:.0f}, {hi[j - 1]:.0f}]   true {true_now:.0f}")
        return ()

    anim = FuncAnimation(fig, update, frames=frames, blit=False)
    path = out / "engine_health.gif"
    anim.save(path, writer=PillowWriter(fps=fps), dpi=dpi)
    plt.close(fig)
    print("wrote", path, f"{path.stat().st_size / 1e6:.2f} MB")


def fleet_health(cfg, out: Path, subset: str, frames: int, fps: int, dpi: int) -> None:
    _, test_raw, rul_end = load_subset(ROOT / cfg["data"]["dir"], subset)
    test = add_test_rul(test_raw, rul_end, None)
    pred = RULPredictor(ROOT / "outputs" / "runs", subset, "lstm", "pytorch", config=ROOT / "configs" / "default.yaml")
    units = test.groupby("unit")["cycle"].max().sort_values().index.to_numpy()
    max_c = int(test.cycle.max())
    Hm = np.full((len(units), max_c + 1), np.nan)
    for row, u in enumerate(units):
        p = pred.predict(test[test.unit == u], mc_samples=1)
        Hm[row, p["cycle"]] = np.clip(p["mean"] / cfg["data"]["max_rul"], 0, 1)

    levels = np.linspace(0, 1, 11)
    cmap = plt.get_cmap("RdYlGn")
    norm = BoundaryNorm(levels, cmap.N)
    fig, ax = plt.subplots(figsize=(8.4, 3.6))
    fig.subplots_adjust(left=0.08, right=0.9, bottom=0.15, top=0.88)
    show = np.full_like(Hm, np.nan)
    im = ax.pcolormesh(np.arange(max_c + 2), np.arange(len(units) + 1), show, cmap=cmap, norm=norm)
    cax = fig.add_axes([0.915, 0.15, 0.015, 0.73])
    cb = fig.colorbar(im, cax=cax, ticks=levels[::2])
    cb.set_label("health index $\\hat{h}$ = RUL / 125 [–]")
    cb.ax.tick_params(direction="in")
    ax.set_xlim(0, max_c + 1)
    ax.set_ylim(0, len(units))
    ax.set_xlabel("cycle")
    ax.set_ylabel("test engine (sorted by observed length)")
    title = ax.set_title("", loc="left")
    ts = np.linspace(30, max_c, frames).astype(int)

    def update(k):
        t = ts[k]
        show[:, : t + 1] = Hm[:, : t + 1]
        im.set_array(show.ravel())
        title.set_text(f"{subset} fleet: predicted health index of all {len(units)} test engines, cycle {t}")
        return (im,)

    anim = FuncAnimation(fig, update, frames=frames, blit=False)
    path = out / "fleet_health.gif"
    anim.save(path, writer=PillowWriter(fps=fps), dpi=dpi)
    plt.close(fig)
    print("wrote", path, f"{path.stat().st_size / 1e6:.2f} MB")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--subset", default="FD001")
    p.add_argument("--unit", type=int, default=49, help="test engine for engine_health.gif")
    p.add_argument("--frames", type=int, default=50)
    p.add_argument("--fps", type=int, default=8)
    p.add_argument("--dpi", type=int, default=85)
    p.add_argument("--only", choices=["engine", "fleet"], default=None)
    a = p.parse_args()
    cfg = load_config(ROOT / "configs" / "default.yaml")
    out = ROOT / "reports" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    if a.only in (None, "engine"):
        engine_health(cfg, out, a.subset, a.unit, a.frames, a.fps, a.dpi)
    if a.only in (None, "fleet"):
        fleet_health(cfg, out, a.subset, a.frames, a.fps, a.dpi)


if __name__ == "__main__":
    main()
