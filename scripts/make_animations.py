"""Animated README figures (GIF), built from measured C-MAPSS data and model predictions.

    python scripts/make_animations.py [--only engine|fleet] [--frames 60] [--fps 10]

1. engine_health.gif: turbofan cross-section whose core gas path is coloured by the drift of the measured
   station temperatures (T24 LPC exit, T30 HPC exit, T50 LPT exit) from the engine's own healthy baseline,
   next to the live RUL prediction with its 95% band. Values between stations are interpolated along the
   axis; the combustor / HPT is not instrumented. The moving particles only illustrate the flow direction.
2. fleet_health.gif: grid of the test engines, each showing its predicted RUL and maintenance status,
   with the number of engines in each status over time.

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
from matplotlib.collections import LineCollection  # noqa: E402
from matplotlib.colors import Normalize  # noqa: E402
from matplotlib.patches import PathPatch, Polygon  # noqa: E402
from matplotlib.path import Path as MPath  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rul.data import add_test_rul, load_subset  # noqa: E402
from rul.inference import RULPredictor  # noqa: E402
from rul.runner import load_config  # noqa: E402

# ---- theme -------------------------------------------------------------------------------------------
BG, PANEL = "#ffffff", "#ffffff"
TEXT, MUTED, GRID = "#1f2328", "#57606a", "#d0d7de"
METAL, METAL_EDGE, HUB_FILL = "#c8ced6", "#3d444d", "#e6e9ed"
BYPASS_FILL = "#e8f1fb"
COLD = "#1f6feb"
CYAN = "#0969da"
STATUS = {"HEALTHY": "#2da44e", "MONITOR": "#e8b72e", "PLAN MAINTENANCE": "#cf222e"}
STATUS_INK = {"HEALTHY": "white", "MONITOR": "#3b2e00", "PLAN MAINTENANCE": "white"}
HEAT = plt.get_cmap("turbo")

plt.rcParams.update({
    "font.family": ["Helvetica Neue", "Arial"], "font.size": 9.5, "text.color": TEXT, "axes.labelcolor": TEXT,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": GRID, "figure.facecolor": BG,
    "savefig.facecolor": BG, "axes.facecolor": BG,
})

# ---- engine geometry (schematic, axial position x in [0, 9.6], symmetric about r = 0) -----------------
XC = [0.0, 0.2, 0.7, 1.2, 1.6, 3.0, 5.0, 5.3, 7.3, 7.6, 9.6]
HUB = [0.0, 0.0, 0.38, 0.55, 0.55, 0.75, 0.75, 0.6, 0.6, 0.7, 0.55]
TIP = [1.5, 1.5, 1.52, 1.54, 1.55, 1.25, 0.95, 1.15, 1.15, 1.0, 1.35]
SPLIT, NOZZLE, NAC_END = 1.6, 9.6, 5.6
COWL = 0.12  # core casing thickness

# instrumented stations: (label, axial position, sensor column or None for constant T2)
STATIONS = [("T2", SPLIT, None), ("T24", 2.9, "s2"), ("T30", 5.1, "s3"), ("T50", 9.4, "s4")]
ROWS = [1.95, 2.25, 2.55] + list(np.linspace(3.15, 4.9, 9)) + [7.45, 7.62] + list(np.linspace(7.9, 9.3, 5))


def hub(x):
    return np.interp(x, XC, HUB)


def tip(x):
    return np.interp(x, XC, TIP)


def nac_in(x):
    return np.interp(x, [0, 1.0, 1.6, NAC_END], [2.35, 2.45, 2.45, 2.05])


def nac_out(x):
    return np.interp(x, [0, 0.6, 3.0, NAC_END], [2.55, 2.85, 2.85, 2.15])


def band_path(x, lo, hi) -> MPath:
    """Compound path of the band lo < |r| < hi in both half-planes."""
    verts, codes = [], []
    for s in (1, -1):
        pts = np.r_[np.c_[x, s * lo], np.c_[x[::-1], s * hi[::-1]], [[x[0], s * lo[0]]]]
        verts.append(pts)
        codes.append([MPath.MOVETO] + [MPath.LINETO] * (len(pts) - 2) + [MPath.CLOSEPOLY])
    return MPath(np.concatenate(verts), np.concatenate(codes))


def draw_engine(ax) -> MPath:
    xc = np.linspace(SPLIT, NOZZLE, 300)
    xi = np.linspace(0, SPLIT, 60)
    xn = np.linspace(0, NAC_END, 200)
    xb = np.linspace(SPLIT, NAC_END, 200)
    xa = np.r_[xi, xc[1:]]
    core = band_path(xa, hub(xa), tip(xa))
    xab = np.r_[xi, xb[1:]]
    bypass = band_path(xab, np.r_[tip(xi), tip(xb[1:]) + COWL], nac_in(xab))
    ax.add_patch(PathPatch(bypass, facecolor=BYPASS_FILL, edgecolor="none", zorder=1))
    for s in (1, -1):
        # nacelle and core casing
        ax.add_patch(Polygon(np.r_[np.c_[xn, s * nac_in(xn)], np.c_[xn[::-1], s * nac_out(xn[::-1])]],
                             closed=True, facecolor=METAL, edgecolor=METAL_EDGE, lw=0.8, zorder=4))
        ax.add_patch(Polygon(np.r_[np.c_[xc, s * tip(xc)], np.c_[xc[::-1], s * (tip(xc[::-1]) + COWL)]],
                             closed=True, facecolor=METAL, edgecolor=METAL_EDGE, lw=0.8, zorder=4))
        # hub / spinner and tail cone
        xh = np.r_[xa, [10.3]]
        rh = np.r_[hub(xa), 0.0]
        ax.fill_between(xh, 0, s * rh, color=HUB_FILL, lw=0, zorder=4)
        ax.plot(xh, s * rh, color=METAL_EDGE, lw=0.8, zorder=4)
        # fan blade
        r0, r1 = 0.55, nac_in(1.25) - 0.03
        ax.add_patch(Polygon([[1.15, s * r0], [1.38, s * r0], [1.32, s * r1], [1.2, s * r1]],
                             closed=True, facecolor="#8c959f", edgecolor="none", alpha=0.9, zorder=4))
        # compressor / turbine blade rows
        for xr in ROWS:
            ax.plot([xr, xr], [s * hub(xr), s * tip(xr)], color="white", lw=0.7, alpha=0.28, zorder=3)
    # combustor / HPT, not instrumented
    xcb = np.linspace(5.3, 7.3, 50)
    ax.add_patch(PathPatch(band_path(xcb, hub(xcb), tip(xcb)), facecolor="none", edgecolor="white",
                           hatch="////", lw=0, alpha=0.45, zorder=3))
    ax.text(6.3, 0, "combustor / HPT\nnot instrumented", ha="center", va="center", fontsize=7.5, color=MUTED,
            zorder=5)
    return core


def stream_y(x, frac, side, lower, upper):
    return side * (lower(x) + frac * (upper(x) - lower(x)))


def core_lower(x):
    return np.where(x <= NOZZLE, hub(x), 0.55 * np.exp(-(x - NOZZLE) * 2))


def core_upper(x):
    return np.where(x <= NOZZLE, tip(x), 1.35 + 0.35 * (x - NOZZLE))


def byp_lower(x):
    return np.where(x < SPLIT, tip(x), tip(x) + COWL)


def byp_upper(x):
    return np.where(x <= NAC_END, nac_in(x), 2.05 + 0.1 * (x - NAC_END))


def core_speed(x):
    """Illustrative axial speed, faster where the annulus is narrower."""
    return np.clip(0.11 / np.sqrt(np.maximum(core_upper(x) - core_lower(x), 0.05)), 0.07, 0.28)


def trails(x, f, s, lower, upper, length):
    pts = [np.c_[x - length * k / 3, stream_y(x - length * k / 3, f, s, lower, upper)] for k in range(4)]
    return np.stack(pts, axis=1)


def engine_health(cfg, out: Path, subset: str, unit: int, frames: int, fps: int, dpi: int) -> None:
    _, test_raw, rul_end = load_subset(ROOT / cfg["data"]["dir"], subset)
    test = add_test_rul(test_raw, rul_end, None)
    eng = test[test.unit == unit].sort_values("cycle").reset_index(drop=True)
    pred = RULPredictor(ROOT / "outputs" / "runs", subset, "lstm", "pytorch",
                        config=ROOT / "configs" / "default.yaml").predict(eng, mc_samples=30)
    cyc_p, mu, lo, hi = pred["cycle"], pred["mean"], pred["lower"], pred["upper"]

    # drift of each station temperature from the first 30 cycles, in early-life std units, 10-cycle average
    xs_st = np.array([p for _, p, _ in STATIONS])
    drift = []
    for _, _, s in STATIONS:
        if s is None:
            drift.append(np.zeros(len(eng)))
            continue
        v = eng[s].rolling(10, min_periods=1).mean().to_numpy()
        base, sd = eng[s].iloc[:30].mean(), eng[s].iloc[:30].std()
        drift.append((v - base) / sd if sd > 1e-9 else np.zeros_like(v))
    drift = np.array(drift)  # (stations, cycles)
    norm = Normalize(-1, 6)

    fig = plt.figure(figsize=(11.5, 4.8))
    ax = fig.add_axes([0.005, 0.13, 0.6, 0.69])
    ar = fig.add_axes([0.665, 0.15, 0.315, 0.56])

    core = draw_engine(ax)
    xg = np.linspace(0, NOZZLE, 400)
    img = ax.imshow(np.zeros((2, xg.size)), cmap=HEAT, norm=norm, extent=[0, NOZZLE, -1.7, 1.7], aspect="auto",
                    interpolation="bilinear", zorder=2)
    img.set_clip_path(PathPatch(core, transform=ax.transData))
    # exhaust plume coloured by T50 drift, fading downstream
    xp = np.linspace(NOZZLE, 11.2, 120)
    fade = 0.75 * np.exp(-(xp - NOZZLE) / 0.7)
    plume = ax.imshow(np.zeros((2, xp.size, 4)), extent=[NOZZLE, 11.2, -2, 2], aspect="auto",
                      interpolation="bilinear", zorder=2)
    plume.set_clip_path(PathPatch(band_path(xp, np.zeros_like(xp), 1.35 + 0.35 * (xp - NOZZLE)),
                                  transform=ax.transData))

    for name, px, _ in STATIONS:
        top = nac_out(px) if px < NAC_END else tip(px) + COWL
        ax.plot([px, px], [top + 0.08, top + 0.28], color=TEXT, lw=0.8, zorder=6)
        ax.text(px, top + 0.33, name, ha="center", va="bottom", fontsize=9, color=TEXT)
    ax.annotate("", xy=(0.95, 0), xytext=(-0.35, 0), arrowprops=dict(arrowstyle="-|>", color=COLD, lw=1.2),
                zorder=6)
    ax.set_xlim(-0.4, 11.2)
    ax.set_ylim(-3.0, 3.35)
    ax.set_aspect("equal")
    ax.axis("off")

    # flow particles with trails (illustrative only)
    rng = np.random.default_rng(1)
    nc, nb = 140, 70
    cx, cf, cs = rng.uniform(0, 10.8, nc), rng.uniform(0.1, 0.9, nc), rng.choice([-1, 1], nc)
    bx, bf, bs = rng.uniform(0, 6.6, nb), rng.uniform(0.15, 0.85, nb), rng.choice([-1, 1], nb)
    core_lines = LineCollection([], colors="white", linewidths=1.0, alpha=0.8, zorder=3, capstyle="round")
    byp_lines = LineCollection([], colors=COLD, linewidths=1.0, alpha=0.6, zorder=3, capstyle="round")
    ax.add_collection(core_lines)
    ax.add_collection(byp_lines)

    cax = fig.add_axes([0.13, 0.085, 0.34, 0.025])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=HEAT), cax=cax, orientation="horizontal",
                      extend="max")
    cb.outline.set_edgecolor(GRID)
    cb.ax.tick_params(labelsize=8, color=MUTED, length=2)
    cb.set_label("core temperature drift from healthy baseline  [σ of early-life readings]", fontsize=8,
                 color=MUTED)

    fig.text(0.015, 0.935, "Turbofan engine prognostics", fontsize=15, fontweight="medium", color=TEXT)
    sub = fig.text(0.015, 0.88, "", fontsize=9.5, color=MUTED)

    # RUL panel
    ar.set_facecolor(PANEL)
    for sp in ar.spines.values():
        sp.set_color(GRID)
    ar.grid(color="#eaeef2", lw=0.7)
    ar.plot(eng.cycle, eng.rul, color=TEXT, lw=1.1, ls=(0, (4, 3)), label="true RUL")
    band = [ar.fill_between([], [], [], color=CYAN, alpha=0.15, lw=0)]
    (line,) = ar.plot([], [], color=CYAN, lw=1.6, label="LSTM prediction (95% band)")
    (now,) = ar.plot([], [], "o", color=CYAN, ms=5, markeredgecolor="white", markeredgewidth=0.8)
    ar.set_xlim(eng.cycle.iloc[0], eng.cycle.iloc[-1] + 5)
    ar.set_ylim(0, 165)
    ar.set_xlabel("operating cycle")
    ar.set_ylabel("remaining useful life [cycles]")
    leg = ar.legend(frameon=False, loc="lower left", fontsize=8)
    for t in leg.get_texts():
        t.set_color(MUTED)
    big = fig.text(0.665, 0.83, "", fontsize=16, color=TEXT)
    small = fig.text(0.665, 0.77, "", fontsize=8.5, color=MUTED)
    badge = fig.text(0.98, 0.845, "", fontsize=8.5, fontweight="medium", color="white", ha="right",
                     bbox=dict(boxstyle="square,pad=0.4", fc=STATUS["HEALTHY"], ec="none"))

    ts = np.linspace(cyc_p[0], eng.cycle.iloc[-1], frames).astype(int)
    cycles = eng.cycle.to_numpy()

    def update(k):
        t = ts[k]
        i = min(int(np.searchsorted(cycles, t)), len(eng) - 1)
        vals = drift[:, i]
        row = np.interp(xg, xs_st, vals)
        img.set_data(np.vstack([row, row]))
        rgba = HEAT(norm(np.full(xp.size, vals[-1])))
        rgba[:, 3] = fade
        plume.set_data(np.stack([rgba, rgba]))

        cx[:] = cx + core_speed(cx)
        cx[cx > 10.8] -= 10.8
        bx[:] = bx + 0.16
        bx[bx > 6.6] -= 6.6
        core_lines.set_segments(trails(cx, cf, cs, core_lower, core_upper, 2.2 * core_speed(cx)))
        byp_lines.set_segments(trails(bx, bf, bs, byp_lower, byp_upper, 0.35))

        sub.set_text(f"NASA C-MAPSS {subset}  ·  test engine {unit}  ·  cycle {t}  ·  "
                     "sensor-driven health map and live remaining-life estimate")
        j = int(np.searchsorted(cyc_p, t, side="right"))
        if j > 0:
            line.set_data(cyc_p[:j], mu[:j])
            now.set_data([cyc_p[j - 1]], [mu[j - 1]])
            band[0].remove()
            band[0] = ar.fill_between(cyc_p[:j], lo[:j], hi[:j], color=CYAN, alpha=0.15, lw=0)
            true_now = float(eng.rul[eng.cycle == cyc_p[j - 1]].iloc[0])
            big.set_text(f"Predicted RUL: {mu[j - 1]:.0f} cycles")
            small.set_text(f"95% interval {lo[j - 1]:.0f}–{hi[j - 1]:.0f}   ·   true {true_now:.0f}")
            state = "HEALTHY" if lo[j - 1] > 60 else "MONITOR" if lo[j - 1] > 25 else "PLAN MAINTENANCE"
            badge.set_text(state)
            badge.get_bbox_patch().set_facecolor(STATUS[state])
            badge.set_color(STATUS_INK[state])

    anim = FuncAnimation(fig, update, frames=frames, blit=False)
    path = out / "engine_health.gif"
    anim.save(path, writer=PillowWriter(fps=fps), dpi=dpi)
    plt.close(fig)
    print("wrote", path, f"{path.stat().st_size / 1e6:.2f} MB")


def fleet_health(cfg, out: Path, subset: str, frames: int, fps: int, dpi: int) -> None:
    """10 x 10 grid of test engines, each tile showing its predicted RUL and maintenance status."""
    _, test_raw, rul_end = load_subset(ROOT / cfg["data"]["dir"], subset)
    test = add_test_rul(test_raw, rul_end, None)
    pred = RULPredictor(ROOT / "outputs" / "runs", subset, "lstm", "pytorch", config=ROOT / "configs" / "default.yaml")
    units = np.sort(test.unit.unique())[:100]
    max_c = int(test[test.unit.isin(units)].cycle.max())
    R = np.full((len(units), max_c + 1), np.nan)  # predicted RUL per engine and cycle (NaN = no data)
    for r, u in enumerate(units):
        p = pred.predict(test[test.unit == u], mc_samples=1)
        R[r, p["cycle"]] = p["mean"]
    first = int(np.nanargmax(np.isfinite(R).any(axis=0)))

    names = ["HEALTHY", "MONITOR", "PLAN MAINTENANCE"]
    labels = ["Healthy  (RUL > 60)", "Monitor  (25–60)", "Plan maintenance  (< 25)", "Record ended"]
    colors = [STATUS[n] for n in names] + ["#d0d7de"]

    def status(v):
        s = np.full(v.shape, 3)
        ok = np.isfinite(v)
        s[ok & (v > 60)] = 0
        s[ok & (v <= 60) & (v >= 25)] = 1
        s[ok & (v < 25)] = 2
        return s

    S = np.stack([status(R[:, c]) for c in range(max_c + 1)], axis=1)
    counts = np.stack([(S == k).sum(axis=0) for k in range(4)])  # (4, cycles)

    fig = plt.figure(figsize=(11.5, 5.0))
    ax = fig.add_axes([0.015, 0.06, 0.42, 0.74])
    ac = fig.add_axes([0.52, 0.22, 0.45, 0.54])
    fig.text(0.015, 0.93, f"Fleet monitoring: {len(units)} {subset} test engines", fontsize=15,
             fontweight="medium")
    fig.text(0.015, 0.875, "Each square is one engine and shows its predicted remaining life in cycles. "
             "Grey means the engine's data record has ended.", fontsize=9.5, color=MUTED)

    n = int(np.ceil(np.sqrt(len(units))))
    tiles, texts = [], []
    for r in range(len(units)):
        i, j = divmod(r, n)
        rect = plt.Rectangle((j + 0.05, n - 1 - i + 0.05), 0.9, 0.9, fc=colors[3], ec="none")
        ax.add_patch(rect)
        tiles.append(rect)
        texts.append(ax.text(j + 0.5, n - 1 - i + 0.5, "", ha="center", va="center", fontsize=7.5))
    ax.set_xlim(0, n)
    ax.set_ylim(0, n)
    ax.set_aspect("equal")
    ax.axis("off")

    xs = np.arange(first, max_c + 1)
    for sp in ["top", "right"]:
        ac.spines[sp].set_visible(False)
    ac.spines[["left", "bottom"]].set_color(GRID)
    ac.grid(axis="y", color="#eaeef2", lw=0.7)
    ac.set_xlim(first, max_c)
    ac.set_ylim(0, len(units))
    ac.set_xlabel("operating cycle")
    ac.set_ylabel("number of engines")
    title = ac.set_title("", loc="left", fontsize=10.5, color=TEXT)
    handles = [plt.Rectangle((0, 0), 1, 1, fc=c) for c in colors]
    ac.legend(handles, labels, frameon=False, fontsize=8, loc="upper left",
              bbox_to_anchor=(0.0, -0.17), ncol=4, handlelength=1, columnspacing=0.9)
    stack = [None]
    ts = np.linspace(first, max_c, frames).astype(int)

    def update(k):
        t = ts[k]
        for r in range(len(units)):
            s, v = S[r, t], R[r, t]
            tiles[r].set_facecolor(colors[s])
            texts[r].set_text("" if s == 3 else f"{v:.0f}")
            texts[r].set_color("white" if s == 3 else STATUS_INK[names[s]])
        if stack[0] is not None:
            for c in stack[0]:
                c.remove()
        m = xs <= t
        stack[0] = ac.stackplot(xs[m], counts[:, first:t + 1], colors=colors, lw=0)
        title.set_text(f"Engines in each status over time   (cycle {t})")

    anim = FuncAnimation(fig, update, frames=frames, blit=False)
    path = out / "fleet_health.gif"
    anim.save(path, writer=PillowWriter(fps=fps), dpi=dpi)
    plt.close(fig)
    print("wrote", path, f"{path.stat().st_size / 1e6:.2f} MB")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--subset", default="FD001")
    p.add_argument("--unit", type=int, default=49, help="test engine for engine_health.gif")
    p.add_argument("--frames", type=int, default=60)
    p.add_argument("--fps", type=int, default=10)
    p.add_argument("--dpi", type=int, default=85)
    p.add_argument("--only", choices=["engine", "fleet"])
    a = p.parse_args()
    cfg = load_config(ROOT / "configs" / "default.yaml")
    out = ROOT / "reports" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    if a.only != "fleet":
        engine_health(cfg, out, a.subset, a.unit, a.frames, a.fps, a.dpi)
    if a.only != "engine":
        fleet_health(cfg, out, a.subset, a.frames, a.fps, a.dpi)


if __name__ == "__main__":
    main()
