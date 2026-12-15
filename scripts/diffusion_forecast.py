"""Phase 3: RUL distributions from a conditional diffusion model of future sensor trajectories.

    python scripts/diffusion_forecast.py --subsets FD001 FD003

1. Train a denoiser (both frameworks) on (past 30 cycles -> next 20 cycles) pairs of the training engines.
2. For each test engine, roll out ``n_samples`` futures autoregressively up to ``max_cycles`` cycles.
3. Failure = first simulated cycle where the (10-cycle smoothed) PCA health index falls to the level
   real training engines show at failure. No RUL labels are used by the forecaster or the threshold.
4. A one-parameter-pair linear correction (true RUL ~ a + b * median simulated RUL), fitted on held-out
   calibration engines truncated at random points, gives the "calibrated" variant.

Metrics on the official test engines: RMSE of the median (capped at 125, and uncapped vs. raw truth),
coverage / width of the 5-95% interval, and CRPS.

Outputs: reports/diffusion.csv/.md, outputs/phase3/<subset>_<framework>_samples.npz
"""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path

import numpy as np
import pandas as pd

from rul import diffusion as df
from rul.data import prepare
from rul.metrics import rmse
from rul.runner import FRAMEWORKS, load_config

MODULES = {"pytorch": "rul.diffusion_torch", "tensorflow": "rul.diffusion_tf"}


def pca_rows(X_train: np.ndarray, y_train: np.ndarray):
    """PCA health index on single sensor rows (oriented to decrease towards failure)."""
    last = X_train[:, -1]
    mean = last.mean(0)
    pc = np.linalg.svd(last - mean, full_matrices=False)[2][0]
    if np.corrcoef((last - mean) @ pc, y_train)[0, 1] < 0:
        pc = -pc
    return lambda rows: (rows - mean) @ pc


def smooth(h: np.ndarray, k: int = 10) -> np.ndarray:
    """Trailing moving average along the last axis."""
    c = np.cumsum(np.pad(h, [(0, 0)] * (h.ndim - 1) + [(k, 0)], mode="edge"), axis=-1)
    return (c[..., k:] - c[..., :-k]) / k


def failure_level(hi, X, unit) -> float:
    """Median smoothed HI at the last cycle of each run-to-failure engine."""
    vals = [smooth(hi(X[unit == u][:, -1])[None])[0, -1] for u in np.unique(unit)]
    return float(np.median(vals))


def rul_samples(traj: np.ndarray, context: np.ndarray, hi, level: float, k: int = 10) -> np.ndarray:
    """traj (B, S, C, F), context (B, W, F) -> first crossing time (B, S); C if never crossed."""
    B, S, C, _ = traj.shape
    ctx = np.repeat(context[:, None, -k:], S, 1)  # previous k observed rows for the moving average
    h = hi(np.concatenate([ctx, traj], 2))  # (B, S, k + C)
    hs = smooth(h, k)[..., k:]  # aligned with generated cycles
    below = hs <= level
    first = np.where(below.any(-1), below.argmax(-1) + 1, C)
    return first.astype(float)


def simulate(ctx, eps, d, ab, rng, hi, level):
    """Roll out futures for every context window and turn them into RUL samples."""
    tr = df.rollout(eps, ctx, d["n_samples"], d["max_cycles"], d["horizon"], ab, d["emb_dim"], d["sample_steps"], rng)
    return rul_samples(tr, ctx, hi, level), tr


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subsets", nargs="+", default=["FD001", "FD003"])
    ap.add_argument("--frameworks", nargs="+", default=list(FRAMEWORKS), choices=FRAMEWORKS)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--out", default="outputs/phase3")
    ap.add_argument("--reports", default="reports")
    a = ap.parse_args()

    cfg = load_config(a.config)
    d, seed, cap = cfg["diffusion"], cfg["train"]["seed"], cfg["data"]["max_rul"]
    W, H = cfg["data"]["window"], d["horizon"]
    ab = df.cosine_alpha_bar(d["T"])
    Path(a.out).mkdir(parents=True, exist_ok=True)
    rows = []
    for subset in a.subsets:
        data = prepare(subset, cfg, cal_fraction=cfg["conformal"]["cal_fraction"])
        past, fut = df.make_pairs(data.X_train, data.u_train, H)
        hi = pca_rows(data.X_train, data.y_train)
        level = failure_level(hi, data.X_train, data.u_train)
        # calibration contexts: 3 random truncation points per held-out engine (true RUL 5..150)
        rng0 = np.random.default_rng(seed)
        cal_idx = np.concatenate([rng0.choice(np.flatnonzero((data.cal.unit == u) & (data.cal.y_raw >= 5)
                                                             & (data.cal.y_raw <= 150)), 3, replace=False)
                                  for u in np.unique(data.cal.unit)])
        for fw in a.frameworks:
            mod = importlib.import_module(MODULES[fw])
            path = Path(a.out) / f"{subset}_{fw}_denoiser{mod.EXT}"
            extra = () if fw == "pytorch" else (W, H)
            weights = Path(str(path).replace(".keras", ".weights.h5")) if fw == "tensorflow" else path
            if weights.exists():
                model = mod.load(path, past.shape[-1], cfg, *extra)
            else:
                model, info = mod.fit(past, fut, cfg, seed, verbose=False)
                mod.save(model, path)
                print(f"{fw} {subset}: denoiser trained in {info['train_time_s']:.0f}s "
                      f"(final loss {info['loss'][-1]:.4f})", flush=True)
            eps = mod.eps_fn(model)
            rng = np.random.default_rng(seed)
            sim = (eps, d, ab, rng, hi, level)
            s_cal, _ = simulate(data.cal.X[cal_idx], *sim)
            b, a0 = np.polyfit(np.median(s_cal, 1), data.cal.y_raw[cal_idx], 1)
            s_test, traj = simulate(data.X_test, *sim)
            s_corr = np.maximum(a0 + b * s_test, 0)

            for name, s in [("Diffusion (raw)", s_test), ("Diffusion (calibrated)", s_corr)]:
                med = np.median(s, 1)
                lo, hi_q = np.percentile(s, 5, 1), np.percentile(s, 95, 1)
                sc = np.minimum(s, cap)
                rows.append({"framework": fw, "subset": subset, "method": name,
                             "rmse": rmse(data.y_test, np.minimum(med, cap)),
                             "rmse_uncapped": rmse(data.y_test_raw, med),
                             "coverage_90": float(np.mean((data.y_test_raw >= lo) & (data.y_test_raw <= hi_q))),
                             "width_90": float(np.mean(hi_q - lo)),
                             "crps": float(np.mean(df.crps_samples(data.y_test, sc)))})
            print(f"{fw} {subset}: " + "  ".join(f"{r['method']}: rmse={r['rmse']:.1f} cov={r['coverage_90']:.2f} "
                                                 f"crps={r['crps']:.1f}" for r in rows[-2:]), flush=True)
            keep = np.argsort(-data.test_df.groupby("unit")["cycle"].max().to_numpy())[:3]
            np.savez_compressed(Path(a.out) / f"{subset}_{fw}_samples.npz", rul_samples=s_corr, raw=s_test,
                                y=data.y_test_raw, units=data.test_units, traj=traj[keep].astype(np.float16),
                                keep=keep, level=level, calib=np.array([a0, b]))

    out = Path(a.reports)
    out.mkdir(exist_ok=True)
    res = pd.DataFrame(rows)
    res.to_csv(out / "diffusion.csv", index=False, float_format="%.4f")
    lines = ["# Diffusion forecaster: simulated RUL distributions", "",
             "RMSE of the median simulated RUL (capped at 125 like the other models, and uncapped vs. raw truth); "
             "coverage/width of the 5-95% simulated interval vs raw truth; CRPS (capped).", "",
             "| Framework | Subset | Method | RMSE | RMSE uncapped | 90% coverage | Width | CRPS |",
             "|---|---|---|---:|---:|---:|---:|---:|"]
    lines += [f"| {r.framework} | {r.subset} | {r.method} | {r.rmse:.2f} | {r.rmse_uncapped:.2f} | "
              f"{r.coverage_90:.2f} | {r.width_90:.1f} | {r.crps:.2f} |" for _, r in res.iterrows()]
    (out / "diffusion.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
