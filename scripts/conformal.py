"""Phase 1a: conformal prediction intervals, in-distribution and under fleet shift.

    python scripts/conformal.py

For every subset (source fleet) and both frameworks, an LSTM point model (+ MC-dropout scale) and an
LSTM quantile model are trained on 64% / validated on 16% / calibrated on 20% of the training engines.
Intervals (target 90%) are evaluated on:
  * the same subset's official test engines (in-distribution), and
  * a *different* fleet: FD001 -> FD003 and FD002 -> FD004 (a second fault mode appears).

Methods: Gaussian MC-dropout (no calibration), split conformal (absolute), normalized conformal,
conformalized quantile regression (CQR), weighted CQR (covariate-shift correction from unlabelled
target inputs), and CQR re-calibrated with k labelled engines of the new fleet.

Outputs: reports/conformal.csv, reports/conformal.md, reports/conformal_recal.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from rul import conformal as cp
from rul.data import prepare, shifted_test, target_engines
from rul.runner import FRAMEWORKS, fit_or_load, get_backend, load_config

SHIFTS = {"FD001": "FD003", "FD002": "FD004"}


def predictor(be, point, quant, T: int, seed: int):
    def run(X):
        mc = be.predict_mc(point, X, T, seed=seed)
        q = np.sort(be.predict(quant, X), axis=1)  # sort guards against quantile crossing
        return mc.mean(0), mc.std(0), q

    return run


def evaluate(y, mu, sd, q, cal, alpha, w=None) -> list[dict]:
    """All interval methods for one (calibration, target) pair."""
    yc, (mu_c, sd_c, q_c) = cal
    z = 1.6448536269514722  # 90% two-sided Gaussian
    rows = [("Gaussian MC-dropout (uncalibrated)", mu - z * sd, mu + z * sd)]
    for kind, name, pred_t, pred_c in [("absolute", "Split conformal", mu, mu_c),
                                       ("normalized", "Normalized conformal", mu, mu_c),
                                       ("cqr", "CQR", q, q_c)]:
        qa = cp.conformal_quantile(cp.scores(kind, yc, pred_c, sd_c), alpha)
        rows.append((name, *cp.interval(kind, pred_t, qa, sd)))
    if w is not None:
        qw = cp.weighted_quantile(cp.scores("cqr", yc, q_c), w[0], w[1], alpha)
        rows.append(("Weighted CQR (shift-corrected)", *cp.interval("cqr", q, qw)))
    return [{"method": n, **cp.coverage_width(y, lo, hi)} for n, lo, hi in rows]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--subsets", nargs="+", default=["FD001", "FD002", "FD003", "FD004"])
    p.add_argument("--frameworks", nargs="+", default=list(FRAMEWORKS), choices=FRAMEWORKS)
    p.add_argument("--model", default="lstm")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--out", default="outputs/phase1")
    p.add_argument("--reports", default="reports")
    a = p.parse_args()

    cfg = load_config(a.config)
    c = cfg["conformal"]
    alpha, seed = c["alpha"], cfg["train"]["seed"]
    rows, recal_rows = [], []
    rng = np.random.default_rng(seed)

    for fw in a.frameworks:
        be = get_backend(fw)
        for src in a.subsets:
            data = prepare(src, cfg, cal_fraction=c["cal_fraction"])
            base = Path(a.out) / src
            point = fit_or_load(data, fw, a.model, cfg, seed, base / f"{fw}_{a.model}_point")
            quant = fit_or_load(data, fw, a.model, cfg, seed, base / f"{fw}_{a.model}_quantile",
                                quantiles=c["quantiles"])
            run = predictor(be, point, quant, c["mc_samples"], seed)
            cal = (data.cal.y, run(data.cal.X))

            targets = [(src, data.X_test, data.y_test)]
            if src in SHIFTS:
                Xs, ys, _ = shifted_test(data.preprocessor, SHIFTS[src], cfg)
                targets.append((SHIFTS[src], Xs, ys))

            for tgt, X, y in targets:
                mu, sd, q = run(X)
                w = cp.density_ratio(data.cal.X, X, seed=seed)
                for r in evaluate(y, mu, sd, q, cal, alpha, w):
                    rows.append({"framework": fw, "source": src, "target": tgt,
                                 "scenario": "same fleet" if tgt == src else "new fleet", **r})
                print(f"{fw:10s} {src}->{tgt}: " + "  ".join(
                    f"{r['method'].split(' (')[0]}={r['coverage']:.2f}" for r in rows[-5:]), flush=True)

                if tgt != src:  # re-calibrate with k labelled engines from the new fleet
                    tw = target_engines(data.preprocessor, tgt, cfg)
                    t_units = np.unique(tw.unit)
                    for k in c["recal_engines"]:
                        for rep in range(c["recal_repeats"]):
                            sub = tw.subset(rng.choice(t_units, k, replace=False))
                            _, _, q_k = run(sub.X)
                            qa = cp.conformal_quantile(cp.scores("cqr", sub.y, q_k), alpha)
                            recal_rows.append({"framework": fw, "source": src, "target": tgt, "k_engines": k,
                                               "repeat": rep, **cp.coverage_width(y, *cp.interval("cqr", q, qa))})

    df = pd.DataFrame(rows)
    rc = pd.DataFrame(recal_rows)
    out = Path(a.reports)
    out.mkdir(exist_ok=True)
    df.to_csv(out / "conformal.csv", index=False, float_format="%.4f")
    rc.to_csv(out / "conformal_recal.csv", index=False, float_format="%.4f")

    lines = [f"# Conformal prediction (target coverage {1 - alpha:.0%})", "",
             "Coverage = share of test engines whose true RUL (capped at 125) lies inside the interval; "
             "width in cycles.", "",
             "| Framework | Source -> target | Method | Coverage | Width |", "|---|---|---|---:|---:|"]
    for _, r in df.iterrows():
        lines.append(f"| {r.framework} | {r.source} -> {r.target} | {r.method} | {r.coverage:.2f} | {r.width:.1f} |")
    if len(rc):
        g = rc.groupby(["framework", "source", "target", "k_engines"]).agg(
            cov_mean=("coverage", "mean"), cov_std=("coverage", "std"), width_mean=("width", "mean")).reset_index()
        lines += ["", "## CQR re-calibrated with k labelled engines from the new fleet",
                  f"(mean over {c['recal_repeats']} random draws)", "",
                  "| Framework | Source -> target | k engines | Coverage (± sd) | Width |", "|---|---|---:|---:|---:|"]
        lines += [f"| {r.framework} | {r.source} -> {r.target} | {r.k_engines} | {r.cov_mean:.2f} ± {r.cov_std:.2f} | "
                  f"{r.width_mean:.1f} |" for _, r in g.iterrows()]
    (out / "conformal.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
