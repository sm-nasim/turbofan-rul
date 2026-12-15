"""Phase 1b: cost-aware maintenance decisions from RUL predictions.

    python scripts/maintenance.py

5-fold cross-validation by engine on each subset's run-to-failure training engines. In each fold an
LSTM (+ MC-dropout) is trained on the other engines (64% train / 16% val / 20% calibration), and
every policy is tuned on the calibration engines, then replayed cycle by cycle on the held-out
engines. Each engine is therefore scored by a model that never saw it.

Policies (see rul/maintenance.py): fixed-interval replacement, point prediction + safety margin,
Gaussian MC-dropout lower bound, conformal lower bound (alpha tuned for cost), conformal lower bound
at a fixed alpha = 0.05 (no cost tuning), and an oracle with perfect knowledge.

Outputs: reports/maintenance.csv, reports/maintenance.md
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from rul import conformal as cp
from rul import maintenance as mt
from rul.data import kfold_units, load_subset, prepare
from rul.runner import FRAMEWORKS, fit_or_load, get_backend, load_config

MARGINS = list(range(0, 101, 2))
ZS = [round(z, 2) for z in np.arange(0, 4.01, 0.1)]
ALPHAS = [0.005, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.5]
FIXED_ALPHA = 0.05


def policy_bounds(mu, sd, cal_scores):
    """Return {policy: f(param) -> bound} for one set of windows."""
    return {
        "Point + margin": lambda m: mu - m,
        "Gaussian lower bound": lambda z: mu - z * sd,
        "Conformal lower bound": lambda a: mu - cp.conformal_quantile(cal_scores, a) * sd,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--subsets", nargs="+", default=["FD001", "FD002", "FD003", "FD004"])
    p.add_argument("--frameworks", nargs="+", default=list(FRAMEWORKS), choices=FRAMEWORKS)
    p.add_argument("--model", default="lstm")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--out", default="outputs/phase1/maintenance")
    p.add_argument("--reports", default="reports")
    a = p.parse_args()

    cfg = load_config(a.config)
    m, c = cfg["maintenance"], cfg["conformal"]
    seed = cfg["train"]["seed"]
    grids = {"Point + margin": MARGINS, "Gaussian lower bound": ZS, "Conformal lower bound": ALPHAS}
    rows = []

    for fw in a.frameworks:
        be = get_backend(fw)
        for subset in a.subsets:
            train_raw, _, _ = load_subset(cfg["data"]["dir"], subset)
            life = train_raw.groupby("unit")["cycle"].max()
            folds = kfold_units(life.index.to_numpy(), m["folds"], seed)
            per_fold = []
            for k, held in enumerate(folds):
                data = prepare(subset, cfg, cal_fraction=c["cal_fraction"], heldout_units=held)
                model = fit_or_load(data, fw, a.model, cfg, seed, Path(a.out) / subset / f"{fw}_{a.model}_fold{k}")
                out = {}
                for name, ew in [("cal", data.cal), ("held", data.heldout)]:
                    mc = be.predict_mc(model, ew.X, c["mc_samples"], seed=seed)
                    out[name] = (ew, mc.mean(0), mc.std(0))
                train_life = life.drop(held).to_numpy()
                per_fold.append((out, train_life, life.loc[held].to_numpy()))
                print(f"{fw} {subset} fold {k}: trained / predicted", flush=True)

            for c_fail in m["c_fail"]:
                costs = mt.Costs(c_fail=c_fail, c_plan=m["c_plan"], c_cycle=m["c_cycle"], lead=m["lead"])
                agg: dict[str, list[dict]] = {}
                for out, train_life, held_life in per_fold:
                    (cal, mu_c, sd_c), (held, mu_h, sd_h) = out["cal"], out["held"]
                    cal_scores = cp.scores("lower", cal.y, mu_c, sd_c)
                    res = {"Fixed interval": mt.fixed_interval_cost(held_life, mt.best_fixed_age(train_life, costs),
                                                                    costs)}
                    cal_b, held_b = policy_bounds(mu_c, sd_c, cal_scores), policy_bounds(mu_h, sd_h, cal_scores)
                    for pol, grid in grids.items():
                        best = mt.tune(grid, cal_b[pol], cal.unit, cal.cycle, cal.y_raw, costs)
                        res[pol] = mt.simulate(held.unit, held.cycle, held.y_raw, held_b[pol](best), costs)
                    res[f"Conformal lower bound (alpha={FIXED_ALPHA}, untuned)"] = mt.simulate(
                        held.unit, held.cycle, held.y_raw, held_b["Conformal lower bound"](FIXED_ALPHA), costs)
                    n = len(held_life)
                    res["Oracle (perfect RUL)"] = {"cost_per_engine": costs.c_plan, "failure_rate": 0.0,
                                                   "mean_wasted_cycles": 0.0, "engines": n}
                    for pol, r in res.items():
                        agg.setdefault(pol, []).append(r)
                fixed_cost = None
                for pol, rs in agg.items():
                    w = np.array([r["engines"] for r in rs], float)
                    row = {"framework": fw, "subset": subset, "c_fail": c_fail, "policy": pol, "engines": int(w.sum())}
                    for key in ("cost_per_engine", "failure_rate", "mean_wasted_cycles"):
                        row[key] = float(np.nansum([r[key] * wi for r, wi in zip(rs, w, strict=True)]) / w.sum())
                    if pol == "Fixed interval":
                        fixed_cost = row["cost_per_engine"]
                    row["saving_vs_fixed"] = 1 - row["cost_per_engine"] / fixed_cost
                    rows.append(row)
                best = min((r for r in rows[-len(agg):] if not r["policy"].startswith("Oracle")),
                           key=lambda r: r["cost_per_engine"])
                saving = best["saving_vs_fixed"]
                print(f"  c_fail={c_fail:>3}: best = {best['policy']} ({saving:.0%} cheaper than fixed)", flush=True)

    df = pd.DataFrame(rows)
    Path(a.reports).mkdir(exist_ok=True)
    df.to_csv(Path(a.reports) / "maintenance.csv", index=False, float_format="%.4f")
    lines = ["# Cost-aware maintenance (5-fold, out-of-fold engines)", "",
             f"Lead time {m['lead']} cycles; planned replacement = {m['c_plan']}, each wasted cycle = {m['c_cycle']}, "
             "failure cost c_fail as listed. Saving is relative to the best fixed-interval schedule.", "",
             "| Framework | Subset | c_fail | Policy | Cost / engine | Failure rate | Wasted cycles "
             "| Saving vs fixed |",
             "|---|---|---:|---|---:|---:|---:|---:|"]
    lines += [f"| {r.framework} | {r.subset} | {r.c_fail:g} | {r.policy} | {r.cost_per_engine:.3f} | "
              f"{r.failure_rate:.1%} | {r.mean_wasted_cycles:.1f} | {r.saving_vs_fixed:.0%} |"
              for _, r in df.iterrows()]
    (Path(a.reports) / "maintenance.md").write_text("\n".join(lines) + "\n")
    print(f"wrote {a.reports}/maintenance.md ({len(df)} rows)")


if __name__ == "__main__":
    main()
