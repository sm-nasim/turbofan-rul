"""Uncertainty quantification: MC-dropout, deep ensembles, and both combined, in both frameworks.

    python scripts/uncertainty.py --subset FD001 --model lstm

Requires the seed-42 model from run_benchmark.py (or scripts/train.py); trains the
extra ensemble members (seeds 43, 44, ...) if they do not exist yet.

How the predictive std is formed (per test engine):
    MC-dropout      std over T stochastic passes of one model
    Deep ensemble   std over the point predictions of M independently seeded models
    Ensemble + MC   sqrt( mean_m var_t + var_m mean_t )   (law of total variance)

Raw intervals only capture model (epistemic) uncertainty, so they tend to be too narrow.
Each method's std is therefore also re-scaled by one factor fitted on the *validation*
engines (95% coverage there) and then evaluated on the untouched test set.

Outputs: reports/uncertainty.md, reports/uncertainty.csv and
outputs/uncertainty/<subset>_<model>_<framework>.npz (samples used by make_figures.py).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from rul.data import SUBSETS, make_windows, prepare
from rul.metrics import calibration_scale, interval_metrics, rmse
from rul.runner import FRAMEWORKS, MODELS, get_backend, load_config, run_dir, train_one

# Test engines whose whole observed trajectory is stored for the "RUL over life" figure.
TRAJECTORY_ENGINES = 3


def pick_trajectory_units(data, k: int) -> np.ndarray:
    """The k test engines with the longest observed history (most informative plots)."""
    lengths = data.test_df.groupby("unit")["cycle"].max().sort_values(ascending=False)
    return np.sort(lengths.index[:k].to_numpy())


def summarise(mc: np.ndarray, point: np.ndarray) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """(mean, std) per UQ method from MC samples (M, T, N) and deterministic member predictions (M, N)."""
    return {
        "MC-dropout": (mc[0].mean(0), mc[0].std(0)),
        "Deep ensemble": (point.mean(0), point.std(0)),
        "Ensemble + MC-dropout": (mc.mean((0, 1)), np.sqrt(mc.var(1).mean(0) + mc.mean(1).var(0))),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--subset", default="FD001", choices=SUBSETS)
    p.add_argument("--model", default="lstm", choices=MODELS)
    p.add_argument("--frameworks", nargs="+", default=list(FRAMEWORKS), choices=FRAMEWORKS)
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--runs", default="outputs/runs")
    p.add_argument("--out", default="outputs/uncertainty")
    p.add_argument("--reports", default="reports")
    a = p.parse_args()

    cfg = load_config(a.config)
    u = cfg["uncertainty"]
    base_seed, M, T = cfg["train"]["seed"], u["ensemble_size"], u["mc_samples"]
    seeds = [base_seed + i for i in range(M)]
    data = prepare(a.subset, cfg)
    window, sensors = cfg["data"]["window"], cfg["data"]["sensors"]

    traj_units = pick_trajectory_units(data, TRAJECTORY_ENGINES)
    traj_df = data.test_df[data.test_df.unit.isin(traj_units)]
    X_traj, y_traj, u_traj = make_windows(traj_df, sensors, window)
    cyc_traj = np.concatenate([g.sort_values("cycle")["cycle"].to_numpy()[-(u_traj == un).sum():]
                               for un, g in traj_df.groupby("unit", sort=True)])

    Path(a.out).mkdir(parents=True, exist_ok=True)
    rows, calibration = [], {}
    for fw in a.frameworks:
        be = get_backend(fw)
        mc_test, mc_val, mc_traj = [], [], []  # (M, T, N) each
        point_members, point_val = [], []  # (M, N)
        for s in seeds:
            d = run_dir(a.runs, a.subset, fw, a.model, s)
            path = d / f"model{be.EXT}"
            if not path.exists():
                print(f"training {fw} {a.model} seed {s} ...", flush=True)
                train_one(data, fw, a.model, cfg, s, a.runs)
            model = be.load(path, a.model, data.n_features, window, cfg)
            mc_test.append(be.predict_mc(model, data.X_test, T, seed=s))
            mc_traj.append(be.predict_mc(model, X_traj, T, seed=s))
            mc_val.append(be.predict_mc(model, data.X_val, T, seed=s))
            print(f"{fw} seed {s}: MC-dropout done", flush=True)
            point_members.append(be.predict(model, data.X_test))  # deterministic, for the ensemble
            point_val.append(be.predict(model, data.X_val))

        mc_test, point_members = np.asarray(mc_test), np.asarray(point_members)
        test_m = summarise(mc_test, point_members)
        val_m = summarise(np.asarray(mc_val), np.asarray(point_val))
        y = data.y_test
        rows.append({"framework": fw, "method": "Single model (no UQ)", "rmse": rmse(y, point_members[0])})
        calibration[fw] = {}
        for name, (mu, sd) in test_m.items():
            rows.append({"framework": fw, "method": name, "rmse": rmse(y, mu), **interval_metrics(y, mu, sd)})
        # Post-hoc calibration: one scale factor per method, fitted on the validation engines only.
        for name, (mu, sd) in test_m.items():
            k = calibration_scale(data.y_val, *val_m[name])
            calibration[fw][name] = k
            rows.append({"framework": fw, "method": f"{name}, calibrated (x{k:.2f})", "rmse": rmse(y, mu),
                         **interval_metrics(y, mu, k * sd)})

        np.savez_compressed(
            Path(a.out) / f"{a.subset}_{a.model}_{fw}.npz",
            mc_test=mc_test, point_members=point_members, y_test=y, test_units=data.test_units,
            mc_traj=np.asarray(mc_traj), y_traj=y_traj, unit_traj=u_traj, cycle_traj=cyc_traj,
            calib_ensemble_mc=calibration[fw]["Ensemble + MC-dropout"],
        )

    (Path(a.out) / f"calibration_{a.subset}_{a.model}.json").write_text(json.dumps(calibration, indent=2))

    df = pd.DataFrame(rows)
    Path(a.reports).mkdir(exist_ok=True)
    df.to_csv(Path(a.reports) / "uncertainty.csv", index=False, float_format="%.4f")
    lines = [f"# Uncertainty quantification ({a.subset}, {a.model}, {M} ensemble members, {T} MC samples)", "",
             "PICP = share of test engines whose true RUL falls inside the 95% interval (ideal 0.95). "
             "MPIW = mean interval width in cycles. NLL = Gaussian negative log-likelihood (lower is better). "
             "Calibrated rows scale the std by one factor fitted on validation engines only.", "",
             "| Framework | Method | RMSE | PICP (95%) | MPIW | NLL |", "|---|---|---:|---:|---:|---:|"]
    def cell(row, key: str, fmt: str) -> str:
        return "-" if pd.isna(row.get(key)) else f"{row[key]:{fmt}}"

    for _, r in df.iterrows():
        lines.append(f"| {r.framework} | {r.method} | {r.rmse:.2f} | {cell(r, 'picp', '.2f')} | "
                     f"{cell(r, 'mpiw', '.1f')} | {cell(r, 'nll', '.2f')} |")
    (Path(a.reports) / "uncertainty.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
