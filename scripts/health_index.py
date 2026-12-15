"""Phase 2: physics-consistent RUL / health index vs a standard LSTM and a classic PCA health index.

    python scripts/health_index.py

Same split as Phase 1 (64% train / 16% val / 20% held-out run-to-failure engines). For every subset
and both frameworks:
  * standard LSTM (MSE loss)            - reused from Phase 1 if present
  * physics-consistent LSTM             - MSE + derivative-matching + monotonicity losses
  * PCA health index                    - unsupervised baseline (HI metrics only)
Health index = predicted RUL / 125. Reported: test RMSE, RMSE over every cycle of the test histories,
and HI quality on held-out run-to-failure engines (monotonicity, trendability, prognosability,
roughness, share of cycles where health increases).

Then integrated-gradients attributions of the physics model on FD003 (two fault modes), clustered
into two groups to see whether explanations separate HPC from fan degradation.

Outputs: reports/health_index.csv/.md, reports/attributions.csv, reports/figures/health_index.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from rul.data import make_windows, prepare
from rul.explain import hi_metrics, integrated_gradients, pca_health_index, split_by_engine
from rul.metrics import rmse
from rul.runner import FRAMEWORKS, fit_or_load, get_backend, load_config


def physics_model(data, fw, cfg, seed, path: Path):
    be = get_backend(fw)
    p = Path(str(path) + be.EXT)
    if p.exists():
        return be.load(p, "lstm", data.n_features, data.X_train.shape[1], cfg)
    p.parent.mkdir(parents=True, exist_ok=True)
    model, _, _ = be.fit_physics("lstm", data, cfg, seed, verbose=False)
    be.save(model, p)
    return model


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--subsets", nargs="+", default=["FD001", "FD002", "FD003", "FD004"])
    ap.add_argument("--frameworks", nargs="+", default=list(FRAMEWORKS), choices=FRAMEWORKS)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--reports", default="reports")
    a = ap.parse_args()

    cfg = load_config(a.config)
    seed, cap, window = cfg["train"]["seed"], cfg["data"]["max_rul"], cfg["data"]["window"]
    rows, traj = [], {}
    for fw in a.frameworks:
        be = get_backend(fw)
        for subset in a.subsets:
            data = prepare(subset, cfg, cal_fraction=cfg["conformal"]["cal_fraction"])
            models = {
                "Standard LSTM": fit_or_load(data, fw, "lstm", cfg, seed, Path("outputs/phase1") / subset
                                             / f"{fw}_lstm_point"),
                "Physics-consistent LSTM": physics_model(data, fw, cfg, seed, Path("outputs/phase2") / subset
                                                         / f"{fw}_lstm_physics"),
            }
            Xh, _, uh = make_windows(data.test_df, cfg["data"]["sensors"], window)  # every cycle of test histories
            yh = np.concatenate([g.sort_values("cycle")["rul"].to_numpy()[-(uh == u).sum():]
                                 for u, g in data.test_df.groupby("unit", sort=True)])
            ch = np.concatenate([g.sort_values("cycle")["cycle"].to_numpy()[-(uh == u).sum():]
                                 for u, g in data.test_df.groupby("unit", sort=True)])
            cal = data.cal
            for name, m in models.items():
                hi_cal = be.predict(m, cal.X) / cap
                hi_test = be.predict(m, Xh) / cap
                row = {"framework": fw, "subset": subset, "model": name,
                       "test_rmse": rmse(data.y_test, be.predict(m, data.X_test)),
                       "history_rmse": rmse(yh, hi_test * cap),
                       **hi_metrics(split_by_engine(hi_cal, cal.unit, cal.cycle)),
                       "test_increase_rate": hi_metrics(split_by_engine(hi_test, uh, ch), False)["increase_rate"]}
                rows.append(row)
                if subset == "FD001":
                    traj[(fw, name)] = (hi_test, uh, ch, yh)
            if fw == a.frameworks[0]:
                pca = pca_health_index(data.X_train, data.y_train)
                up = hi_metrics(split_by_engine(pca(Xh), uh, ch), False)["increase_rate"]
                rows.append({"framework": "-", "subset": subset, "model": "PCA health index (unsupervised)",
                             **hi_metrics(split_by_engine(pca(cal.X), cal.unit, cal.cycle)), "test_increase_rate": up})
            print(f"{fw} {subset}: " + "  ".join(f"{r['model'].split()[0]} rmse={r.get('test_rmse', np.nan):.2f} "
                                                 f"mono={r['monotonicity']:.2f}" for r in rows[-3:]), flush=True)

    df = pd.DataFrame(rows)
    out = Path(a.reports)
    out.mkdir(exist_ok=True)
    df.to_csv(out / "health_index.csv", index=False, float_format="%.4f")
    lines = ["# Physics-consistent health index", "",
             "HI = predicted RUL / 125. HI metrics on held-out run-to-failure engines; 'Up %' = share of "
             "consecutive cycles where predicted health increases (test histories).", "",
             "| Framework | Subset | Model | Test RMSE | History RMSE | Monotonicity | Trendability | "
             "Prognosability | Roughness | Up % |", "|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for _, r in df.iterrows():
        f = lambda k, s: "-" if pd.isna(r.get(k)) else f"{r[k]:{s}}"  # noqa: E731,B023
        lines.append(f"| {r.framework} | {r.subset} | {r.model} | {f('test_rmse', '.2f')} | "
                     f"{f('history_rmse', '.2f')} | "
                     f"{r.monotonicity:.2f} | {r.trendability:.2f} | {r.prognosability:.2f} | {r.roughness:.4f} | "
                     f"{r.test_increase_rate:.0%} |")
    (out / "health_index.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    np.savez_compressed("outputs/phase2/fd001_trajectories.npz",
                        **{f"{fw}|{n}|{k}": v for (fw, n), arrs in traj.items()
                           for k, v in zip(["hi", "unit", "cycle", "y"], arrs, strict=True)})

    # ---- attributions on FD003 (two fault modes) ------------------------------------------------
    if "FD003" in a.subsets:
        from sklearn.cluster import KMeans

        data = prepare("FD003", cfg, cal_fraction=cfg["conformal"]["cal_fraction"])
        sensors = cfg["data"]["sensors"]
        arows = []
        for fw in a.frameworks:
            m = physics_model(data, fw, cfg, seed, Path("outputs/phase2/FD003") / f"{fw}_lstm_physics")
            # windows near end of life of every held-out + test engine carry the fault signature
            X = np.concatenate([data.X_test[data.y_test < 60], data.cal.X[data.cal.y < 30]])
            ig = integrated_gradients(fw, m, X).sum(1)  # (N, features): contribution of each sensor
            prof = ig / (np.abs(ig).sum(1, keepdims=True) + 1e-9)
            lab = KMeans(2, n_init=10, random_state=seed).fit_predict(prof)
            for c in range(2):
                arows.append({"framework": fw, "cluster": c, "n_windows": int((lab == c).sum()),
                              **{s: float(prof[lab == c, j].mean()) for j, s in enumerate(sensors)}})
        pd.DataFrame(arows).to_csv(out / "attributions.csv", index=False, float_format="%.4f")
        print(pd.DataFrame(arows).round(3).to_string(index=False))


if __name__ == "__main__":
    main()
