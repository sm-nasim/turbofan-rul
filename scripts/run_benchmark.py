"""Train every (subset x model x framework) combination and write the comparison tables.

    python scripts/run_benchmark.py                  # everything (about 30-60 min on a laptop CPU)
    python scripts/run_benchmark.py --subsets FD001  # one subset

Finished runs are skipped (their metrics.json is reused), so the script can be resumed.
Outputs:
    outputs/runs/<subset>/<framework>_<model>_seed<seed>/   model, history, predictions, metrics
    outputs/runs/<subset>/preprocessor.json                 normalisation stats for deployment
    reports/results.csv, reports/results.md                 summary tables
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import pandas as pd

from rul.data import SUBSETS, prepare
from rul.runner import FRAMEWORKS, MODELS, load_config, run_dir, train_one


def to_markdown(df: pd.DataFrame) -> str:
    lines = ["# Benchmark results", "",
             "Test RMSE / NASA score on the official test engines (true RUL capped at 125, as in training). "
             "Single run, seed 42, CPU.", ""]
    # Accuracy table: one row per subset x model, one column-pair per framework.
    lines += ["## Accuracy (test RMSE, lower is better)", "",
              "| Subset | Model | PyTorch RMSE | TensorFlow RMSE | PyTorch score | TensorFlow score |",
              "|---|---|---:|---:|---:|---:|"]
    for (s, m), g in df.groupby(["subset", "model"], sort=True):
        r = {fw: g[g.framework == fw].iloc[0] for fw in g.framework}
        pt, tf = r.get("pytorch"), r.get("tensorflow")
        fmt = lambda row, k, f: f"{row[k]:{f}}" if row is not None else "-"  # noqa: E731
        lines.append(f"| {s} | {m} | {fmt(pt, 'test_rmse', '.2f')} | {fmt(tf, 'test_rmse', '.2f')} | "
                     f"{fmt(pt, 'test_score', ',.0f')} | {fmt(tf, 'test_score', ',.0f')} |")
    # Engineering table.
    lines += ["", "## Training cost and inference latency", "",
              "| Subset | Model | Framework | Params | Epochs (best) | s/epoch | Total train s "
              "| Latency ms (1 sample) |",
              "|---|---|---|---:|---:|---:|---:|---:|"]
    for _, r in df.sort_values(["subset", "model", "framework"]).iterrows():
        lines.append(f"| {r.subset} | {r.model} | {r.framework} | {r.params:,} | {r.epochs_run} ({r.best_epoch}) | "
                     f"{r.sec_per_epoch:.2f} | {r.train_time_s:.0f} | {r.latency_ms:.3f} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--subsets", nargs="+", default=list(SUBSETS), choices=SUBSETS)
    p.add_argument("--models", nargs="+", default=list(MODELS), choices=MODELS)
    p.add_argument("--frameworks", nargs="+", default=list(FRAMEWORKS), choices=FRAMEWORKS)
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--out", default="outputs/runs")
    p.add_argument("--reports", default="reports")
    a = p.parse_args()

    cfg = load_config(a.config)
    seed = cfg["train"]["seed"]
    for subset in a.subsets:
        data = prepare(subset, cfg)
        (Path(a.out) / subset).mkdir(parents=True, exist_ok=True)
        data.preprocessor.save(Path(a.out) / subset / "preprocessor.json")
        for model in a.models:
            for fw in a.frameworks:
                done = run_dir(a.out, subset, fw, model, seed) / "metrics.json"
                if done.exists():
                    print(f"skip {subset} {model} {fw} (done)")
                    continue
                t0 = time.perf_counter()
                row = train_one(data, fw, model, cfg, seed, a.out)
                print(f"{subset} {model:11s} {fw:10s} RMSE {row['test_rmse']:6.2f}  score {row['test_score']:9.0f}"
                      f"  ({time.perf_counter() - t0:.0f}s)", flush=True)

    # Collect every finished run (including ones from earlier invocations).
    rows = [json.loads(f.read_text()) for f in sorted(Path(a.out).glob(f"*/*_seed{seed}/metrics.json"))]
    df = pd.DataFrame(rows).sort_values(["subset", "model", "framework"])
    Path(a.reports).mkdir(exist_ok=True)
    df.to_csv(Path(a.reports) / "results.csv", index=False, float_format="%.4f")
    (Path(a.reports) / "results.md").write_text(to_markdown(df))
    print(f"\nWrote {a.reports}/results.csv and results.md ({len(df)} runs)")


if __name__ == "__main__":
    main()
