"""Glue code shared by the command-line scripts: config, backend selection, one training run."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .metrics import evaluate

FRAMEWORKS = ("pytorch", "tensorflow")
MODELS = ("cnn", "lstm", "transformer")
_BACKENDS = {"pytorch": "rul.backend_torch", "tensorflow": "rul.backend_tf"}


def load_config(path: str | Path = "configs/default.yaml") -> dict:
    return yaml.safe_load(Path(path).read_text())


def get_backend(framework: str):
    """Import lazily so that using one framework never loads the other."""
    if framework not in _BACKENDS:
        raise ValueError(f"framework must be one of {FRAMEWORKS}")
    return importlib.import_module(_BACKENDS[framework])


def run_dir(out_root: str | Path, subset: str, framework: str, model: str, seed: int) -> Path:
    return Path(out_root) / subset / f"{framework}_{model}_seed{seed}"


def train_one(data, framework: str, model_name: str, cfg: dict, seed: int, out_root: str | Path,
              verbose: bool = False) -> dict:
    """Train, evaluate on the test set, save everything, and return a flat result row."""
    be = get_backend(framework)
    model, history, info = be.fit(model_name, data, cfg, seed, verbose=verbose)
    pred = be.predict(model, data.X_test)
    val_pred = be.predict(model, data.X_val)

    out = run_dir(out_root, data.subset, framework, model_name, seed)
    out.mkdir(parents=True, exist_ok=True)
    be.save(model, out / f"model{be.EXT}")
    history.to_csv(out / "history.csv", index=False)
    pd.DataFrame({"unit": data.test_units, "rul_true": data.y_test, "rul_true_raw": data.y_test_raw,
                  "rul_pred": pred}).to_csv(out / "test_predictions.csv", index=False)

    m = evaluate(data.y_test, pred)
    m_raw = evaluate(data.y_test_raw, pred)
    row = {
        "subset": data.subset, "framework": framework, "model": model_name, "seed": seed,
        "test_rmse": m["rmse"], "test_mae": m["mae"], "test_score": m["score"],
        "test_rmse_uncapped": m_raw["rmse"],
        "val_rmse": float(np.sqrt(np.mean((val_pred - data.y_val) ** 2))),
        **info,
        "sec_per_epoch": info["train_time_s"] / info["epochs_run"],
        "latency_ms": be.single_sample_latency_ms(model, data.X_test),
    }
    (out / "metrics.json").write_text(json.dumps(row, indent=2))
    return row


def fit_or_load(data, framework: str, model_name: str, cfg: dict, seed: int, path: str | Path,
                quantiles=None, verbose: bool = False):
    """Load ``path`` if it exists, else train (point model, or quantile model when ``quantiles``) and save."""
    be = get_backend(framework)
    path = Path(str(path) + be.EXT)
    n_out = len(quantiles) if quantiles else 1
    if path.exists():
        return be.load(path, model_name, data.n_features, data.X_train.shape[1], cfg, n_outputs=n_out)
    path.parent.mkdir(parents=True, exist_ok=True)
    model, _, _ = be.fit(model_name, data, cfg, seed, verbose=verbose, quantiles=quantiles)
    be.save(model, path)
    return model
