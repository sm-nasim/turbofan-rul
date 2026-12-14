"""Inference API: raw sensor history of one engine -> RUL estimate with uncertainty.

Example:
    p = RULPredictor("outputs/runs", subset="FD001", model="lstm", framework="pytorch")
    out = p.predict(raw_engine_df)          # dict with cycle, mean, std, lower, upper
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import make_windows
from .runner import get_backend, load_config, run_dir


class RULPredictor:
    def __init__(self, runs: str | Path, subset: str, model: str, framework: str, seed: int = 42,
                 config: str | Path = "configs/default.yaml"):
        from .data import Preprocessor

        self.cfg = load_config(config)
        self.window = int(self.cfg["data"]["window"])
        self.sensors = list(self.cfg["data"]["sensors"])
        self.pre = Preprocessor.load(Path(runs) / subset / "preprocessor.json")
        self.backend = get_backend(framework)
        path = run_dir(runs, subset, framework, model, seed) / f"model{self.backend.EXT}"
        if not path.exists():
            raise FileNotFoundError(f"No trained model at {path}. Run scripts/run_benchmark.py first.")
        self.model = self.backend.load(path, model, len(self.sensors), self.window, self.cfg)
        self.framework, self.model_name = framework, model
        # Optional variance-scaling factor fitted by scripts/uncertainty.py on validation engines.
        self.calibration = 1.0
        calib = Path(runs).parent / "uncertainty" / f"calibration_{subset}_{model}.json"
        if calib.exists():
            self.calibration = float(json.loads(calib.read_text()).get(framework, {}).get("MC-dropout", 1.0))

    def predict(self, engine: pd.DataFrame, mc_samples: int = 30, every_cycle: bool = True, seed: int = 0) -> dict:
        """Predict RUL for one engine given its raw C-MAPSS rows (columns unit, cycle, op1-3, s1-s21).

        With ``every_cycle`` the RUL is estimated at each observed cycle (a trajectory);
        otherwise only at the last cycle. Uncertainty comes from MC-dropout, scaled by the
        validation-calibrated factor when one is available.
        """
        if engine["unit"].nunique() != 1:
            raise ValueError("pass the rows of exactly one engine")
        df = self.pre.transform(engine.sort_values("cycle"))
        if every_cycle:
            X, _, _ = make_windows(df, self.sensors, self.window, label=None)
            cycles = df["cycle"].to_numpy()[-len(X):]
        else:
            X = make_windows(df, self.sensors, self.window, label=None)[0][-1:]
            cycles = df["cycle"].to_numpy()[-1:]
        samples = self.backend.predict_mc(self.model, X, mc_samples, seed=seed)
        mean = np.maximum(samples.mean(0), 0)  # RUL cannot be negative
        std = samples.std(0) * self.calibration
        return {"cycle": cycles, "mean": mean, "std": std,
                "lower": np.maximum(mean - 1.96 * std, 0), "upper": mean + 1.96 * std}
