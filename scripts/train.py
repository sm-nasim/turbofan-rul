"""Train a single model.

Example:
    python scripts/train.py --framework pytorch --model lstm --subset FD001
"""

from __future__ import annotations

import argparse
import json

from rul.data import SUBSETS, prepare
from rul.runner import FRAMEWORKS, MODELS, load_config, train_one


def main() -> None:
    p = argparse.ArgumentParser(description="Train one RUL model")
    p.add_argument("--framework", choices=FRAMEWORKS, required=True)
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--subset", choices=SUBSETS, default="FD001")
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--out", default="outputs/runs")
    p.add_argument("--epochs", type=int, default=None, help="override config (handy for quick tests)")
    a = p.parse_args()

    cfg = load_config(a.config)
    if a.epochs:
        cfg["train"]["epochs"] = a.epochs
    seed = cfg["train"]["seed"] if a.seed is None else a.seed
    data = prepare(a.subset, cfg)
    print(f"{a.subset}: train {data.X_train.shape}  val {data.X_val.shape}  test {data.X_test.shape}")
    row = train_one(data, a.framework, a.model, cfg, seed, a.out, verbose=True)
    print(json.dumps(row, indent=2))


if __name__ == "__main__":
    main()
