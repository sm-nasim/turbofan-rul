"""PyTorch training / inference backend. Same interface as ``backend_tf``."""

from __future__ import annotations

import copy
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from .torch_models import build_model, count_params

NAME = "pytorch"
EXT = ".pt"
DEVICE = torch.device("cpu")  # CPU on purpose: same hardware as the TF runs -> fair comparison


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _batches(X: np.ndarray, batch: int = 1024):
    for i in range(0, len(X), batch):
        yield torch.from_numpy(X[i : i + batch]).to(DEVICE)


def fit(name: str, data, cfg: dict, seed: int, verbose: bool = True):
    """Train with Adam + MSE and early stopping on validation loss (best weights restored)."""
    t = cfg["train"]
    set_seed(seed)
    model = build_model(name, data.n_features, data.X_train.shape[1], cfg).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=t["lr"])
    loss_fn = torch.nn.MSELoss()
    ds = TensorDataset(torch.from_numpy(data.X_train), torch.from_numpy(data.y_train))
    loader = DataLoader(ds, batch_size=t["batch_size"], shuffle=True, generator=torch.Generator().manual_seed(seed))
    Xv, yv = data.X_val, data.y_val

    best, best_state, wait, rows = float("inf"), None, 0, []
    start = time.perf_counter()
    for epoch in range(1, t["epochs"] + 1):
        e0 = time.perf_counter()
        model.train()
        total, n = 0.0, 0
        for xb, yb in loader:
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(xb)
            n += len(xb)
        val_mse = float(np.mean((predict(model, Xv) - yv) ** 2))
        rows.append({"epoch": epoch, "train_rmse": (total / n) ** 0.5, "val_rmse": val_mse**0.5,
                     "epoch_time_s": time.perf_counter() - e0})
        if verbose:
            print(f"  [torch] epoch {epoch:3d}  train {rows[-1]['train_rmse']:.2f}  val {val_mse ** 0.5:.2f}")
        if val_mse < best - 1e-6:
            best, best_state, wait = val_mse, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= t["patience"]:
                break
    model.load_state_dict(best_state)
    info = {"train_time_s": time.perf_counter() - start, "epochs_run": len(rows),
            "best_epoch": int(np.argmin([r["val_rmse"] for r in rows]) + 1), "params": count_params(model)}
    return model, pd.DataFrame(rows), info


@torch.no_grad()
def predict(model, X: np.ndarray) -> np.ndarray:
    model.eval()
    return np.concatenate([model(xb).cpu().numpy() for xb in _batches(X)])


@torch.no_grad()
def predict_mc(model, X: np.ndarray, samples: int, seed: int = 0) -> np.ndarray:
    """MC-dropout: keep dropout active at inference. Returns (samples, N).

    The models contain no BatchNorm, so ``train()`` only switches dropout on.
    """
    torch.manual_seed(seed)
    model.train()
    out = np.stack([np.concatenate([model(xb).cpu().numpy() for xb in _batches(X)]) for _ in range(samples)])
    model.eval()
    return out


def single_sample_latency_ms(model, x: np.ndarray, repeats: int = 200) -> float:
    model.eval()
    xt = torch.from_numpy(x[:1])
    with torch.no_grad():
        for _ in range(20):
            model(xt)
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            model(xt)
            times.append(time.perf_counter() - t0)
    return float(np.median(times) * 1e3)


def save(model, path: str | Path) -> None:
    torch.save(model.state_dict(), path)


def load(path: str | Path, name: str, n_features: int, window: int, cfg: dict):
    model = build_model(name, n_features, window, cfg)
    model.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True))
    return model.eval()
