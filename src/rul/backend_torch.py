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


def pinball_loss(quantiles):
    """Quantile (pinball) loss averaged over quantiles; pred (B, k), y (B,)."""
    q = torch.tensor(quantiles, dtype=torch.float32)

    def loss(pred: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        diff = y[:, None] - pred
        return torch.maximum(q * diff, (q - 1) * diff).mean()

    return loss


def fit(name: str, data, cfg: dict, seed: int, verbose: bool = True, quantiles=None):
    """Train with Adam and early stopping on validation loss (best weights restored).

    Loss is MSE for point models, or the pinball loss when ``quantiles`` (e.g. [0.05, 0.5, 0.95]) is given.
    """
    t = cfg["train"]
    set_seed(seed)
    n_out = len(quantiles) if quantiles else 1
    model = build_model(name, data.n_features, data.X_train.shape[1], cfg, n_outputs=n_out).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=t["lr"])
    loss_fn = pinball_loss(quantiles) if quantiles else torch.nn.MSELoss()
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
        with torch.no_grad():
            val_loss = float(loss_fn(torch.from_numpy(predict(model, Xv)), torch.from_numpy(yv)))
        # For point models report RMSE; for quantile models the raw pinball loss.
        tr_m, va_m = ((total / n) ** 0.5, val_loss**0.5) if not quantiles else (total / n, val_loss)
        rows.append({"epoch": epoch, "train_rmse": tr_m, "val_rmse": va_m, "epoch_time_s": time.perf_counter() - e0})
        if verbose:
            print(f"  [torch] epoch {epoch:3d}  train {tr_m:.2f}  val {va_m:.2f}")
        if val_loss < best - 1e-6:
            best, best_state, wait = val_loss, copy.deepcopy(model.state_dict()), 0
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


def load(path: str | Path, name: str, n_features: int, window: int, cfg: dict, n_outputs: int = 1):
    model = build_model(name, n_features, window, cfg, n_outputs=n_outputs)
    model.load_state_dict(torch.load(path, map_location=DEVICE, weights_only=True))
    return model.eval()


def fit_physics(name: str, data, cfg: dict, seed: int, verbose: bool = True):
    """Physics-consistent training on pairs of consecutive windows (t, t+1) of the same engine.

    loss = MSE(y_t) + lam_d * ((yhat_{t+1} - yhat_t) - (y_{t+1} - y_t))^2 + lam_m * relu(yhat_{t+1} - yhat_t)

    The second term asks the prediction to change by what the label does (-1 cycle per cycle during
    degradation, 0 on the healthy plateau): remaining life is a clock. The third forbids predicted
    health from increasing over time (an engine does not repair itself).
    """
    t, ph = cfg["train"], cfg["physics"]
    set_seed(seed)
    model = build_model(name, data.n_features, data.X_train.shape[1], cfg).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=t["lr"])
    X, y = torch.from_numpy(data.X_train), torch.from_numpy(data.y_train)
    yv = torch.from_numpy(data.y_val)
    tr_idx, va_idx = torch.from_numpy(data.pairs("train")), torch.from_numpy(data.pairs("val"))
    g = torch.Generator().manual_seed(seed)

    def loss_fn(pa, pb, ya, yb):
        mse = ((pa - ya) ** 2).mean()
        deriv = (((pb - pa) - (yb - ya)) ** 2).mean()
        mono = torch.relu(pb - pa).mean()
        return mse + ph["lam_deriv"] * deriv + ph["lam_mono"] * mono, mse

    def val_loss():
        model.eval()
        with torch.no_grad():
            p = torch.from_numpy(predict(model, data.X_val))
            return float(loss_fn(p[va_idx], p[va_idx + 1], yv[va_idx], yv[va_idx + 1])[0])

    best, best_state, wait, rows = float("inf"), None, 0, []
    start = time.perf_counter()
    bs = t["batch_size"] // 2  # each pair holds two windows
    for epoch in range(1, t["epochs"] + 1):
        e0 = time.perf_counter()
        model.train()
        perm = tr_idx[torch.randperm(len(tr_idx), generator=g)]
        total, n = 0.0, 0
        for k in range(0, len(perm), bs):
            i = perm[k : k + bs]
            out = model(torch.cat([X[i], X[i + 1]]))
            pa, pb = out[: len(i)], out[len(i):]
            loss, mse = loss_fn(pa, pb, y[i], y[i + 1])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += mse.item() * len(i)
            n += len(i)
        vl = val_loss()
        val_rmse = float(np.sqrt(np.mean((predict(model, data.X_val) - data.y_val) ** 2)))
        rows.append({"epoch": epoch, "train_rmse": (total / n) ** 0.5, "val_rmse": val_rmse, "val_loss": vl,
                     "epoch_time_s": time.perf_counter() - e0})
        if verbose:
            print(f"  [torch-phys] epoch {epoch:3d}  train {rows[-1]['train_rmse']:.2f}  val {val_rmse:.2f}")
        if vl < best - 1e-6:
            best, best_state, wait = vl, copy.deepcopy(model.state_dict()), 0
        else:
            wait += 1
            if wait >= t["patience"]:
                break
    model.load_state_dict(best_state)
    info = {"train_time_s": time.perf_counter() - start, "epochs_run": len(rows),
            "best_epoch": int(np.argmin([r["val_loss"] for r in rows]) + 1), "params": count_params(model)}
    return model, pd.DataFrame(rows), info
