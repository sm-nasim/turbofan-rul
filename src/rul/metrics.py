"""Evaluation metrics for RUL prediction."""

from __future__ import annotations

import numpy as np


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return float(np.sqrt(np.mean((y_pred - y_true) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(np.asarray(y_pred, float) - np.asarray(y_true, float))))


def nasa_score(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Asymmetric scoring function from the 2008 PHM data challenge (lower is better).

    d = predicted - true. Late predictions (d > 0, i.e. over-estimating the life
    left) are penalised more heavily than early ones because they are the unsafe
    error for maintenance planning:
        s = exp(-d / 13) - 1  if d < 0
        s = exp( d / 10) - 1  if d >= 0
    """
    d = np.asarray(y_pred, float) - np.asarray(y_true, float)
    s = np.where(d < 0, np.exp(-d / 13.0) - 1.0, np.exp(d / 10.0) - 1.0)
    return float(s.sum())


def interval_metrics(y_true: np.ndarray, mean: np.ndarray, std: np.ndarray, z: float = 1.96) -> dict:
    """Coverage and width of a symmetric Gaussian prediction interval, plus Gaussian NLL.

    PICP: fraction of true values inside mean +/- z*std (ideal ~0.95 for z=1.96).
    MPIW: mean width of that interval, in cycles (narrower is better *if* PICP holds).
    """
    y_true, mean = np.asarray(y_true, float), np.asarray(mean, float)
    std = np.maximum(np.asarray(std, float), 1e-6)
    lo, hi = mean - z * std, mean + z * std
    nll = 0.5 * np.log(2 * np.pi * std**2) + 0.5 * ((y_true - mean) / std) ** 2
    return {
        "picp": float(np.mean((y_true >= lo) & (y_true <= hi))),
        "mpiw": float(np.mean(hi - lo)),
        "nll": float(np.mean(nll)),
    }


def calibration_scale(y_true: np.ndarray, mean: np.ndarray, std: np.ndarray, target: float = 0.95,
                      z: float = 1.96) -> float:
    """Post-hoc variance scaling: smallest k such that mean +/- z*k*std covers ``target`` of the data.

    Fit it on held-out validation data, then apply the same k to new predictions.
    """
    ratio = np.abs(np.asarray(y_true, float) - np.asarray(mean, float)) / (z * np.maximum(np.asarray(std, float), 1e-6))
    return float(np.quantile(ratio, target))


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {"rmse": rmse(y_true, y_pred), "mae": mae(y_true, y_pred), "score": nasa_score(y_true, y_pred)}
