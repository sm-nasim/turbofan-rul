"""Conformal prediction for RUL: intervals with a finite-sample coverage guarantee.

Split conformal (Vovk et al.; Lei et al. 2018): score a held-out *calibration* set, take the
ceil((n+1)(1-alpha))/n empirical quantile of the scores, and widen every new prediction by it.
If calibration and test points are exchangeable, P(y in interval) >= 1 - alpha, whatever the model.

Scores implemented
------------------
absolute     |y - mu|                                   -> mu +/- q
normalized   |y - mu| / sigma   (sigma = model's own std) -> mu +/- q * sigma   (adaptive width)
cqr          max(lo - y, y - hi) for quantile outputs   -> [lo - q, hi + q]     (Romano et al. 2019)
lower        (mu - y) / sigma   one-sided              -> RUL >= mu - q * sigma (for maintenance)

Under covariate shift (a new fleet), exchangeability breaks. ``weighted_quantile`` implements
weighted conformal prediction (Tibshirani et al. 2019) with density-ratio weights w(x) = p_test(x)/p_cal(x)
estimated by a probabilistic classifier (``density_ratio``).
"""

from __future__ import annotations

import numpy as np


def conformal_quantile(scores: np.ndarray, alpha: float) -> float:
    """Finite-sample-corrected (1 - alpha) quantile of calibration scores."""
    scores = np.sort(np.asarray(scores, float))
    n = len(scores)
    k = int(np.ceil((n + 1) * (1 - alpha)))
    return float("inf") if k > n else float(scores[k - 1])


def weighted_quantile(scores: np.ndarray, w_cal: np.ndarray, w_test: np.ndarray, alpha: float) -> np.ndarray:
    """Weighted conformal quantile, one per test point (Tibshirani et al. 2019).

    For test point j the calibration scores get probability w_i / (sum w + w_j) and a point mass
    w_j / (sum w + w_j) sits at +infinity; return the (1 - alpha) quantile of that distribution.
    """
    order = np.argsort(scores)
    s, w = np.asarray(scores, float)[order], np.asarray(w_cal, float)[order]
    cum = np.cumsum(w)
    total = cum[-1] + np.asarray(w_test, float)
    out = np.full(len(total), np.inf)
    for j, tot in enumerate(total):
        idx = np.searchsorted(cum / tot, 1 - alpha)
        if idx < len(s):
            out[j] = s[idx]
    return out


def scores(kind: str, y: np.ndarray, pred: np.ndarray, sigma: np.ndarray | None = None) -> np.ndarray:
    """Non-conformity scores. ``pred`` is the point prediction, or (N, 3) quantiles [lo, mid, hi] for 'cqr'."""
    y = np.asarray(y, float)
    if kind == "absolute":
        return np.abs(y - pred)
    if kind == "normalized":
        return np.abs(y - pred) / np.maximum(sigma, 1e-6)
    if kind == "cqr":
        return np.maximum(pred[:, 0] - y, y - pred[:, -1])
    if kind == "lower":
        return (pred - y) / np.maximum(sigma, 1e-6)
    raise ValueError(kind)


def interval(kind: str, pred: np.ndarray, q, sigma: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Turn a calibrated quantile ``q`` (scalar or per-point) into [lower, upper] bounds."""
    if kind == "absolute":
        return pred - q, pred + q
    if kind == "normalized":
        return pred - q * sigma, pred + q * sigma
    if kind == "cqr":
        return pred[:, 0] - q, pred[:, -1] + q
    if kind == "lower":
        return pred - q * sigma, np.full_like(pred, np.inf)
    raise ValueError(kind)


def coverage_width(y: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> dict:
    y = np.asarray(y, float)
    finite = np.isfinite(hi)
    width = float(np.mean(hi[finite] - lo[finite])) if finite.any() else float("nan")
    return {"coverage": float(np.mean((y >= lo) & (y <= hi))), "width": width}


def window_features(X: np.ndarray) -> np.ndarray:
    """Compact summary of a window for the shift classifier: last value, mean and slope of each sensor."""
    t = np.arange(X.shape[1], dtype=float)
    t = (t - t.mean()) / ((t - t.mean()) ** 2).sum()
    slope = np.einsum("t,ntf->nf", t, X)
    return np.concatenate([X[:, -1], X.mean(1), slope], axis=1)


def density_ratio(X_cal: np.ndarray, X_test: np.ndarray, clip: float = 20.0,
                  seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Estimate w(x) = p_test(x) / p_cal(x) with a logistic-regression classifier (cal = 0, test = 1).

    Only *unlabelled* test inputs are used. Weights are clipped for stability.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    Fc, Ft = window_features(X_cal), window_features(X_test)
    F = np.concatenate([Fc, Ft])
    lab = np.concatenate([np.zeros(len(Fc)), np.ones(len(Ft))])
    clf = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000, random_state=seed))
    clf.fit(F, lab)
    prior = len(Fc) / len(Ft)

    def w(Fx):
        p = np.clip(clf.predict_proba(Fx)[:, 1], 1e-6, 1 - 1e-6)
        return np.clip(p / (1 - p) * prior, 1 / clip, clip)

    return w(Fc), w(Ft)
