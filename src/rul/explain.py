"""Health-index quality metrics and integrated-gradients attributions (both frameworks)."""

from __future__ import annotations

import numpy as np


# --------------------------------------------------------------------------- #
# Health-index metrics (Coble & Hines, 2009), computed per engine trajectory
# --------------------------------------------------------------------------- #
def hi_metrics(hi_by_engine: list[np.ndarray], run_to_failure: bool = True) -> dict:
    """hi_by_engine: one array per engine, in cycle order, larger = healthier.

    monotonicity   mean |#down - #up| / (n - 1)               1 = never goes back up
    trendability   mean |corr(HI, time)|                      1 = perfectly trending
    roughness      mean |second difference|                   0 = smooth
    increase_rate  share of steps where health goes *up*       0 = physically consistent
    prognosability exp(-std(HI at failure) / mean|HI_start - HI_failure|)   1 = same failure level for all
    """
    mono, trend, rough, inc = [], [], [], []
    for h in hi_by_engine:
        d = np.diff(h)
        if len(d) < 2:
            continue
        mono.append(abs((d < 0).sum() - (d > 0).sum()) / len(d))
        t = np.arange(len(h))
        trend.append(abs(np.corrcoef(t, h)[0, 1]) if np.std(h) > 0 else 0.0)
        rough.append(np.mean(np.abs(np.diff(d))))
        inc.append(np.mean(d > 0))
    out = {"monotonicity": float(np.mean(mono)), "trendability": float(np.mean(trend)),
           "roughness": float(np.mean(rough)), "increase_rate": float(np.mean(inc))}
    if run_to_failure:
        fail = np.array([h[-1] for h in hi_by_engine])
        span = np.array([abs(h[0] - h[-1]) for h in hi_by_engine])
        out["prognosability"] = float(np.exp(-np.std(fail) / max(np.mean(span), 1e-9)))
    return out


def split_by_engine(values: np.ndarray, unit: np.ndarray, cycle: np.ndarray) -> list[np.ndarray]:
    return [values[unit == u][np.argsort(cycle[unit == u])] for u in np.unique(unit)]


def pca_health_index(X_train: np.ndarray, y_train: np.ndarray):
    """Classic unsupervised HI: first principal component of the latest sensor reading, oriented so
    that it decreases towards failure and min-max scaled on the training windows."""
    last = X_train[:, -1]
    mean = last.mean(0)
    _, _, vt = np.linalg.svd(last - mean, full_matrices=False)
    pc = vt[0]
    z = (last - mean) @ pc
    if np.corrcoef(z, y_train)[0, 1] < 0:
        pc, z = -pc, -z
    lo, hi = np.percentile(z, 1), np.percentile(z, 99)
    return lambda X: np.clip(((X[:, -1] - mean) @ pc - lo) / (hi - lo), 0, 1)


# --------------------------------------------------------------------------- #
# Integrated gradients
# --------------------------------------------------------------------------- #
def _grad_fn(framework: str, model):
    if framework == "pytorch":
        import torch

        model.eval()

        def grad(x: np.ndarray) -> np.ndarray:
            xt = torch.from_numpy(x).requires_grad_(True)
            model(xt).sum().backward()
            return xt.grad.numpy()

        return grad

    import tensorflow as tf

    @tf.function(reduce_retracing=True)
    def _g(x):
        with tf.GradientTape() as tape:
            tape.watch(x)
            out = tf.reduce_sum(model(x, training=False))
        return tape.gradient(out, x)

    return lambda x: _g(tf.constant(x)).numpy()


def integrated_gradients(framework: str, model, X: np.ndarray, steps: int = 32) -> np.ndarray:
    """IG attributions (N, window, features) w.r.t. a zero baseline (= fleet-average healthy sensors
    after per-condition z-scoring)."""
    grad = _grad_fn(framework, model)
    total = np.zeros_like(X)
    for a in (np.arange(steps) + 0.5) / steps:
        total += grad((a * X).astype(np.float32))
    return X * total / steps
