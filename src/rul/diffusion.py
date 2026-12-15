"""Conditional diffusion model for future sensor trajectories (framework-agnostic parts).

The denoiser sees the last ``window`` cycles of (normalised) sensors plus a noisy version of the next
``horizon`` cycles, and predicts the noise (DDPM, Ho et al. 2020). Sampling uses deterministic DDIM
(Song et al. 2021) on a sub-sequence of steps; diversity comes from the initial noise.

The framework-specific denoisers live in ``diffusion_torch.py`` and ``diffusion_tf.py``; both expose
``fit(pairs, cfg, seed)`` and an ``eps(model, past, noisy, t_emb) -> np.ndarray`` callable.
"""

from __future__ import annotations

import numpy as np


def cosine_alpha_bar(T: int, s: float = 0.008) -> np.ndarray:
    """Cumulative signal level alpha_bar_t for t = 1..T (Nichol & Dhariwal 2021)."""
    t = np.arange(T + 1) / T
    f = np.cos((t + s) / (1 + s) * np.pi / 2) ** 2
    return np.clip(f[1:] / f[0], 1e-5, 0.9999).astype(np.float32)


def time_embedding(t: np.ndarray, T: int, dim: int) -> np.ndarray:
    """Sinusoidal embedding of integer diffusion steps, shape (N, dim)."""
    half = dim // 2
    freqs = np.exp(-np.log(10000) * np.arange(half) / half)
    ang = (np.asarray(t, float)[:, None] / T * 1000.0) * freqs[None, :]
    return np.concatenate([np.sin(ang), np.cos(ang)], axis=1).astype(np.float32)


def training_batch(past: np.ndarray, future: np.ndarray, alpha_bar: np.ndarray, emb_dim: int,
                   rng: np.random.Generator):
    """Noise a batch of futures at random steps. Returns (past, noisy, t_emb, eps)."""
    T = len(alpha_bar)
    t = rng.integers(0, T, len(future))
    eps = rng.standard_normal(future.shape).astype(np.float32)
    ab = alpha_bar[t][:, None, None]
    noisy = np.sqrt(ab) * future + np.sqrt(1 - ab) * eps
    return past, noisy.astype(np.float32), time_embedding(t + 1, T, emb_dim), eps


def ddim_sample(eps_fn, past: np.ndarray, horizon: int, n_features: int, alpha_bar: np.ndarray, emb_dim: int,
                steps: int, rng: np.random.Generator) -> np.ndarray:
    """Draw one future per row of ``past`` (B, window, F) -> (B, horizon, F)."""
    T = len(alpha_bar)
    ts = np.linspace(T - 1, 0, steps).round().astype(int)
    x = rng.standard_normal((len(past), horizon, n_features)).astype(np.float32)
    for i, t in enumerate(ts):
        ab = alpha_bar[t]
        ab_prev = alpha_bar[ts[i + 1]] if i + 1 < len(ts) else 1.0
        e = eps_fn(past, x, np.repeat(time_embedding(np.array([t + 1]), T, emb_dim), len(past), 0))
        x0 = (x - np.sqrt(1 - ab) * e) / np.sqrt(ab)
        x0 = np.clip(x0, -8, 8)  # z-scored sensors; guards against rare blow-ups
        x = (np.sqrt(ab_prev) * x0 + np.sqrt(1 - ab_prev) * e).astype(np.float32)
    return x


def make_pairs(X: np.ndarray, unit: np.ndarray, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    """(past window, next ``horizon`` cycles) pairs from consecutive windows of the same engine.

    ``X`` are stride-1 windows in cycle order: the future of window i is the last row of windows
    i+1 .. i+horizon.
    """
    pasts, futs = [], []
    for u in np.unique(unit):
        idx = np.flatnonzero(unit == u)
        W = X[idx]
        n = len(W) - horizon
        if n <= 0:
            continue
        last = W[:, -1]  # (n_windows, F)
        for i in range(n):
            pasts.append(W[i])
            futs.append(last[i + 1 : i + 1 + horizon])
    return np.stack(pasts).astype(np.float32), np.stack(futs).astype(np.float32)


def rollout(eps_fn, past: np.ndarray, n_samples: int, max_cycles: int, horizon: int, alpha_bar: np.ndarray,
            emb_dim: int, steps: int, rng: np.random.Generator) -> np.ndarray:
    """Autoregressive futures: (B, window, F) -> (B, n_samples, max_cycles, F)."""
    B, W, F = past.shape
    ctx = np.repeat(past, n_samples, 0)
    chunks = []
    for _ in range(int(np.ceil(max_cycles / horizon))):
        fut = ddim_sample(eps_fn, ctx, horizon, F, alpha_bar, emb_dim, steps, rng)
        chunks.append(fut)
        ctx = np.concatenate([ctx, fut], 1)[:, -W:]
    traj = np.concatenate(chunks, 1)[:, :max_cycles]
    return traj.reshape(B, n_samples, max_cycles, F)


def crps_samples(y: np.ndarray, samples: np.ndarray) -> np.ndarray:
    """Continuous ranked probability score per row from samples (N, S): E|X - y| - 0.5 E|X - X'|."""
    s = np.sort(samples, axis=1)
    S = s.shape[1]
    term1 = np.mean(np.abs(s - y[:, None]), axis=1)
    i = np.arange(1, S + 1)
    term2 = np.sum((2 * i - S - 1) * s, axis=1) / (S * S)  # = 0.5 E|X - X'|
    return term1 - term2
