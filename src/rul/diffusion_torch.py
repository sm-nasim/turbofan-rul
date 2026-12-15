"""PyTorch denoiser for the conditional diffusion forecaster (twin of diffusion_tf.py)."""

from __future__ import annotations

import time

import numpy as np
import torch
from torch import nn

from .diffusion import cosine_alpha_bar, training_batch

NAME = "pytorch"
EXT = ".pt"


class Denoiser(nn.Module):
    """Dilated residual 1D-conv net over [past ; noisy future] with a mask channel and step embedding."""

    def __init__(self, n_features: int, hidden: int, emb_dim: int, dilations):
        super().__init__()
        self.inp = nn.Conv1d(n_features + 1, hidden, 3, padding=1)
        self.temb = nn.Sequential(nn.Linear(emb_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden))
        self.blocks = nn.ModuleList(nn.Conv1d(hidden, hidden, 3, padding=d, dilation=d) for d in dilations)
        self.out = nn.Conv1d(hidden, n_features, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, past, noisy, temb):
        H = noisy.shape[1]
        seq = torch.cat([past, noisy], 1)  # (B, W+H, F)
        mask = torch.zeros(seq.shape[0], seq.shape[1], 1, dtype=seq.dtype)
        mask[:, -H:] = 1.0
        h = self.inp(torch.cat([seq, mask], -1).transpose(1, 2))
        e = self.temb(temb)[:, :, None]
        for blk in self.blocks:
            h = h + torch.nn.functional.silu(blk(h + e))
        return self.out(h).transpose(1, 2)[:, -H:]


def build(n_features: int, cfg: dict) -> Denoiser:
    d = cfg["diffusion"]
    return Denoiser(n_features, d["hidden"], d["emb_dim"], d["dilations"])


def fit(past: np.ndarray, future: np.ndarray, cfg: dict, seed: int, verbose: bool = True):
    d = cfg["diffusion"]
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = build(past.shape[-1], cfg)
    opt = torch.optim.Adam(model.parameters(), lr=d["lr"])
    ab = cosine_alpha_bar(d["T"])
    n, bs = len(past), d["batch_size"]
    start, hist = time.perf_counter(), []
    for epoch in range(1, d["epochs"] + 1):
        perm, tot = rng.permutation(n), 0.0
        for k in range(0, n, bs):
            i = perm[k : k + bs]
            p, x, te, eps = training_batch(past[i], future[i], ab, d["emb_dim"], rng)
            loss = ((model(torch.from_numpy(p), torch.from_numpy(x), torch.from_numpy(te))
                     - torch.from_numpy(eps)) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.item() * len(i)
        hist.append(tot / n)
        if verbose:
            print(f"  [torch-diff] epoch {epoch:3d}  loss {hist[-1]:.4f}", flush=True)
    return model, {"train_time_s": time.perf_counter() - start, "loss": hist}


def eps_fn(model: Denoiser, batch: int = 4096):
    model.eval()

    @torch.no_grad()
    def run(past, noisy, temb):
        out = [model(torch.from_numpy(past[k : k + batch]), torch.from_numpy(noisy[k : k + batch]),
                     torch.from_numpy(temb[k : k + batch])).numpy() for k in range(0, len(past), batch)]
        return np.concatenate(out)

    return run


def save(model, path) -> None:
    torch.save(model.state_dict(), path)


def load(path, n_features: int, cfg: dict) -> Denoiser:
    m = build(n_features, cfg)
    m.load_state_dict(torch.load(path, weights_only=True))
    return m.eval()
