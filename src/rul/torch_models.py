"""PyTorch model zoo. Each architecture mirrors its Keras twin in ``tf_models.py``.

All models take x of shape (batch, window, n_features) and return (batch,) RUL.
"""

from __future__ import annotations

import torch
from torch import nn


def _squeeze(out: torch.Tensor) -> torch.Tensor:
    """(B, 1) -> (B,) for point models; (B, k) stays as is for quantile models."""
    return out.squeeze(-1) if out.shape[-1] == 1 else out


class CNN1D(nn.Module):
    def __init__(self, n_features: int, window: int, channels, kernels, hidden: int, dropout: float,
                 n_outputs: int = 1):
        super().__init__()
        layers, c_in = [], n_features
        for c_out, k in zip(channels, kernels, strict=True):
            layers += [nn.Conv1d(c_in, c_out, k, padding="same"), nn.ReLU()]
            c_in = c_out
        self.features = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(c_in * window, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, n_outputs),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Conv1d wants (batch, channels, time); keep time-major flatten order like Keras.
        h = self.features(x.transpose(1, 2)).transpose(1, 2)
        return _squeeze(self.head(h))


class LSTMRegressor(nn.Module):
    def __init__(self, n_features: int, window: int, hidden: int, head: int, dropout: float, n_outputs: int = 1):
        super().__init__()
        self.lstm1 = nn.LSTM(n_features, hidden, batch_first=True)
        self.drop1 = nn.Dropout(dropout)
        self.lstm2 = nn.LSTM(hidden, hidden, batch_first=True)
        self.head = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(hidden, head), nn.ReLU(), nn.Linear(head, n_outputs)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.lstm1(x)
        h, _ = self.lstm2(self.drop1(h))
        return _squeeze(self.head(h[:, -1]))


class TransformerRegressor(nn.Module):
    """Small pre-norm Transformer encoder with learned positional embeddings and mean pooling."""

    def __init__(
        self, n_features: int, window: int, d_model: int, heads: int, layers: int, ff_dim: int,
        head: int, dropout: float, n_outputs: int = 1,
    ):
        super().__init__()
        self.proj = nn.Linear(n_features, d_model)
        self.pos = nn.Parameter(torch.zeros(1, window, d_model))
        nn.init.normal_(self.pos, std=0.02)
        layer = nn.TransformerEncoderLayer(
            d_model, heads, ff_dim, dropout=dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(d_model, head), nn.ReLU(), nn.Linear(head, n_outputs)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.encoder(self.proj(x) + self.pos)
        return _squeeze(self.head(self.norm(h).mean(1)))


def build_model(name: str, n_features: int, window: int, cfg: dict, n_outputs: int = 1) -> nn.Module:
    """``n_outputs > 1`` gives one output per quantile (used for conformalized quantile regression)."""
    m, dropout = cfg["models"][name], cfg["train"]["dropout"]
    if name == "cnn":
        return CNN1D(n_features, window, m["channels"], m["kernels"], m["hidden"], dropout, n_outputs)
    if name == "lstm":
        return LSTMRegressor(n_features, window, m["hidden"], m["head"], dropout, n_outputs)
    if name == "transformer":
        return TransformerRegressor(
            n_features, window, m["d_model"], m["heads"], m["layers"], m["ff_dim"], m["head"], dropout, n_outputs
        )
    raise ValueError(f"unknown model {name!r}")


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
