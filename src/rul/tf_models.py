"""TensorFlow / Keras model zoo. Each architecture mirrors its PyTorch twin in ``torch_models.py``.

All models take x of shape (batch, window, n_features) and return (batch,) RUL.
"""

from __future__ import annotations

import keras
from keras import layers


@keras.saving.register_keras_serializable(package="rul")
class PositionalEmbedding(layers.Layer):
    """Adds a learned (window, d_model) positional embedding to the input."""

    def build(self, input_shape):
        self.pos = self.add_weight(
            name="pos",
            shape=(1, input_shape[1], input_shape[2]),
            initializer=keras.initializers.RandomNormal(stddev=0.02),
        )

    def call(self, x):
        return x + self.pos


def _encoder_block(x, d_model: int, heads: int, ff_dim: int, dropout: float, name: str):
    """Pre-norm Transformer block, same layout as torch's TransformerEncoderLayer(norm_first=True)."""
    h = layers.LayerNormalization(epsilon=1e-5, name=f"{name}_ln1")(x)
    h = layers.MultiHeadAttention(heads, d_model // heads, dropout=dropout, name=f"{name}_mha")(h, h)
    x = layers.Add()([x, layers.Dropout(dropout)(h)])
    h = layers.LayerNormalization(epsilon=1e-5, name=f"{name}_ln2")(x)
    h = layers.Dense(ff_dim, activation="gelu")(h)
    h = layers.Dropout(dropout)(h)
    h = layers.Dense(d_model)(h)
    return layers.Add()([x, layers.Dropout(dropout)(h)])


def build_model(name: str, n_features: int, window: int, cfg: dict, unroll: bool = False,
                n_outputs: int = 1) -> keras.Model:
    """``unroll=True`` writes the LSTM loop out step by step (same weights); used for TFLite export.
    ``n_outputs > 1`` gives one output per quantile (used for conformalized quantile regression).
    """
    m, dropout = cfg["models"][name], cfg["train"]["dropout"]
    inp = keras.Input(shape=(window, n_features), name="sensors")

    if name == "cnn":
        x = inp
        for c, k in zip(m["channels"], m["kernels"], strict=True):
            x = layers.Conv1D(c, k, padding="same", activation="relu")(x)
        x = layers.Flatten()(x)
        x = layers.Dropout(dropout)(x)
        x = layers.Dense(m["hidden"], activation="relu")(x)
        x = layers.Dropout(dropout)(x)
    elif name == "lstm":
        x = layers.LSTM(m["hidden"], return_sequences=True, unroll=unroll)(inp)
        x = layers.Dropout(dropout)(x)
        x = layers.LSTM(m["hidden"], unroll=unroll)(x)
        x = layers.Dropout(dropout)(x)
        x = layers.Dense(m["head"], activation="relu")(x)
    elif name == "transformer":
        x = layers.Dense(m["d_model"])(inp)
        x = PositionalEmbedding()(x)
        for i in range(m["layers"]):
            x = _encoder_block(x, m["d_model"], m["heads"], m["ff_dim"], dropout, name=f"enc{i}")
        x = layers.LayerNormalization(epsilon=1e-5)(x)
        x = layers.GlobalAveragePooling1D()(x)
        x = layers.Dropout(dropout)(x)
        x = layers.Dense(m["head"], activation="relu")(x)
    else:
        raise ValueError(f"unknown model {name!r}")

    out = layers.Dense(n_outputs)(x)
    if n_outputs == 1:
        out = layers.Reshape(())(out)
    return keras.Model(inp, out, name=f"{name}_rul")
