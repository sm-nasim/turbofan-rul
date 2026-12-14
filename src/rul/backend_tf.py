"""TensorFlow / Keras training / inference backend. Same interface as ``backend_torch``."""

from __future__ import annotations

import os
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import keras  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import tensorflow as tf  # noqa: E402

from .tf_models import build_model  # noqa: E402

NAME = "tensorflow"
EXT = ".keras"


def set_seed(seed: int) -> None:
    keras.utils.set_random_seed(seed)  # seeds python, numpy and TF


class _EpochLog(keras.callbacks.Callback):
    def __init__(self, verbose: bool):
        super().__init__()
        self.rows, self.verbose = [], verbose

    def on_epoch_begin(self, epoch, logs=None):
        self._t0 = time.perf_counter()

    def on_epoch_end(self, epoch, logs=None):
        row = {"epoch": epoch + 1, "train_rmse": float(logs["loss"]) ** 0.5,
               "val_rmse": float(logs["val_loss"]) ** 0.5, "epoch_time_s": time.perf_counter() - self._t0}
        self.rows.append(row)
        if self.verbose:
            print(f"  [tf]    epoch {row['epoch']:3d}  train {row['train_rmse']:.2f}  val {row['val_rmse']:.2f}")


def fit(name: str, data, cfg: dict, seed: int, verbose: bool = True):
    """Train with Adam + MSE and early stopping on validation loss (best weights restored)."""
    t = cfg["train"]
    set_seed(seed)
    model = build_model(name, data.n_features, data.X_train.shape[1], cfg)
    model.compile(optimizer=keras.optimizers.Adam(t["lr"]), loss="mse")
    log = _EpochLog(verbose)
    stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=t["patience"], restore_best_weights=True)
    start = time.perf_counter()
    model.fit(data.X_train, data.y_train, batch_size=t["batch_size"], epochs=t["epochs"],
              validation_data=(data.X_val, data.y_val), shuffle=True, callbacks=[log, stop], verbose=0)
    rows = log.rows
    info = {"train_time_s": time.perf_counter() - start, "epochs_run": len(rows),
            "best_epoch": int(np.argmin([r["val_rmse"] for r in rows]) + 1), "params": int(model.count_params())}
    return model, pd.DataFrame(rows), info


def predict(model, X: np.ndarray) -> np.ndarray:
    return np.asarray(model.predict(X, batch_size=1024, verbose=0)).reshape(-1)


def predict_mc(model, X: np.ndarray, samples: int, seed: int = 0) -> np.ndarray:
    """MC-dropout: call the model with ``training=True`` so Dropout stays active. Returns (samples, N)."""
    tf.random.set_seed(seed)
    Xt = tf.convert_to_tensor(X)
    return np.stack([model(Xt, training=True).numpy().reshape(-1) for _ in range(samples)])


def single_sample_latency_ms(model, x: np.ndarray, repeats: int = 200) -> float:
    """Median latency of one prediction through a compiled ``tf.function`` (the usual serving path).

    A plain eager ``model(x)`` call in Keras 3 carries ~tens of ms of Python overhead,
    which would make the comparison with PyTorch eager unfair.
    """
    xt = tf.convert_to_tensor(x[:1])
    serve = tf.function(lambda inp: model(inp, training=False), reduce_retracing=True)
    for _ in range(20):
        serve(xt)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        serve(xt).numpy()
        times.append(time.perf_counter() - t0)
    return float(np.median(times) * 1e3)


def save(model, path: str | Path) -> None:
    model.save(path)


def load(path: str | Path, name: str = "", n_features: int = 0, window: int = 0, cfg: dict | None = None):
    return keras.models.load_model(path)
