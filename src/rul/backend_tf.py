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
    def __init__(self, verbose: bool, sqrt: bool = True):
        super().__init__()
        self.rows, self.verbose, self.sqrt = [], verbose, sqrt

    def on_epoch_begin(self, epoch, logs=None):
        self._t0 = time.perf_counter()

    def on_epoch_end(self, epoch, logs=None):
        f = (lambda v: float(v) ** 0.5) if self.sqrt else float  # RMSE for MSE models, raw pinball otherwise
        row = {"epoch": epoch + 1, "train_rmse": f(logs["loss"]), "val_rmse": f(logs["val_loss"]),
               "epoch_time_s": time.perf_counter() - self._t0}
        self.rows.append(row)
        if self.verbose:
            print(f"  [tf]    epoch {row['epoch']:3d}  train {row['train_rmse']:.2f}  val {row['val_rmse']:.2f}")


def pinball_loss(quantiles):
    """Quantile (pinball) loss averaged over quantiles; pred (B, k), y (B,)."""
    q = tf.constant(quantiles, dtype=tf.float32)

    def loss(y, pred):
        diff = tf.reshape(tf.cast(y, tf.float32), (-1, 1)) - pred
        return tf.reduce_mean(tf.maximum(q * diff, (q - 1) * diff))

    return loss


def fit(name: str, data, cfg: dict, seed: int, verbose: bool = True, quantiles=None):
    """Train with Adam and early stopping on validation loss (best weights restored).

    Loss is MSE for point models, or the pinball loss when ``quantiles`` (e.g. [0.05, 0.5, 0.95]) is given.
    """
    t = cfg["train"]
    set_seed(seed)
    n_out = len(quantiles) if quantiles else 1
    model = build_model(name, data.n_features, data.X_train.shape[1], cfg, n_outputs=n_out)
    model.compile(optimizer=keras.optimizers.Adam(t["lr"]), loss=pinball_loss(quantiles) if quantiles else "mse")
    log = _EpochLog(verbose, sqrt=not quantiles)
    stop = keras.callbacks.EarlyStopping(monitor="val_loss", patience=t["patience"], restore_best_weights=True)
    start = time.perf_counter()
    model.fit(data.X_train, data.y_train, batch_size=t["batch_size"], epochs=t["epochs"],
              validation_data=(data.X_val, data.y_val), shuffle=True, callbacks=[log, stop], verbose=0)
    rows = log.rows
    info = {"train_time_s": time.perf_counter() - start, "epochs_run": len(rows),
            "best_epoch": int(np.argmin([r["val_rmse"] for r in rows]) + 1), "params": int(model.count_params())}
    return model, pd.DataFrame(rows), info


def _flat(out) -> np.ndarray:
    out = np.asarray(out)
    return out.reshape(-1) if out.ndim == 1 or out.shape[-1] == 1 else out


def predict(model, X: np.ndarray) -> np.ndarray:
    return _flat(model.predict(X, batch_size=1024, verbose=0))


def predict_mc(model, X: np.ndarray, samples: int, seed: int = 0) -> np.ndarray:
    """MC-dropout: call the model with ``training=True`` so Dropout stays active. Returns (samples, N)."""
    tf.random.set_seed(seed)
    Xt = tf.convert_to_tensor(X)
    return np.stack([_flat(model(Xt, training=True).numpy()) for _ in range(samples)])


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


def load(path: str | Path, name: str = "", n_features: int = 0, window: int = 0, cfg: dict | None = None,
         n_outputs: int = 1):
    # compile=False: inference only, and quantile models use a custom loss that need not be deserialised.
    return keras.models.load_model(path, compile=False)


def fit_physics(name: str, data, cfg: dict, seed: int, verbose: bool = True):
    """Physics-consistent training on consecutive-window pairs; same loss as backend_torch.fit_physics."""
    t, ph = cfg["train"], cfg["physics"]
    set_seed(seed)
    model = build_model(name, data.n_features, data.X_train.shape[1], cfg)
    opt = keras.optimizers.Adam(t["lr"])
    X, y = tf.constant(data.X_train), tf.constant(data.y_train)
    tr_idx, va_idx = data.pairs("train"), data.pairs("val")
    lam_d, lam_m = float(ph["lam_deriv"]), float(ph["lam_mono"])

    def loss_fn(pa, pb, ya, yb):
        mse = tf.reduce_mean((pa - ya) ** 2)
        deriv = tf.reduce_mean(((pb - pa) - (yb - ya)) ** 2)
        mono = tf.reduce_mean(tf.nn.relu(pb - pa))
        return mse + lam_d * deriv + lam_m * mono, mse

    @tf.function(reduce_retracing=True)
    def step(i):
        xa, xb = tf.gather(X, i), tf.gather(X, i + 1)
        with tf.GradientTape() as tape:
            out = model(tf.concat([xa, xb], 0), training=True)
            n = tf.shape(i)[0]
            loss, mse = loss_fn(out[:n], out[n:], tf.gather(y, i), tf.gather(y, i + 1))
        grads = tape.gradient(loss, model.trainable_variables)
        opt.apply_gradients(zip(grads, model.trainable_variables, strict=True))
        return mse

    rng = np.random.default_rng(seed)
    best, best_w, wait, rows = float("inf"), None, 0, []
    start = time.perf_counter()
    bs = t["batch_size"] // 2
    for epoch in range(1, t["epochs"] + 1):
        e0 = time.perf_counter()
        perm = rng.permutation(tr_idx)
        total, n = 0.0, 0
        for k in range(0, len(perm), bs):
            i = perm[k : k + bs]
            total += float(step(tf.constant(i))) * len(i)
            n += len(i)
        p = predict(model, data.X_val)
        vl = float(loss_fn(p[va_idx], p[va_idx + 1], data.y_val[va_idx], data.y_val[va_idx + 1])[0])
        val_rmse = float(np.sqrt(np.mean((p - data.y_val) ** 2)))
        rows.append({"epoch": epoch, "train_rmse": (total / n) ** 0.5, "val_rmse": val_rmse, "val_loss": vl,
                     "epoch_time_s": time.perf_counter() - e0})
        if verbose:
            print(f"  [tf-phys]    epoch {epoch:3d}  train {rows[-1]['train_rmse']:.2f}  val {val_rmse:.2f}")
        if vl < best - 1e-6:
            best, best_w, wait = vl, model.get_weights(), 0
        else:
            wait += 1
            if wait >= t["patience"]:
                break
    model.set_weights(best_w)
    info = {"train_time_s": time.perf_counter() - start, "epochs_run": len(rows),
            "best_epoch": int(np.argmin([r["val_loss"] for r in rows]) + 1), "params": int(model.count_params())}
    return model, pd.DataFrame(rows), info
