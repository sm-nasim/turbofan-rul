"""TensorFlow / Keras denoiser for the conditional diffusion forecaster (twin of diffusion_torch.py)."""

from __future__ import annotations

import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import keras  # noqa: E402
import numpy as np  # noqa: E402
import tensorflow as tf  # noqa: E402
from keras import layers  # noqa: E402

from .diffusion import cosine_alpha_bar, training_batch  # noqa: E402

NAME = "tensorflow"
EXT = ".keras"


def build(n_features: int, cfg: dict, window: int, horizon: int) -> keras.Model:
    """Dilated residual 1D-conv net over [past ; noisy future] with a mask channel and step embedding."""
    d = cfg["diffusion"]
    hidden = d["hidden"]
    past = keras.Input((window, n_features), name="past")
    noisy = keras.Input((horizon, n_features), name="noisy")
    temb = keras.Input((d["emb_dim"],), name="temb")
    seq = layers.Concatenate(axis=1)([past, noisy])
    mask = np.concatenate([np.zeros(window), np.ones(horizon)]).astype("float32")[None, :, None]
    mask_t = layers.Lambda(lambda s: tf.tile(tf.constant(mask), [tf.shape(s)[0], 1, 1]))(seq)
    h = layers.Conv1D(hidden, 3, padding="same")(layers.Concatenate(axis=-1)([seq, mask_t]))
    e = layers.Dense(hidden)(layers.Dense(hidden, activation="silu")(temb))
    e = layers.Reshape((1, hidden))(e)
    for dil in d["dilations"]:
        h = h + layers.Activation("silu")(layers.Conv1D(hidden, 3, padding="same", dilation_rate=dil)(h + e))
    out = layers.Conv1D(n_features, 1, kernel_initializer="zeros")(h)
    out = layers.Cropping1D((window, 0))(out)
    return keras.Model([past, noisy, temb], out, name="denoiser")


def fit(past: np.ndarray, future: np.ndarray, cfg: dict, seed: int, verbose: bool = True):
    d = cfg["diffusion"]
    keras.utils.set_random_seed(seed)
    rng = np.random.default_rng(seed)
    model = build(past.shape[-1], cfg, past.shape[1], future.shape[1])
    opt = keras.optimizers.Adam(d["lr"])
    ab = cosine_alpha_bar(d["T"])

    @tf.function(reduce_retracing=True)
    def step(p, x, te, eps):
        with tf.GradientTape() as tape:
            loss = tf.reduce_mean((model([p, x, te], training=True) - eps) ** 2)
        grads = tape.gradient(loss, model.trainable_variables)
        opt.apply_gradients(zip(grads, model.trainable_variables, strict=True))
        return loss

    n, bs = len(past), d["batch_size"]
    start, hist = time.perf_counter(), []
    for epoch in range(1, d["epochs"] + 1):
        perm, tot = rng.permutation(n), 0.0
        for k in range(0, n, bs):
            i = perm[k : k + bs]
            batch = training_batch(past[i], future[i], ab, d["emb_dim"], rng)
            tot += float(step(*[tf.constant(b) for b in batch])) * len(i)
        hist.append(tot / n)
        if verbose:
            print(f"  [tf-diff]    epoch {epoch:3d}  loss {hist[-1]:.4f}", flush=True)
    return model, {"train_time_s": time.perf_counter() - start, "loss": hist}


def eps_fn(model: keras.Model, batch: int = 4096):
    @tf.function(reduce_retracing=True)
    def f(p, x, te):
        return model([p, x, te], training=False)

    def run(past, noisy, temb):
        out = [f(tf.constant(past[k : k + batch]), tf.constant(noisy[k : k + batch]),
                 tf.constant(temb[k : k + batch])).numpy() for k in range(0, len(past), batch)]
        return np.concatenate(out)

    return run


def save(model, path) -> None:
    model.save_weights(str(path).replace(".keras", ".weights.h5"))


def load(path, n_features: int, cfg: dict, window: int, horizon: int) -> keras.Model:
    m = build(n_features, cfg, window, horizon)
    m.load_weights(str(path).replace(".keras", ".weights.h5"))
    return m
