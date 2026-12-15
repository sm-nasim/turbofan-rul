"""Both frameworks: models build, have matching sizes, train, save/load, and give MC-dropout spread."""

from types import SimpleNamespace

import numpy as np
import pytest

from rul.runner import MODELS, get_backend

WINDOW, N_FEAT = 30, 14


@pytest.fixture(scope="module")
def tiny_data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(96, WINDOW, N_FEAT)).astype(np.float32)
    y = (X[:, -1, 0] * 10 + 60).astype(np.float32)
    return SimpleNamespace(X_train=X[:64], y_train=y[:64], X_val=X[64:], y_val=y[64:], n_features=N_FEAT)


@pytest.mark.parametrize("name", MODELS)
def test_architectures_match_across_frameworks(cfg, name):
    import torch

    from rul import tf_models, torch_models

    tm = torch_models.build_model(name, N_FEAT, WINDOW, cfg)
    km = tf_models.build_model(name, N_FEAT, WINDOW, cfg)
    x = np.zeros((5, WINDOW, N_FEAT), np.float32)
    assert tuple(tm(torch.from_numpy(x)).shape) == (5,)
    assert tuple(km(x).shape) == (5,)
    n_t, n_k = torch_models.count_params(tm), km.count_params()
    if name == "lstm":
        # PyTorch keeps two bias vectors per LSTM layer (b_ih, b_hh), Keras one: 2 layers x 4*64 extra.
        assert n_t - n_k == 2 * 4 * cfg["models"]["lstm"]["hidden"]
    else:
        assert n_t == n_k


@pytest.mark.parametrize("framework", ["pytorch", "tensorflow"])
def test_fit_predict_save_load_and_mc_dropout(cfg, tiny_data, framework, tmp_path):
    be = get_backend(framework)
    model, history, info = be.fit("cnn", tiny_data, cfg, seed=0, verbose=False)
    assert len(history) == info["epochs_run"] <= cfg["train"]["epochs"]

    pred = be.predict(model, tiny_data.X_val)
    assert pred.shape == (32,) and np.isfinite(pred).all()

    path = tmp_path / f"m{be.EXT}"
    be.save(model, path)
    again = be.load(path, "cnn", N_FEAT, WINDOW, cfg)
    np.testing.assert_allclose(be.predict(again, tiny_data.X_val), pred, rtol=1e-5, atol=1e-4)

    mc = be.predict_mc(model, tiny_data.X_val, samples=8)
    assert mc.shape == (8, 32)
    assert mc.std(0).mean() > 0  # dropout is really active


def test_tf_unrolled_lstm_is_numerically_identical(cfg):
    """The TFLite export relies on an unrolled LSTM twin giving the same outputs."""
    from rul.tf_models import build_model

    m = build_model("lstm", N_FEAT, WINDOW, cfg)
    u = build_model("lstm", N_FEAT, WINDOW, cfg, unroll=True)
    u.set_weights(m.get_weights())
    x = np.random.default_rng(1).normal(size=(4, WINDOW, N_FEAT)).astype(np.float32)
    np.testing.assert_allclose(u(x).numpy(), m(x).numpy(), atol=1e-4)


@pytest.mark.parametrize("framework", ["pytorch", "tensorflow"])
def test_quantile_model_trains_and_reloads(cfg, tiny_data, framework, tmp_path):
    be = get_backend(framework)
    qs = [0.05, 0.5, 0.95]
    model, _, _ = be.fit("lstm", tiny_data, cfg, seed=0, verbose=False, quantiles=qs)
    pred = be.predict(model, tiny_data.X_val)
    assert pred.shape == (32, 3)
    path = tmp_path / f"q{be.EXT}"
    be.save(model, path)
    again = be.load(path, "lstm", N_FEAT, WINDOW, cfg, n_outputs=3)
    np.testing.assert_allclose(be.predict(again, tiny_data.X_val), pred, rtol=1e-5, atol=1e-4)
