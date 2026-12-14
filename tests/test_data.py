from pathlib import Path

import numpy as np
import pytest

from rul.data import (
    Preprocessor,
    add_test_rul,
    add_train_rul,
    last_windows,
    make_windows,
    prepare,
    split_units,
)

SENSORS = ["s2", "s3", "s4"]


def test_train_rul_counts_down_to_zero_and_is_capped(fake_fleet):
    df = add_train_rul(fake_fleet, max_rul=30)
    for _, g in df.groupby("unit"):
        assert g["rul"].iloc[-1] == 0
        assert g["rul"].max() <= 30
        assert np.all(np.diff(g["rul"].to_numpy()) <= 0)
    uncapped = add_train_rul(fake_fleet, max_rul=None)
    assert uncapped.query("unit == 4")["rul"].iloc[0] == 59  # 60 cycles -> 59 left after the first


def test_test_rul_matches_end_of_series_value(fake_fleet):
    rul_end = np.arange(6, dtype=np.float32) * 10
    df = add_test_rul(fake_fleet, rul_end, max_rul=None)
    last = df.sort_values("cycle").groupby("unit").tail(1).sort_values("unit")
    np.testing.assert_allclose(last["rul"], rul_end)


def test_split_is_by_engine_and_deterministic():
    units = np.arange(1, 101)
    tr, va = split_units(units, 0.2, seed=1)
    assert len(va) == 20 and len(tr) == 80
    assert not set(tr) & set(va)
    tr2, va2 = split_units(units, 0.2, seed=1)
    assert (va == va2).all()


def test_preprocessor_normalises_per_condition_and_roundtrips(fake_fleet, tmp_path):
    pre = Preprocessor(sensors=SENSORS, n_conditions=2).fit(fake_fleet)
    out = pre.transform(fake_fleet)
    assert set(out["condition"]) == {0, 1}
    for _, g in out.groupby("condition"):  # each condition is z-scored on its own
        np.testing.assert_allclose(g[SENSORS].mean(), 0, atol=1e-5)
        np.testing.assert_allclose(g[SENSORS].std(ddof=0), 1, atol=1e-5)

    pre.save(tmp_path / "pre.json")
    again = Preprocessor.load(tmp_path / "pre.json").transform(fake_fleet)
    np.testing.assert_allclose(again[SENSORS], out[SENSORS], atol=1e-6)


def test_windows_shapes_labels_and_padding(fake_fleet):
    df = add_train_rul(fake_fleet, None)
    X, y, units = make_windows(df, SENSORS, window=30)
    lengths = df.groupby("unit").size()
    expected = sum(max(n - 30 + 1, 1) for n in lengths)
    assert X.shape == (expected, 30, 3) and y.shape == (expected,) and units.shape == (expected,)
    # the label is the RUL at the last cycle in the window: each engine's final window has RUL 0
    for u in lengths.index:
        assert y[units == u][-1] == 0
    # engine 3 has only 25 cycles -> one window, front-padded with its first row
    x3 = X[units == 3]
    assert x3.shape[0] == 1
    first = df.query("unit == 3")[SENSORS].iloc[0].to_numpy(np.float32)
    np.testing.assert_allclose(x3[0, :6], np.tile(first, (6, 1)))

    Xl, ul = last_windows(df, SENSORS, window=30)
    assert Xl.shape == (6, 30, 3) and list(ul) == [1, 2, 3, 4, 5, 6]


DATA = Path("data/CMAPSS/train_FD001.txt")


@pytest.mark.slow
@pytest.mark.skipif(not DATA.exists(), reason="dataset not downloaded")
def test_prepare_real_fd001(cfg):
    d = prepare("FD001", cfg)
    assert d.X_test.shape == (100, cfg["data"]["window"], len(cfg["data"]["sensors"]))
    assert d.y_train.max() == cfg["data"]["max_rul"]
    assert not np.isnan(d.X_train).any()
