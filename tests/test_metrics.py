import math

import numpy as np

from rul.metrics import calibration_scale, interval_metrics, nasa_score, rmse


def test_rmse():
    assert rmse([0, 0], [3, 4]) == math.sqrt(12.5)
    assert rmse([1, 2, 3], [1, 2, 3]) == 0


def test_nasa_score_penalises_late_predictions_more():
    true = np.array([50.0])
    late, early = nasa_score(true, true + 10), nasa_score(true, true - 10)
    assert math.isclose(late, math.e - 1)
    assert math.isclose(early, math.exp(10 / 13) - 1)
    assert late > early > 0
    assert nasa_score(true, true) == 0


def test_interval_metrics_coverage():
    y = np.zeros(1000)
    m = interval_metrics(y, mean=np.zeros(1000), std=np.ones(1000))
    assert m["picp"] == 1.0
    assert math.isclose(m["mpiw"], 2 * 1.96)
    shifted = interval_metrics(y, mean=np.full(1000, 5.0), std=np.ones(1000))
    assert shifted["picp"] == 0.0


def test_calibration_scale_restores_coverage():
    rng = np.random.default_rng(0)
    y = rng.normal(0, 3.0, 5000)  # true spread 3, but the model claims std 1
    mean, std = np.zeros_like(y), np.ones_like(y)
    assert interval_metrics(y, mean, std)["picp"] < 0.6
    k = calibration_scale(y, mean, std)
    assert 2.8 < k < 3.2
    assert abs(interval_metrics(y, mean, k * std)["picp"] - 0.95) < 0.01
