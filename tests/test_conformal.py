import numpy as np

from rul import conformal as cp
from rul import maintenance as mt


def test_split_conformal_reaches_target_coverage():
    rng = np.random.default_rng(0)
    mu = rng.normal(size=4000)
    y = mu + rng.standard_t(3, size=4000) * 5  # heavy-tailed errors: Gaussian intervals would fail
    cal, test = slice(0, 2000), slice(2000, None)
    q = cp.conformal_quantile(cp.scores("absolute", y[cal], mu[cal]), alpha=0.1)
    lo, hi = cp.interval("absolute", mu[test], q)
    assert abs(cp.coverage_width(y[test], lo, hi)["coverage"] - 0.9) < 0.03


def test_conformal_quantile_finite_sample_rule():
    s = np.arange(1, 10, dtype=float)  # n = 9 -> k = ceil(10 * 0.9) = 9 -> largest score
    assert cp.conformal_quantile(s, 0.1) == 9
    assert cp.conformal_quantile(s, 0.05) == float("inf")  # too few points for 95%


def test_cqr_and_normalized_intervals_adapt():
    y = np.array([0.0, 10.0])
    q = np.array([[-1.0, 0.0, 1.0], [5.0, 10.0, 15.0]])
    lo, hi = cp.interval("cqr", q, 0.5)
    np.testing.assert_allclose(lo, [-1.5, 4.5])
    np.testing.assert_allclose(hi, [1.5, 15.5])
    lo, hi = cp.interval("normalized", y, 2.0, sigma=np.array([1.0, 3.0]))
    np.testing.assert_allclose(hi - lo, [4.0, 12.0])


def test_weighted_quantile_equals_split_quantile_for_uniform_weights():
    s = np.random.default_rng(1).exponential(size=500)
    qw = cp.weighted_quantile(s, np.ones(500), np.ones(3), alpha=0.1)
    assert np.allclose(qw, cp.conformal_quantile(s, 0.1))


def test_density_ratio_upweights_shifted_region():
    rng = np.random.default_rng(2)
    Xc = rng.normal(0, 1, size=(400, 30, 2)).astype(np.float32)
    Xt = rng.normal(1.5, 1, size=(400, 30, 2)).astype(np.float32)
    wc, wt = cp.density_ratio(Xc, Xt)
    assert wt.mean() > 1 > wc.mean()


def test_simulate_failure_and_planned_replacement():
    costs = mt.Costs(c_fail=10, c_plan=1, c_cycle=0.01, lead=10)
    cycle = np.arange(1, 51)
    rul = 50 - cycle  # fails at cycle 50
    unit = np.ones(50, int)
    # perfect bound: triggers when RUL == 10 -> replaced exactly at failure, no waste
    r = mt.simulate(unit, cycle, rul, rul.astype(float), costs)
    assert r["failure_rate"] == 0 and r["mean_wasted_cycles"] == 0 and r["cost_per_engine"] == 1
    # optimistic bound (+20): triggers too late -> failure
    assert mt.simulate(unit, cycle, rul, rul + 20.0, costs)["failure_rate"] == 1
    # pessimistic bound (-15): triggers 15 cycles early -> 15 wasted cycles
    r = mt.simulate(unit, cycle, rul, rul - 15.0, costs)
    assert r["mean_wasted_cycles"] == 15 and np.isclose(r["cost_per_engine"], 1.15)


def test_fixed_interval_optimum():
    costs = mt.Costs(c_fail=10, c_plan=1, c_cycle=0.01, lead=10)
    life = np.array([100, 110, 120, 130])
    age = mt.best_fixed_age(life, costs)
    assert age < 100  # replacing before the shortest life avoids every 10x failure
    assert mt.fixed_interval_cost(life, age, costs)["failure_rate"] == 0
