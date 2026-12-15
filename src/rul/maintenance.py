"""Cost-aware predictive maintenance: turn RUL predictions into replacement decisions and score them.

Setting (per engine, run to failure)
------------------------------------
- Every cycle the monitoring system reports a *conservative* RUL estimate L_t (a point prediction,
  or the lower end of an interval).
- Ordering a replacement takes ``lead`` cycles (parts, hangar slot). A policy therefore triggers at the
  first cycle where L_t <= lead, and the engine is replaced ``lead`` cycles later.
- If the engine fails before that (true RUL at trigger < lead), or the policy never triggers, it is an
  **unscheduled failure**: cost ``c_fail``.
- Otherwise it is a **planned replacement**: cost ``c_plan`` plus ``c_cycle`` for every cycle of useful
  life thrown away (true RUL at replacement).

Baselines
---------
- **Fixed interval** (classic time-based maintenance): replace every engine at the same age A,
  with A chosen to minimise cost on the calibration engines' known lifetimes.
- **Oracle**: knows the true RUL; replaces exactly at failure, cost ``c_plan`` per engine.

Every predictive policy has one knob (a safety margin, a z-value or a conformal alpha) tuned on
calibration engines and then evaluated on held-out engines, so the comparison is fair.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Costs:
    c_fail: float = 10.0  # unscheduled failure (in units of a planned replacement)
    c_plan: float = 1.0  # planned replacement
    c_cycle: float = 1.0 / 200  # value of one cycle of life (~1/mean life of a C-MAPSS engine)
    lead: int = 10  # cycles between ordering and performing a replacement


def simulate(unit: np.ndarray, cycle: np.ndarray, rul_true: np.ndarray, bound: np.ndarray, costs: Costs) -> dict:
    """Run the threshold policy on every engine. Arrays are per window (any order); returns totals."""
    n_fail, wasted, total = 0, [], 0.0
    for u in np.unique(unit):
        k = unit == u
        order = np.argsort(cycle[k])
        r, b = rul_true[k][order], bound[k][order]
        hit = np.flatnonzero(b <= costs.lead)
        if len(hit) == 0 or r[hit[0]] < costs.lead:
            n_fail += 1
            total += costs.c_fail
        else:
            waste = float(r[hit[0]] - costs.lead)
            wasted.append(waste)
            total += costs.c_plan + costs.c_cycle * waste
    n = len(np.unique(unit))
    return {"cost_per_engine": total / n, "failure_rate": n_fail / n,
            "mean_wasted_cycles": float(np.mean(wasted)) if wasted else float("nan"), "engines": n}


def fixed_interval_cost(lifetimes: np.ndarray, age: float, costs: Costs) -> dict:
    """Replace at a fixed age. lifetimes = total cycles to failure of each engine."""
    lifetimes = np.asarray(lifetimes, float)
    fail = lifetimes <= age
    waste = np.where(fail, 0.0, lifetimes - age)
    total = np.where(fail, costs.c_fail, costs.c_plan + costs.c_cycle * waste)
    return {"cost_per_engine": float(total.mean()), "failure_rate": float(fail.mean()),
            "mean_wasted_cycles": float(waste[~fail].mean()) if (~fail).any() else float("nan"),
            "engines": len(lifetimes)}


def best_fixed_age(lifetimes: np.ndarray, costs: Costs) -> float:
    """Cost-optimal replacement age on known lifetimes (grid search over integer ages)."""
    ages = np.arange(1, int(np.max(lifetimes)) + 1)
    return float(ages[np.argmin([fixed_interval_cost(lifetimes, a, costs)["cost_per_engine"] for a in ages])])


def tune(param_grid, make_bound, unit, cycle, rul_true, costs: Costs) -> float:
    """Pick the policy knob that minimises cost on calibration engines."""
    res = [simulate(unit, cycle, rul_true, make_bound(p), costs)["cost_per_engine"] for p in param_grid]
    return param_grid[int(np.argmin(res))]
