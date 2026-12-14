import numpy as np
import pandas as pd
import pytest
import yaml

from rul.data import COLUMNS, OP_COLS, SENSOR_COLS


@pytest.fixture
def cfg():
    with open("configs/default.yaml") as f:
        c = yaml.safe_load(f)
    c["train"]["epochs"] = 2  # keep tests fast
    return c


@pytest.fixture
def fake_fleet():
    """Small synthetic fleet in raw C-MAPSS layout: 6 engines, 2 operating conditions, a linear fault trend."""
    rng = np.random.default_rng(0)
    rows = []
    for unit, length in zip(range(1, 7), [40, 55, 25, 60, 35, 50], strict=True):
        for cyc in range(1, length + 1):
            cond = rng.integers(2)
            ops = [cond * 20.0, cond * 0.7, 100.0 - 40 * cond]
            wear = cyc / length
            sensors = 100 + 50 * cond + 5 * wear + rng.normal(0, 0.5, len(SENSOR_COLS))
            rows.append([unit, cyc, *ops, *sensors])
    df = pd.DataFrame(rows, columns=COLUMNS)
    return df.astype({"unit": int, "cycle": int, **{c: float for c in OP_COLS}})
