"""Framework-agnostic data pipeline for NASA C-MAPSS.

Everything here is NumPy/pandas only, so the PyTorch and TensorFlow models are
trained on exactly the same arrays.

Steps
-----
1. Load the raw space-separated text files.
2. Label training rows with RUL = (last cycle of the engine) - (cycle), capped
   at ``max_rul`` (the usual piece-wise linear target: an engine is considered
   "healthy" until degradation becomes visible).
3. Identify the operating condition of every row (1 condition in FD001/FD003,
   6 in FD002/FD004) by nearest-centroid assignment on the 3 operating settings.
4. Z-score each sensor *per operating condition*, using training statistics only.
5. Cut sliding windows of ``window`` cycles. Engines shorter than the window are
   front-padded with their first row.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

OP_COLS = ["op1", "op2", "op3"]
SENSOR_COLS = [f"s{i}" for i in range(1, 22)]
COLUMNS = ["unit", "cycle", *OP_COLS, *SENSOR_COLS]
SUBSETS = ("FD001", "FD002", "FD003", "FD004")
N_CONDITIONS = {"FD001": 1, "FD002": 6, "FD003": 1, "FD004": 6}


# --------------------------------------------------------------------------- #
# Loading and labelling
# --------------------------------------------------------------------------- #
def read_cmapss_file(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path, sep=r"\s+", header=None, names=COLUMNS)
    return df.astype({"unit": int, "cycle": int})


def load_subset(data_dir: str | Path, subset: str) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Return (train_df, test_df, true_test_rul) for one subset."""
    if subset not in SUBSETS:
        raise ValueError(f"subset must be one of {SUBSETS}, got {subset!r}")
    data_dir = Path(data_dir)
    train = read_cmapss_file(data_dir / f"train_{subset}.txt")
    test = read_cmapss_file(data_dir / f"test_{subset}.txt")
    rul = np.loadtxt(data_dir / f"RUL_{subset}.txt", dtype=np.float32).reshape(-1)
    return train, test, rul


def add_train_rul(df: pd.DataFrame, max_rul: float | None) -> pd.DataFrame:
    """Add a ``rul`` column for run-to-failure trajectories."""
    out = df.copy()
    last = out.groupby("unit")["cycle"].transform("max")
    out["rul"] = (last - out["cycle"]).astype(np.float32)
    if max_rul is not None:
        out["rul"] = out["rul"].clip(upper=max_rul)
    return out


def add_test_rul(df: pd.DataFrame, rul_at_end: np.ndarray, max_rul: float | None) -> pd.DataFrame:
    """Add a per-row ``rul`` column to the test set using the provided end-of-series RUL."""
    out = df.copy()
    units = np.sort(out["unit"].unique())
    end = pd.Series(rul_at_end, index=units)
    last = out.groupby("unit")["cycle"].transform("max")
    out["rul"] = (out["unit"].map(end) + last - out["cycle"]).astype(np.float32)
    if max_rul is not None:
        out["rul"] = out["rul"].clip(upper=max_rul)
    return out


def split_units(units: np.ndarray, val_fraction: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Split engine ids (not rows!) so no engine leaks into both train and validation."""
    rng = np.random.default_rng(seed)
    units = np.array(sorted(units))
    rng.shuffle(units)
    n_val = max(1, int(round(len(units) * val_fraction)))
    return np.sort(units[n_val:]), np.sort(units[:n_val])


# --------------------------------------------------------------------------- #
# Preprocessing (fit on train only; serialisable to JSON for deployment)
# --------------------------------------------------------------------------- #
@dataclass
class Preprocessor:
    sensors: list[str]
    n_conditions: int = 1
    op_mean: np.ndarray | None = None
    op_std: np.ndarray | None = None
    centroids: np.ndarray | None = None  # (n_conditions, 3) in standardised op space
    mean: np.ndarray | None = None  # (n_conditions, n_sensors)
    std: np.ndarray | None = None
    fitted: bool = field(default=False, repr=False)

    def _scaled_ops(self, df: pd.DataFrame) -> np.ndarray:
        return (df[OP_COLS].to_numpy(np.float64) - self.op_mean) / self.op_std

    def conditions(self, df: pd.DataFrame) -> np.ndarray:
        """Assign each row to its nearest operating-condition centroid."""
        if self.n_conditions == 1:
            return np.zeros(len(df), dtype=int)
        ops = self._scaled_ops(df)
        dist = ((ops[:, None, :] - self.centroids[None, :, :]) ** 2).sum(-1)
        return dist.argmin(1)

    def fit(self, df: pd.DataFrame, seed: int = 0) -> Preprocessor:
        ops = df[OP_COLS].to_numpy(np.float64)
        self.op_mean = ops.mean(0)
        self.op_std = ops.std(0) + 1e-8
        if self.n_conditions > 1:
            from sklearn.cluster import KMeans

            km = KMeans(n_clusters=self.n_conditions, n_init=10, random_state=seed)
            km.fit(self._scaled_ops(df))
            # Sort centroids for a deterministic, human-readable condition order.
            order = np.lexsort(km.cluster_centers_.T[::-1])
            self.centroids = km.cluster_centers_[order]
        else:
            self.centroids = np.zeros((1, 3))
        cond = self.conditions(df)
        x = df[self.sensors].to_numpy(np.float64)
        self.mean = np.stack([x[cond == c].mean(0) for c in range(self.n_conditions)])
        std = np.stack([x[cond == c].std(0) for c in range(self.n_conditions)])
        self.std = np.where(std < 1e-8, 1.0, std)  # constant sensors -> leave centred at 0
        self.fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        if not self.fitted:
            raise RuntimeError("Preprocessor.fit must be called first")
        out = df.copy()
        cond = self.conditions(df)
        x = df[self.sensors].to_numpy(np.float64)
        out[self.sensors] = ((x - self.mean[cond]) / self.std[cond]).astype(np.float32)
        out["condition"] = cond
        return out

    # -- persistence -------------------------------------------------------- #
    def to_dict(self) -> dict:
        arrays = ("op_mean", "op_std", "centroids", "mean", "std")
        return {
            "sensors": self.sensors,
            "n_conditions": self.n_conditions,
            **{k: np.asarray(getattr(self, k)).tolist() for k in arrays},
        }

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=1))

    @classmethod
    def load(cls, path: str | Path) -> Preprocessor:
        d = json.loads(Path(path).read_text())
        p = cls(sensors=d["sensors"], n_conditions=d["n_conditions"])
        for k in ("op_mean", "op_std", "centroids", "mean", "std"):
            setattr(p, k, np.asarray(d[k], dtype=np.float64))
        p.fitted = True
        return p


# --------------------------------------------------------------------------- #
# Windowing
# --------------------------------------------------------------------------- #
def _pad_front(x: np.ndarray, window: int) -> np.ndarray:
    if len(x) >= window:
        return x
    pad = np.repeat(x[:1], window - len(x), axis=0)
    return np.concatenate([pad, x], axis=0)


def make_windows(
    df: pd.DataFrame, features: list[str], window: int, label: str | None = "rul"
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """All sliding windows (stride 1). Returns X (N, window, F), y (N,), unit id (N,).

    The label of a window is the RUL at its *last* cycle.
    """
    xs, ys, us = [], [], []
    for unit, g in df.sort_values(["unit", "cycle"]).groupby("unit", sort=True):
        x = _pad_front(g[features].to_numpy(np.float32), window)
        n = len(x) - window + 1
        idx = np.arange(window)[None, :] + np.arange(n)[:, None]
        xs.append(x[idx])
        if label is not None:
            y = g[label].to_numpy(np.float32)
            ys.append(y[-n:])
        us.append(np.full(n, unit))
    X = np.concatenate(xs)
    y = np.concatenate(ys) if label is not None else None
    return X, y, np.concatenate(us)


def last_windows(df: pd.DataFrame, features: list[str], window: int) -> tuple[np.ndarray, np.ndarray]:
    """One window per engine ending at its last observed cycle (the test-set protocol)."""
    xs, us = [], []
    for unit, g in df.sort_values(["unit", "cycle"]).groupby("unit", sort=True):
        x = _pad_front(g[features].to_numpy(np.float32), window)
        xs.append(x[-window:])
        us.append(unit)
    return np.stack(xs), np.array(us)


# --------------------------------------------------------------------------- #
# One-call convenience
# --------------------------------------------------------------------------- #
@dataclass
class Prepared:
    subset: str
    X_train: np.ndarray
    y_train: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray  # true RUL capped at max_rul (same scale as the training target)
    y_test_raw: np.ndarray  # true RUL exactly as NASA provides it
    test_units: np.ndarray
    preprocessor: Preprocessor
    test_df: pd.DataFrame  # normalised test frame with per-row RUL (for trajectory plots)

    @property
    def n_features(self) -> int:
        return self.X_train.shape[-1]


def prepare(subset: str, cfg: dict, seed: int | None = None) -> Prepared:
    d = cfg["data"]
    seed = cfg["train"]["seed"] if seed is None else seed
    sensors = list(d["sensors"])
    window, max_rul = int(d["window"]), float(d["max_rul"])

    train_raw, test_raw, rul_end = load_subset(d["dir"], subset)
    train = add_train_rul(train_raw, max_rul)

    # Validation split is by engine and fixed (it does not change with the model seed).
    tr_units, va_units = split_units(train["unit"].unique(), d["val_fraction"], cfg["train"]["seed"])
    tr_df, va_df = train[train.unit.isin(tr_units)], train[train.unit.isin(va_units)]

    pre = Preprocessor(sensors=sensors, n_conditions=N_CONDITIONS[subset]).fit(tr_df, seed=seed)
    tr_df, va_df = pre.transform(tr_df), pre.transform(va_df)
    test = pre.transform(add_test_rul(test_raw, rul_end, max_rul))

    X_tr, y_tr, _ = make_windows(tr_df, sensors, window)
    X_va, y_va, _ = make_windows(va_df, sensors, window)
    X_te, units = last_windows(test, sensors, window)

    return Prepared(
        subset=subset,
        X_train=X_tr,
        y_train=y_tr,
        X_val=X_va,
        y_val=y_va,
        X_test=X_te,
        y_test=np.minimum(rul_end, max_rul).astype(np.float32),
        y_test_raw=rul_end.astype(np.float32),
        test_units=units,
        preprocessor=pre,
        test_df=test,
    )
