"""Point and interval metrics."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ArrayLike = np.ndarray | list[float]


def rmse(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def mae(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    return float(mean_absolute_error(y_true, y_pred))


def r2(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    return float(r2_score(y_true, y_pred))


def nasa_score(y_true: ArrayLike, y_pred: ArrayLike) -> float:
    """PHM08 scoring function; late predictions (pred > true) cost more."""
    d = np.asarray(y_pred, dtype=float) - np.asarray(y_true, dtype=float)
    penalty = np.where(d < 0, np.exp(-d / 13.0) - 1.0, np.exp(d / 10.0) - 1.0)
    return float(np.sum(penalty))


def coverage(y_true: ArrayLike, lo: ArrayLike, hi: ArrayLike) -> float:
    y = np.asarray(y_true, dtype=float)
    return float(np.mean((y >= np.asarray(lo)) & (y <= np.asarray(hi))))


def mean_width(lo: ArrayLike, hi: ArrayLike) -> float:
    return float(np.mean(np.asarray(hi, dtype=float) - np.asarray(lo, dtype=float)))


def point_metrics(y_true: ArrayLike, y_pred: ArrayLike) -> dict[str, float]:
    return {
        "rmse": rmse(y_true, y_pred),
        "mae": mae(y_true, y_pred),
        "r2": r2(y_true, y_pred),
        "nasa_score": nasa_score(y_true, y_pred),
    }


def interval_metrics(
    y_true: ArrayLike, lo: ArrayLike, hi: ArrayLike
) -> dict[str, float]:
    return {
        "coverage": coverage(y_true, lo, hi),
        "mean_width": mean_width(lo, hi),
    }
