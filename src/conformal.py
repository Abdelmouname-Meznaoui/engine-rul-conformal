"""Split conformal prediction for RUL, including a Mondrian variant."""
from __future__ import annotations

import math

import numpy as np

ArrayLike = np.ndarray | list[float]


def conformal_quantile(scores: ArrayLike, alpha: float) -> float:
    """Finite-sample split-conformal quantile of nonconformity scores.

    Uses the (ceil((n+1)(1-alpha)))-th smallest score. For tiny calibration
    sets the required rank can exceed n, in which case the interval is
    unbounded (inf); callers should report that honestly.
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha must be in (0, 1)")
    values = np.sort(np.asarray(scores, dtype=float))
    n = values.size
    if n == 0:
        raise ValueError("empty calibration set")
    rank = math.ceil((n + 1) * (1.0 - alpha))
    if rank > n:
        return math.inf
    return float(values[rank - 1])


def absolute_residuals(y_true: ArrayLike, y_pred: ArrayLike) -> np.ndarray:
    return np.abs(np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float))


def bin_index(values: ArrayLike, edges: list[float]) -> np.ndarray:
    """Assign values to bins defined by sorted edges (right-open intervals)."""
    values = np.asarray(values, dtype=float)
    inner = np.asarray(edges[1:-1], dtype=float)
    return np.digitize(values, inner, right=False)


def fit_mondrian(
    y_true: ArrayLike,
    y_pred: ArrayLike,
    edges: list[float],
    alpha: float,
    global_fallback: bool = True,
) -> dict[int, float]:
    """One conformal quantile per predicted-RUL bin.

    With few calibration points a bin can be too small to support the
    requested level (the finite-sample quantile is infinite). If
    ``global_fallback`` is set, such bins use the pooled quantile instead;
    per-bin coverage is then no longer guaranteed and must be reported.
    """
    scores = absolute_residuals(y_true, y_pred)
    bins = bin_index(y_pred, edges)
    global_q = conformal_quantile(scores, alpha) if global_fallback else math.inf
    out: dict[int, float] = {}
    for b in range(len(edges) - 1):
        mask = bins == b
        if mask.any():
            q = conformal_quantile(scores[mask], alpha)
            out[b] = q if math.isfinite(q) else global_q
    return out


def predict_interval(
    y_pred: ArrayLike, q: float, y_min: float = 0.0
) -> tuple[np.ndarray, np.ndarray]:
    pred = np.asarray(y_pred, dtype=float)
    return np.clip(pred - q, y_min, None), pred + q


def predict_mondrian(
    y_pred: ArrayLike,
    quantiles: dict[int, float],
    edges: list[float],
    alpha: float,
    fallback_scores: ArrayLike,
    y_min: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-bin intervals; bins without calibration data use the global q."""
    pred = np.asarray(y_pred, dtype=float)
    bins = bin_index(pred, edges)
    global_q = conformal_quantile(fallback_scores, alpha)
    lo = np.empty_like(pred)
    hi = np.empty_like(pred)
    for b in range(len(edges) - 1):
        mask = bins == b
        if not mask.any():
            continue
        q = quantiles.get(b, global_q)
        lo[mask], hi[mask] = predict_interval(pred[mask], q, y_min=y_min)
    return lo, hi
