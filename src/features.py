"""Feature engineering: trailing-window sensor statistics."""
from __future__ import annotations

import numpy as np
import pandas as pd

STATS = ("last", "mean", "std", "slope")


def select_sensors(
    train_df: pd.DataFrame, candidates: list[str] | None = None, tol: float = 1e-12
) -> list[str]:
    """Drop sensors that are constant on the training engines."""
    candidates = candidates or [f"s{i}" for i in range(1, 22)]
    variances = train_df[candidates].var(ddof=0)
    return [name for name in candidates if float(variances[name]) > tol]


def feature_names(sensors: list[str]) -> list[str]:
    return [f"{sensor}_{stat}" for sensor in sensors for stat in STATS]


def _window_stats(values: np.ndarray, window: int) -> np.ndarray:
    """Return (n_rows, n_sensors, 4) statistics for trailing windows.

    The series is left-padded by repeating its first row, so every row gets a
    full-length window and the output aligns one-to-one with the input rows.
    """
    padded = np.pad(values, ((window - 1, 0), (0, 0)), mode="edge")
    windows = np.lib.stride_tricks.sliding_window_view(
        padded, window, axis=0
    )  # (n, n_sensors, window)

    last = windows[:, :, -1][:, :, None]
    mean = windows.mean(axis=2)[:, :, None]
    std = windows.std(axis=2)[:, :, None]
    t = np.arange(window, dtype=float)
    t_centered = t - t.mean()
    denom = float(np.sum(t_centered**2))
    slope = np.einsum("nsw,w->ns", windows, t_centered) / denom
    slope = slope[:, :, None]
    return np.concatenate([last, mean, std, slope], axis=2)


def build_windows(
    df: pd.DataFrame, sensors: list[str], window: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build one feature row per input row (trailing window ending there)."""
    if window < 2:
        raise ValueError("window must be >= 2")

    feature_blocks = []
    meta_blocks = []
    for _, group in df.groupby("engine", sort=True):
        group = group.sort_values("cycle")
        values = group[sensors].to_numpy(dtype=float)
        stats = _window_stats(values, window).reshape(len(group), -1)
        features = pd.DataFrame(stats, columns=feature_names(sensors))
        meta = group[["engine", "cycle"]].reset_index(drop=True)
        if "rul" in group.columns:
            meta["rul"] = group["rul"].to_numpy(dtype=float)
        feature_blocks.append(features)
        meta_blocks.append(meta)

    if not feature_blocks:
        raise ValueError("no rows to featurise")
    X = pd.concat(feature_blocks, ignore_index=True)
    meta = pd.concat(meta_blocks, ignore_index=True)
    return X, meta


def last_window_per_engine(
    X: pd.DataFrame, meta: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Keep the final observed window of every engine (C-MAPSS test protocol)."""
    idx = meta.groupby("engine")["cycle"].idxmax().to_numpy()
    idx = np.sort(idx)
    return X.iloc[idx].reset_index(drop=True), meta.iloc[idx].reset_index(drop=True)
