import numpy as np
import pandas as pd
import pytest

from src.data import add_rul, load_raw, split_engines, subset_by_engine
from src.features import build_windows, last_window_per_engine, select_sensors


def _frame(n_engines: int = 2, length: int = 10) -> pd.DataFrame:
    rows = []
    for engine in range(1, n_engines + 1):
        for cycle in range(1, length + 1):
            rows.append(
                {
                    "engine": engine,
                    "cycle": cycle,
                    "op1": 0.0,
                    "op2": 100.0,
                    "op3": 100.0,
                    "s1": 518.67,
                    "s2": float(cycle),
                    "s3": float(engine * 100 + cycle),
                }
            )
    return pd.DataFrame(rows)


def test_add_rul_is_capped_and_ends_at_zero():
    df = add_rul(_frame(n_engines=1, length=6), cap=3)
    assert df["rul"].tolist() == [3.0, 3.0, 3.0, 2.0, 1.0, 0.0]


def test_add_rul_without_cap():
    df = add_rul(_frame(n_engines=1, length=4), cap=None)
    assert df["rul"].tolist() == [3.0, 2.0, 1.0, 0.0]


def test_split_is_disjoint_and_reproducible():
    engines = list(range(1, 11))
    first = split_engines(engines, seed=3, n_train=6, n_cal=2, n_test=2)
    second = split_engines(engines, seed=3, n_train=6, n_cal=2, n_test=2)
    assert first == second
    assert sum(len(v) for v in first.values()) == 10
    assert set(first["train"]) | set(first["cal"]) | set(first["test"]) == set(engines)
    assert not (set(first["train"]) & set(first["cal"]))
    assert not (set(first["train"]) & set(first["test"]))


def test_split_rejects_wrong_sizes():
    with pytest.raises(ValueError):
        split_engines([1, 2, 3], seed=0, n_train=1, n_cal=1, n_test=2)


def test_select_sensors_drops_constant_columns():
    df = _frame()
    sensors = select_sensors(df, ["s1", "s2", "s3"])
    assert sensors == ["s2", "s3"]


def test_window_features_align_and_have_expected_values():
    df = _frame(n_engines=2, length=10)
    X, meta = build_windows(df, ["s2"], window=4)
    assert len(X) == len(df) == len(meta)
    assert list(X.columns) == ["s2_last", "s2_mean", "s2_std", "s2_slope"]
    assert X["s2_last"].iloc[0] == 1.0
    assert X["s2_mean"].iloc[0] == 1.0  # left edge padding
    assert X["s2_mean"].iloc[5] == pytest.approx(4.5)  # row 5 is cycle 6, window 3..6
    assert X["s2_slope"].iloc[5] == pytest.approx(1.0)


def test_last_window_per_engine_keeps_one_row_each():
    df = add_rul(_frame(n_engines=3, length=7), cap=None)
    X, meta = build_windows(df, ["s2"], window=3)
    X_last, meta_last = last_window_per_engine(X, meta)
    assert len(X_last) == 3
    assert meta_last["cycle"].tolist() == [7, 7, 7]
    assert meta_last["rul"].tolist() == [0.0, 0.0, 0.0]


def test_subset_by_engine():
    df = _frame(n_engines=3)
    subset = subset_by_engine(df, [1, 3])
    assert sorted(subset["engine"].unique().tolist()) == [1, 3]
