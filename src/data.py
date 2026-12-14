"""Loading, labelling and engine-level splitting for C-MAPSS."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

COLUMNS = ["engine", "cycle", "op1", "op2", "op3"] + [f"s{i}" for i in range(1, 22)]
SENSORS = [f"s{i}" for i in range(1, 22)]
SETTINGS = ["op1", "op2", "op3"]


def load_raw(path: str | Path) -> pd.DataFrame:
    """Read one C-MAPSS text file (whitespace separated, no header)."""
    df = pd.read_csv(path, sep=r"\s+", header=None, names=COLUMNS)
    if df.shape[1] != 26:
        raise ValueError(f"expected 26 columns, got {df.shape[1]} from {path}")
    df[["engine", "cycle"]] = df[["engine", "cycle"]].astype(int)
    df = df.sort_values(["engine", "cycle"]).reset_index(drop=True)
    return df


def load_rul(path: str | Path) -> np.ndarray:
    """Read a RUL_FDxxx.txt file (one remaining-life value per test engine)."""
    values = pd.read_csv(path, header=None)[0].to_numpy(dtype=float)
    return values


def add_rul(df: pd.DataFrame, cap: int | None = 125) -> pd.DataFrame:
    """Add remaining useful life at every cycle.

    RUL is defined as (last observed cycle - current cycle), so the final
    cycle of a run-to-failure engine has RUL 0. Values above ``cap`` are
    truncated, the usual C-MAPSS training convention.
    """
    out = df.copy()
    last_cycle = out.groupby("engine")["cycle"].transform("max")
    out["rul"] = (last_cycle - out["cycle"]).astype(float)
    if cap is not None:
        out["rul"] = out["rul"].clip(upper=cap)
    return out


def split_engines(
    engines: list[int] | np.ndarray,
    seed: int,
    n_train: int,
    n_cal: int,
    n_test: int,
) -> dict[str, list[int]]:
    """Shuffle engine ids and split them 3 ways; split boundaries are by id."""
    ids = np.asarray(sorted(engines), dtype=int)
    if n_train + n_cal + n_test != len(ids):
        raise ValueError(
            f"split sizes {n_train}+{n_cal}+{n_test} != {len(ids)} engines"
        )
    rng = np.random.default_rng(seed)
    perm = rng.permutation(ids)
    return {
        "train": perm[:n_train].tolist(),
        "cal": perm[n_train : n_train + n_cal].tolist(),
        "test": perm[n_train + n_cal :].tolist(),
    }


def subset_by_engine(df: pd.DataFrame, engine_ids: list[int]) -> pd.DataFrame:
    mask = df["engine"].isin(engine_ids)
    return df.loc[mask].reset_index(drop=True)
