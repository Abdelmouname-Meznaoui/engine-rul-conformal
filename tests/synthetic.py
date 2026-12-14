"""Synthetic C-MAPSS-shaped fixtures. No real data is used in tests."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

CONSTANT = {"s1": 518.67, "s5": 14.62, "s10": 21.61, "s16": 554.36, "s18": 8138.62, "s19": 8.4195}
INFORMATIVE = [
    "s2", "s3", "s4", "s6", "s7", "s8", "s9", "s11", "s12",
    "s13", "s14", "s15", "s17", "s20", "s21",
]


def synthetic_frame(
    n_engines: int = 8,
    min_len: int = 28,
    max_len: int = 36,
    seed: int = 7,
    truncate_test: bool = False,
) -> tuple[pd.DataFrame, np.ndarray | None]:
    """Return a frame with C-MAPSS columns and optional per-engine RUL labels."""
    rng = np.random.default_rng(seed)
    rows = []
    test_rul = []
    for engine in range(1, n_engines + 1):
        length = int(rng.integers(min_len, max_len + 1))
        end = length
        if truncate_test:
            end = int(rng.integers(max(12, length // 2), length + 1))
            test_rul.append(float(length - end))
        t = np.arange(end, dtype=float)
        row = {"engine": engine, "cycle": np.arange(1, end + 1)}
        row["op1"] = 0.0
        row["op2"] = 100.0
        row["op3"] = 100.0
        for name, value in CONSTANT.items():
            row[name] = np.full(end, value)
        for i, name in enumerate(INFORMATIVE):
            noise = rng.normal(0.0, 0.15, size=end)
            trend = (i % 4 + 1) * 0.02 * t
            base = 100.0 + 5.0 * i
            row[name] = base + trend + noise
        rows.append(pd.DataFrame(row))
    frame = pd.concat(rows, ignore_index=True)
    return frame, (np.asarray(test_rul) if truncate_test else None)


def write_cmapss_files(directory: Path, seed: int = 7) -> None:
    """Write train/test/RUL files named like the CI dataset ``SYNTH``."""
    directory.mkdir(parents=True, exist_ok=True)
    train, _ = synthetic_frame(seed=seed)
    test, rul = synthetic_frame(
        n_engines=4, min_len=20, max_len=26, seed=seed + 1, truncate_test=True
    )
    train.to_csv(directory / "train_SYNTH.txt", sep=" ", header=False, index=False)
    test.to_csv(directory / "test_SYNTH.txt", sep=" ", header=False, index=False)
    pd.Series(rul).to_csv(
        directory / "RUL_SYNTH.txt", sep=" ", header=False, index=False
    )
