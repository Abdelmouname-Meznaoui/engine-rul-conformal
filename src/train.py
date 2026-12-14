"""Train Ridge and LightGBM RUL models for every configured seed.

Usage:
    python -m src.train --config configs/all.yaml
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import yaml

from src.data import (
    add_rul,
    load_raw,
    load_rul,
    split_engines,
    subset_by_engine,
)
from src.features import build_windows, last_window_per_engine, select_sensors
from src.metrics import rmse
from src.models import get_model

ROOT = Path(__file__).resolve().parents[1]
MODEL_NAMES = ("ridge", "lgbm")


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def train_dataset(dataset: str, cfg: dict[str, Any], root: Path = ROOT) -> list[dict]:
    """Fit all models/seeds for one C-MAPSS subset; save weights + predictions."""
    data_dir = root / cfg["data_dir"]
    artifact_dir = root / cfg["artifact_dir"]
    window = int(cfg["window"])
    cap = int(cfg["rul_cap"])
    split_cfg = cfg["split"]

    train_raw = load_raw(data_dir / f"train_{dataset}.txt")
    test_raw = load_raw(data_dir / f"test_{dataset}.txt")
    test_rul = load_rul(data_dir / f"RUL_{dataset}.txt")
    test_engine_ids = sorted(test_raw["engine"].unique().tolist())
    if len(test_engine_ids) != len(test_rul):
        raise ValueError(
            f"{dataset}: {len(test_engine_ids)} test engines but {len(test_rul)} RUL values"
        )
    rul_by_engine = dict(zip(test_engine_ids, test_rul.tolist()))
    train_labeled = add_rul(train_raw, cap=cap)
    max_cycle_by_engine = train_raw.groupby("engine")["cycle"].max().to_dict()
    trunc_cfg = cfg.get("truncation", {})
    min_frac = float(trunc_cfg.get("min_fraction", 0.5))
    max_frac = float(trunc_cfg.get("max_fraction", 0.95))

    summary = []
    for seed in [int(s) for s in cfg["seeds"]]:
        started = time.time()
        split = split_engines(
            train_raw["engine"].unique().tolist(),
            seed=seed,
            n_train=int(split_cfg["train"]),
            n_cal=int(split_cfg["cal"]),
            n_test=int(split_cfg["test"]),
        )
        train_engines = subset_by_engine(train_raw, split["train"])
        sensors = select_sensors(train_engines)

        # Features for the labelled training file (train / cal / holdout engines).
        X_all, meta_all = build_windows(train_labeled, sensors, window)
        train_mask = meta_all["engine"].isin(split["train"])
        X_train = X_all.loc[train_mask].reset_index(drop=True)
        y_train = meta_all.loc[train_mask, "rul"].to_numpy(dtype=float)

        # Training engines run to failure, so their final cycle always has
        # RUL 0. To mimic the official test protocol, calibration and holdout
        # engines are truncated at a seeded random cycle; the label is the
        # true (uncapped) remaining life at that cut.
        splits: dict[str, tuple[pd.DataFrame, np.ndarray, np.ndarray]] = {}
        cut_cycles: dict[str, dict[str, int]] = {}
        for name, engine_ids, rng_seed in (
            ("cal", split["cal"], seed * 100 + 1),
            ("holdout", split["test"], seed * 100 + 2),
        ):
            rng = np.random.default_rng(rng_seed)
            row_idx: list[int] = []
            y_list: list[float] = []
            engines: list[int] = []
            cuts: dict[str, int] = {}
            for engine in sorted(engine_ids):
                last = int(max_cycle_by_engine[engine])
                lo = max(window, int(np.floor(min_frac * last)))
                hi = min(max(lo, int(np.floor(max_frac * last))), last - 1)
                lo = min(lo, hi)
                cut = int(rng.integers(lo, hi + 1))
                hits = meta_all.index[
                    (meta_all["engine"] == engine) & (meta_all["cycle"] == cut)
                ]
                if len(hits) != 1:
                    raise ValueError(f"engine {engine}: no unique row at cut {cut}")
                row_idx.append(int(hits[0]))
                y_list.append(float(last - cut))
                engines.append(engine)
                cuts[str(engine)] = cut
            splits[name] = (
                X_all.loc[row_idx].reset_index(drop=True),
                np.asarray(y_list, dtype=float),
                np.asarray(engines, dtype=int),
            )
            cut_cycles[name] = cuts

        # Official NASA test set: one prediction per engine at its last cycle.
        X_test_all, meta_test_all = build_windows(test_raw, sensors, window)
        X_official, meta_official = last_window_per_engine(X_test_all, meta_test_all)
        y_official = meta_official["engine"].map(rul_by_engine).to_numpy(dtype=float)
        if np.isnan(y_official).any():
            raise ValueError("missing official test RUL label")
        splits["official"] = (
            X_official,
            y_official,
            meta_official["engine"].to_numpy(dtype=int),
        )

        meta_out = {
            "dataset": dataset,
            "seed": seed,
            "window": window,
            "rul_cap": cap,
            "sensors": sensors,
            "feature_columns": list(X_train.columns),
            "split": split,
            "cut_cycles": cut_cycles,
            "n_train_rows": int(len(X_train)),
            "n_official_engines": int(len(X_official)),
        }
        pred_dir = artifact_dir / "predictions" / dataset
        model_dir = artifact_dir / "models" / dataset / f"seed{seed}"
        pred_dir.mkdir(parents=True, exist_ok=True)
        model_dir.mkdir(parents=True, exist_ok=True)

        for model_name in MODEL_NAMES:
            model = get_model(model_name, seed, cfg)
            model.fit(X_train, y_train)
            joblib.dump(model, model_dir / f"{model_name}.joblib")

            frames = []
            for split_name, (X_split, y_split, engines) in splits.items():
                pred = np.asarray(model.predict(X_split), dtype=float)
                frames.append(
                    pd.DataFrame(
                        {
                            "engine": engines,
                            "y_true": y_split,
                            "y_pred": pred,
                            "split": split_name,
                        }
                    )
                )
            pred_df = pd.concat(frames, ignore_index=True)
            pred_df.to_csv(pred_dir / f"seed{seed}_{model_name}.csv", index=False)

            off = pred_df[pred_df["split"] == "official"]
            hold = pred_df[pred_df["split"] == "holdout"]
            row = {
                "dataset": dataset,
                "seed": seed,
                "model": model_name,
                "train_rows": int(len(X_train)),
                "official_rmse": rmse(off["y_true"], off["y_pred"]),
                "holdout_rmse": rmse(hold["y_true"], hold["y_pred"]),
            }
            summary.append(row)
            print(
                f"[{dataset}] seed={seed} {model_name:5s} "
                f"official_RMSE={row['official_rmse']:.3f} "
                f"holdout_RMSE={row['holdout_rmse']:.3f} "
                f"({time.time() - started:.1f}s)"
            )

        with open(pred_dir / f"seed{seed}_meta.json", "w", encoding="utf-8") as fh:
            json.dump(meta_out, fh, indent=2)

    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="path to YAML config")
    parser.add_argument(
        "--datasets",
        default=None,
        help="optional comma-separated subset overriding config datasets",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    datasets = (
        [d.strip() for d in args.datasets.split(",")]
        if args.datasets
        else list(cfg["datasets"])
    )
    rows = []
    for dataset in datasets:
        rows.extend(train_dataset(dataset, cfg))
    out_dir = ROOT / cfg["results_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out_dir / "train_log.csv", index=False)


if __name__ == "__main__":
    main()
