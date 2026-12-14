"""Models: a standardised linear baseline and LightGBM."""
from __future__ import annotations

from typing import Any

from lightgbm import LGBMRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def build_ridge(alpha: float = 1.0) -> Pipeline:
    return Pipeline(
        [
            ("scale", StandardScaler()),
            ("model", Ridge(alpha=alpha)),
        ]
    )


def build_lgbm(seed: int, params: dict[str, Any] | None = None) -> LGBMRegressor:
    defaults: dict[str, Any] = {
        "n_estimators": 500,
        "learning_rate": 0.03,
        "num_leaves": 15,
        "min_child_samples": 20,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
    }
    if params:
        defaults.update(params)
    return LGBMRegressor(
        **defaults,
        random_state=seed,
        n_jobs=1,
        deterministic=True,
        force_row_wise=True,
        verbose=-1,
    )


def get_model(name: str, seed: int, cfg: dict[str, Any]):
    if name == "ridge":
        return build_ridge(alpha=float(cfg.get("ridge", {}).get("alpha", 1.0)))
    if name == "lgbm":
        return build_lgbm(seed, cfg.get("lgbm"))
    raise ValueError(f"unknown model: {name}")
