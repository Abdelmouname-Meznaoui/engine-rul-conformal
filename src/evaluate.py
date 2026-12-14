"""Evaluate saved models, conformal intervals and coverage.

Usage:
    python -m src.evaluate --config configs/all.yaml
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from src.conformal import (
    absolute_residuals,
    bin_index,
    conformal_quantile,
    fit_mondrian,
    predict_interval,
    predict_mondrian,
)
from src.metrics import (
    coverage,
    interval_metrics,
    mean_width,
    point_metrics,
)
from src.train import MODEL_NAMES, ROOT, load_config

SEED_0 = 0


def _json_safe(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        obj = float(obj)
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def _aggregate(
    rows: list[dict], keys: list[str], metrics: list[str]
) -> pd.DataFrame:
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    records = []
    for key, group in df.groupby(keys, dropna=False, sort=True):
        key_tuple = key if isinstance(key, tuple) else (key,)
        rec: dict[str, Any] = dict(zip(keys, key_tuple))
        rec["n_seeds"] = int(group["seed"].nunique())
        for metric in metrics:
            values = group[metric].astype(float)
            finite = values[np.isfinite(values)]
            rec[f"{metric}_mean"] = float(finite.mean()) if len(finite) else np.nan
            rec[f"{metric}_std"] = (
                float(finite.std(ddof=1)) if len(finite) > 1 else 0.0
            )
            rec[f"{metric}_min"] = float(finite.min()) if len(finite) else np.nan
            rec[f"{metric}_max"] = float(finite.max()) if len(finite) else np.nan
        records.append(rec)
    return pd.DataFrame(records)


def _bin_rows(
    frame: pd.DataFrame,
    lo: np.ndarray,
    hi: np.ndarray,
    edges: list[float],
    base: dict,
    method: str,
) -> list[dict]:
    rows = []
    true_bins = bin_index(frame["y_true"], edges)
    for b in range(len(edges) - 1):
        mask = true_bins == b
        if not mask.any():
            continue
        rows.append(
            {
                **base,
                "method": method,
                "bin": b,
                "bin_low": edges[b],
                "bin_high": edges[b + 1],
                "n": int(mask.sum()),
                "coverage": coverage(
                    frame.loc[mask, "y_true"], lo[mask], hi[mask]
                ),
                "mean_width": mean_width(lo[mask], hi[mask]),
            }
        )
    return rows


def evaluate_dataset(dataset: str, cfg: dict[str, Any], root: Path = ROOT) -> dict:
    artifact_dir = root / cfg["artifact_dir"]
    results_dir = root / cfg["results_dir"]
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "figures").mkdir(parents=True, exist_ok=True)

    seeds = [int(s) for s in cfg["seeds"]]
    alphas = [float(a) for a in cfg["conformal"]["alphas"]]
    edges = [float(e) for e in cfg["conformal"]["rul_bin_edges"]]

    point_rows: list[dict] = []
    interval_rows: list[dict] = []
    bin_rows: list[dict] = []
    prediction_frames: dict[tuple[int, str], pd.DataFrame] = {}

    for seed in seeds:
        pred_dir = artifact_dir / "predictions" / dataset
        with open(pred_dir / f"seed{seed}_meta.json", encoding="utf-8") as fh:
            meta = json.load(fh)
        _ = meta  # retained for traceability of sensors/splits
        for model_name in MODEL_NAMES:
            pred = pd.read_csv(pred_dir / f"seed{seed}_{model_name}.csv")
            prediction_frames[(seed, model_name)] = pred
            cal = pred[pred["split"] == "cal"].reset_index(drop=True)
            cal_scores = absolute_residuals(cal["y_true"], cal["y_pred"])

            for split_name in ("holdout", "official"):
                frame = pred[pred["split"] == split_name].reset_index(drop=True)
                base = {
                    "dataset": dataset,
                    "seed": seed,
                    "model": model_name,
                    "split": split_name,
                }
                point_rows.append(
                    {**base, "n": int(len(frame)), **point_metrics(frame["y_true"], frame["y_pred"])}
                )

                for alpha in alphas:
                    q = conformal_quantile(cal_scores, alpha)
                    lo, hi = predict_interval(frame["y_pred"], q)
                    im = interval_metrics(frame["y_true"], lo, hi)
                    interval_rows.append(
                        {
                            **base,
                            "alpha": alpha,
                            "method": "split",
                            "n": int(len(frame)),
                            "q": q,
                            **im,
                        }
                    )
                    bin_rows.extend(
                        _bin_rows(
                            frame,
                            lo,
                            hi,
                            edges,
                            {**base, "alpha": alpha},
                            "split",
                        )
                    )

                    q_bins = fit_mondrian(
                        cal["y_true"], cal["y_pred"], edges, alpha
                    )
                    lo_m, hi_m = predict_mondrian(
                        frame["y_pred"], q_bins, edges, alpha, cal_scores
                    )
                    im_m = interval_metrics(frame["y_true"], lo_m, hi_m)
                    interval_rows.append(
                        {
                            **base,
                            "alpha": alpha,
                            "method": "mondrian",
                            "n": int(len(frame)),
                            "q": float("nan"),
                            **im_m,
                        }
                    )
                    bin_rows.extend(
                        _bin_rows(
                            frame,
                            lo_m,
                            hi_m,
                            edges,
                            {**base, "alpha": alpha},
                            "mondrian",
                        )
                    )

    point_agg = _aggregate(
        point_rows, ["model", "split"], ["rmse", "mae", "r2", "nasa_score"]
    )
    interval_agg = _aggregate(
        interval_rows,
        ["model", "split", "alpha", "method"],
        ["coverage", "mean_width"],
    )
    bin_agg = _aggregate(
        bin_rows,
        ["model", "split", "alpha", "method", "bin", "bin_low", "bin_high"],
        ["coverage", "mean_width"],
    )

    # Flat summary table: point metrics plus intervals at every level.
    summary = point_agg.merge(
        interval_agg, on=["model", "split"], how="left", suffixes=("", "_int")
    )
    summary = summary.rename(
        columns={
            "alpha_int": "alpha",
            "method_int": "method",
        }
    )
    order = [
        "dataset",
        "model",
        "split",
        "alpha",
        "method",
        "n_seeds",
        "rmse_mean",
        "rmse_std",
        "mae_mean",
        "r2_mean",
        "nasa_score_mean",
        "coverage_mean",
        "coverage_std",
        "coverage_min",
        "coverage_max",
        "mean_width_mean",
        "mean_width_std",
    ]
    if "dataset" not in summary.columns:
        summary["dataset"] = dataset
    summary = summary[[c for c in order if c in summary.columns]]
    summary.to_csv(results_dir / f"{dataset}_summary.csv", index=False)

    payload = {
        "dataset": dataset,
        "config": {
            "seeds": seeds,
            "window": int(cfg["window"]),
            "rul_cap": int(cfg["rul_cap"]),
            "alphas": alphas,
            "rul_bin_edges": edges,
            "point_evaluation": "one prediction at a seeded truncation point (holdout) or at the last observed cycle (official)",
        },
        "point_aggregate": point_agg.to_dict(orient="records"),
        "point_per_seed": point_rows,
        "interval_aggregate": interval_agg.to_dict(orient="records"),
        "interval_per_seed": interval_rows,
        "by_true_rul_bin": bin_agg.to_dict(orient="records"),
        "bin_per_seed": bin_rows,
    }
    with open(results_dir / f"{dataset}_summary.json", "w", encoding="utf-8") as fh:
        json.dump(_json_safe(payload), fh, indent=2, allow_nan=False)

    _plot_predictions(dataset, prediction_frames, point_rows, results_dir)
    _plot_coverage(dataset, interval_agg, alphas, results_dir)
    _plot_conditional(dataset, bin_agg, edges, results_dir)
    _print_table(dataset, point_agg, interval_agg, alphas, seeds)
    return payload


def _plot_predictions(
    dataset: str,
    frames: dict[tuple[int, str], pd.DataFrame],
    point_rows: list[dict],
    results_dir: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.3), sharex=True, sharey=True)
    for ax, model_name in zip(axes, MODEL_NAMES):
        frame = frames.get((SEED_0, model_name))
        if frame is None:
            continue
        official = frame[frame["split"] == "official"]
        ax.scatter(
            official["y_true"],
            official["y_pred"],
            s=22,
            alpha=0.65,
            edgecolors="none",
        )
        metric = next(
            (
                row["rmse"]
                for row in point_rows
                if row["seed"] == SEED_0
                and row["model"] == model_name
                and row["split"] == "official"
            ),
            float("nan"),
        )
        top = max(150.0, float(official["y_true"].max()), float(official["y_pred"].max()))
        ax.plot([0, top], [0, top], "--", color="0.4", linewidth=1)
        ax.set_xlim(0, top)
        ax.set_ylim(0, top)
        ax.set_xlabel("True RUL (cycles)")
        ax.set_title(f"{model_name.upper()} — seed 0\nRMSE {metric:.2f}")
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("Predicted RUL (cycles)")
    fig.suptitle(f"{dataset}: official NASA test engines (n=100)", fontsize=11)
    fig.tight_layout()
    fig.savefig(results_dir / "figures" / f"pred_vs_true_{dataset}.png", dpi=150)
    plt.close(fig)


def _plot_coverage(
    dataset: str,
    interval_agg: pd.DataFrame,
    alphas: list[float],
    results_dir: Path,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), sharey=True)
    styles = {
        ("ridge", "split"): ("#8da0cb", 0.0),
        ("ridge", "mondrian"): ("#8da0cb", 0.55),
        ("lgbm", "split"): ("#fc8d62", 0.0),
        ("lgbm", "mondrian"): ("#fc8d62", 0.55),
    }
    width = 0.18
    offsets = [-1.5, -0.5, 0.5, 1.5]
    combos = [
        ("ridge", "split"),
        ("ridge", "mondrian"),
        ("lgbm", "split"),
        ("lgbm", "mondrian"),
    ]
    for ax, split_name in zip(axes, ("holdout", "official")):
        x = np.arange(len(alphas))
        for offset, (model_name, method) in zip(offsets, combos):
            vals = []
            for alpha in alphas:
                match = interval_agg[
                    (interval_agg["model"] == model_name)
                    & (interval_agg["split"] == split_name)
                    & (interval_agg["method"] == method)
                    & np.isclose(interval_agg["alpha"], alpha)
                ]
                vals.append(
                    float(match["coverage_mean"].iloc[0]) if len(match) else np.nan
                )
            color, hatch = styles[(model_name, method)]
            ax.bar(
                x + offset * width,
                vals,
                width,
                color=color,
                alpha=0.9,
                hatch=hatch and "//" or None,
                edgecolor="white",
                linewidth=0.5,
                label=f"{model_name.upper()} {method}",
            )
        for i, alpha in enumerate(alphas):
            ax.hlines(
                1 - alpha,
                i - 2 * width,
                i + 2 * width,
                color="black",
                linewidth=1.6,
                linestyle=(0, (3, 2)),
            )
        ax.set_xticks(x)
        ax.set_xticklabels([f"{int(round((1 - a) * 100))}% target" for a in alphas])
        ax.set_ylim(0, 1.08)
        ax.set_ylabel("Empirical coverage")
        label = "held-out engines (n=20/seed)" if split_name == "holdout" else "official NASA test (n=100)"
        ax.set_title(label)
        ax.grid(axis="y", alpha=0.25)
    axes[1].legend(fontsize=8, loc="lower right", framealpha=0.9)
    fig.suptitle(f"{dataset}: interval coverage vs target (mean over 3 seeds)", fontsize=11)
    fig.tight_layout()
    fig.savefig(results_dir / "figures" / f"coverage_{dataset}.png", dpi=150)
    plt.close(fig)


def _plot_conditional(
    dataset: str,
    bin_agg: pd.DataFrame,
    edges: list[float],
    results_dir: Path,
) -> None:
    alpha = 0.1
    subset = bin_agg[
        (bin_agg["model"] == "lgbm")
        & (bin_agg["split"] == "official")
        & np.isclose(bin_agg["alpha"], alpha)
    ]
    if subset.empty:
        return
    bins = sorted(subset["bin"].unique())
    labels = [
        f"{int(edges[b])}–{int(edges[b + 1])}" if edges[b + 1] < 1000 else f"{int(edges[b])}+"
        for b in bins
    ]
    x = np.arange(len(bins))
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for offset, method, color in ((0.0, "split", "#fc8d62"), (0.38, "mondrian", "#66c2a5")):
        cov, wid = [], []
        for b in bins:
            match = subset[subset["bin"] == b]
            cov.append(float(match["coverage_mean"].iloc[0]) if len(match) else np.nan)
            wid.append(float(match["mean_width_mean"].iloc[0]) if len(match) else np.nan)
        axes[0].bar(x + offset, cov, 0.38, color=color, label=method)
        axes[1].bar(x + offset, wid, 0.38, color=color, label=method)
    axes[0].axhline(0.9, color="black", linestyle=(0, (3, 2)), linewidth=1.4)
    axes[0].set_ylim(0, 1.05)
    axes[0].set_ylabel("Empirical coverage")
    axes[1].set_ylabel("Mean interval width (cycles)")
    for ax in axes:
        ax.set_xticks(x + 0.19)
        ax.set_xticklabels(labels)
        ax.set_xlabel("True RUL bin (cycles)")
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8)
    axes[0].set_title("Conditional coverage (90% intervals)")
    axes[1].set_title("Interval width")
    fig.suptitle(f"{dataset}: LGBM on official test, by true RUL", fontsize=11)
    fig.tight_layout()
    fig.savefig(results_dir / "figures" / f"conditional_{dataset}.png", dpi=150)
    plt.close(fig)


def _print_table(
    dataset: str,
    point_agg: pd.DataFrame,
    interval_agg: pd.DataFrame,
    alphas: list[float],
    seeds: list[int],
) -> None:
    print(f"\n{dataset} — official NASA test (mean over {len(seeds)} seeds)")
    header = f"{'model':6s} {'RMSE':>7s} {'MAE':>7s} {'R2':>7s} {'NASA':>9s} {'cov80':>7s} {'cov90':>7s} {'wid90':>7s}"
    print(header)
    print("-" * len(header))
    for model_name in MODEL_NAMES:
        p = point_agg[
            (point_agg["model"] == model_name) & (point_agg["split"] == "official")
        ].iloc[0]
        def cov(alpha: float) -> float:
            m = interval_agg[
                (interval_agg["model"] == model_name)
                & (interval_agg["split"] == "official")
                & (interval_agg["method"] == "split")
                & np.isclose(interval_agg["alpha"], alpha)
            ]
            return float(m["coverage_mean"].iloc[0]) if len(m) else float("nan")

        def wid(alpha: float) -> float:
            m = interval_agg[
                (interval_agg["model"] == model_name)
                & (interval_agg["split"] == "official")
                & (interval_agg["method"] == "split")
                & np.isclose(interval_agg["alpha"], alpha)
            ]
            return float(m["mean_width_mean"].iloc[0]) if len(m) else float("nan")

        print(
            f"{model_name:6s} {p['rmse_mean']:7.2f} {p['mae_mean']:7.2f} "
            f"{p['r2_mean']:7.3f} {p['nasa_score_mean']:9.1f} "
            f"{cov(0.2):7.2f} {cov(0.1):7.2f} {wid(0.1):7.1f}"
        )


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
    for dataset in datasets:
        evaluate_dataset(dataset, cfg)


if __name__ == "__main__":
    main()
