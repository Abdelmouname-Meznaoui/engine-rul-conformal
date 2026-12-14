"""End-to-end smoke test on synthetic data; no network or real dataset."""
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.evaluate import evaluate_dataset
from src.train import ROOT, train_dataset
from tests.synthetic import write_cmapss_files


def test_train_and_evaluate_end_to_end(tmp_path: Path):
    data_dir = tmp_path / "data"
    write_cmapss_files(data_dir)

    with open(ROOT / "configs" / "ci.yaml", encoding="utf-8") as handle:
        cfg = yaml.safe_load(handle)
    cfg["data_dir"] = str(data_dir)
    cfg["artifact_dir"] = str(tmp_path / "artifacts")
    cfg["results_dir"] = str(tmp_path / "results")

    rows = train_dataset("SYNTH", cfg, root=tmp_path)
    assert len(rows) == len(cfg["seeds"]) * 2  # ridge + lgbm per seed
    assert all(np.isfinite(row["official_rmse"]) for row in rows)
    assert (tmp_path / "artifacts" / "predictions" / "SYNTH" / "seed0_lgbm.csv").exists()

    payload = evaluate_dataset("SYNTH", cfg, root=tmp_path)
    assert payload["point_aggregate"]
    assert payload["interval_aggregate"]
    assert (tmp_path / "results" / "SYNTH_summary.csv").exists()
    assert (tmp_path / "results" / "SYNTH_summary.json").exists()
    assert (tmp_path / "results" / "figures" / "coverage_SYNTH.png").exists()

    for row in payload["interval_aggregate"]:
        if np.isfinite(row["coverage_mean"]):
            assert 0.0 <= row["coverage_mean"] <= 1.0

    summary = pd.read_csv(tmp_path / "results" / "SYNTH_summary.csv")
    assert set(summary["model"]) == {"ridge", "lgbm"}
    assert set(summary["split"]) == {"holdout", "official"}
