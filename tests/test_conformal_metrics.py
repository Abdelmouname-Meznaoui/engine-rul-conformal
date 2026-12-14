import math

import numpy as np
import pytest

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
    mae,
    mean_width,
    nasa_score,
    point_metrics,
    r2,
    rmse,
)

Y = [10.0, 20.0, 30.0]
P = [12.0, 18.0, 33.0]


def test_point_metrics_against_hand_values():
    assert rmse(Y, P) == pytest.approx(math.sqrt(17 / 3))
    assert mae(Y, P) == pytest.approx(7 / 3)
    assert r2(Y, P) == pytest.approx(1 - 17 / 200)
    expected = (math.exp(0.2) - 1) + (math.exp(2 / 13) - 1) + (math.exp(0.3) - 1)
    assert nasa_score(Y, P) == pytest.approx(expected)
    metrics = point_metrics(Y, P)
    assert set(metrics) == {"rmse", "mae", "r2", "nasa_score"}


def test_conformal_quantile_uses_finite_sample_rank():
    scores = np.arange(1, 21, dtype=float)  # n = 20
    assert conformal_quantile(scores, 0.1) == 19.0
    assert conformal_quantile(scores, 0.2) == 17.0
    # too few points for a finite 90% interval
    assert conformal_quantile([1.0, 2.0], 0.1) == math.inf


def test_conformal_quantile_validation():
    with pytest.raises(ValueError):
        conformal_quantile([], 0.1)
    with pytest.raises(ValueError):
        conformal_quantile([1.0], 0.0)


def test_interval_and_coverage():
    lo, hi = predict_interval([10.0, 20.0], 5.0)
    assert lo.tolist() == [5.0, 15.0]
    assert hi.tolist() == [15.0, 25.0]
    assert coverage([12.0, 26.0], lo, hi) == 0.5
    assert mean_width(lo, hi) == 10.0
    lo, _ = predict_interval([2.0], 5.0)
    assert lo.tolist() == [0.0]  # clipped at zero


def test_mondrian_bins_and_fallback():
    edges = [0.0, 50.0, 1000.0]
    assert bin_index([10.0, 50.0, 900.0], edges).tolist() == [0, 1, 1]
    y_true = [10.0, 12.0, 80.0, 85.0]
    y_pred = [8.0, 10.0, 75.0, 80.0]
    q = fit_mondrian(y_true, y_pred, edges, alpha=0.5)
    assert q[0] == pytest.approx(2.0)
    assert q[1] == pytest.approx(5.0)
    lo, hi = predict_mondrian(
        [8.0, 75.0], q, edges, alpha=0.5, fallback_scores=absolute_residuals(y_true, y_pred)
    )
    assert lo.tolist() == pytest.approx([6.0, 70.0])
    assert hi.tolist() == pytest.approx([10.0, 80.0])


def test_mondrian_small_bin_falls_back_to_pooled_quantile():
    edges = [0.0, 50.0, 1000.0]
    # bin 0 has only 2 points (too few for 90%); bin 1 has 10 points.
    y_pred = [10.0, 12.0] + [80.0] * 10
    y_true = [9.0, 10.0] + [80.0 + i for i in range(10)]
    scores = absolute_residuals(y_true, y_pred)
    pooled = conformal_quantile(scores, 0.1)
    q = fit_mondrian(y_true, y_pred, edges, alpha=0.1)
    assert q[0] == pytest.approx(pooled)
    assert q[1] == pytest.approx(pooled)
    q_strict = fit_mondrian(y_true, y_pred, edges, alpha=0.1, global_fallback=False)
    assert q_strict[0] == math.inf
