"""Unit tests for E1 scorer metrics and E2/E3 pipeline metrics."""

from __future__ import annotations

import math

import numpy as np
import pytest

from capstone.metrics import (
    compute_cumulative_value_curve,
    compute_pipeline_metrics,
    compute_precision_recall_at_k,
    compute_scorer_metrics,
)
from capstone.pipeline.runner import TileEvent


def _make_event(
    tile_id: str,
    outcome: str = "delivered",
    t_arrived: float | None = 10.0,
    bytes_sent: int = 1_048_576,
    raw_sent_at: float | None = None,
) -> TileEvent:
    return TileEvent(
        tile_id=tile_id,
        scene_id="scene-000",
        t_captured=0.0,
        t_score_start=0.0,
        t_scored=0.1,
        score=0.5,
        scoring_cost_s=0.1,
        t_enqueued=0.1,
        outcome=outcome,
        t_arrived_ground=t_arrived,
        bytes_sent=bytes_sent,
        raw_sent_at=raw_sent_at,
    )


def test_precision_recall_at_k_perfect_ranking() -> None:
    y_true = [1, 1, 1, 0, 0, 0, 0, 0, 0, 0]
    scores = [0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0]

    p10, r10 = compute_precision_recall_at_k(y_true, scores, 0.10)
    assert p10 == pytest.approx(1.0)
    assert r10 == pytest.approx(1.0 / 3.0)

    p30, r30 = compute_precision_recall_at_k(y_true, scores, 0.30)
    assert p30 == pytest.approx(1.0)
    assert r30 == pytest.approx(1.0)


def test_precision_recall_at_k_validation() -> None:
    with pytest.raises(ValueError):
        compute_precision_recall_at_k([1, 0], [0.5, 0.2], 0.0)
    with pytest.raises(ValueError):
        compute_precision_recall_at_k([], [], 0.1)
    with pytest.raises(ValueError):
        compute_precision_recall_at_k([1, 0], [0.5], 0.1)


def test_scorer_metrics_perfect_and_single_class() -> None:
    y_true = [1, 0, 1, 0, 1, 0, 0, 0, 0, 0]
    scores = [0.95, 0.1, 0.85, 0.2, 0.75, 0.05, 0.15, 0.25, 0.35, 0.45]

    m = compute_scorer_metrics(y_true, scores)
    assert m.roc_auc == pytest.approx(1.0)
    assert m.pr_auc == pytest.approx(1.0)
    assert set(m.precision_at_k.keys()) == {10, 20, 30}
    assert m.recall_at_k[30] == pytest.approx(1.0)

    flat = m.to_dict()
    assert "roc_auc" in flat and "precision_at_10" in flat and "recall_at_30" in flat

    single = compute_scorer_metrics([1, 1, 1], [0.1, 0.2, 0.3])
    assert math.isnan(single.roc_auc)
    assert math.isnan(single.pr_auc)


def test_pipeline_metrics_deadline_and_time_to_90pct() -> None:
    # 10 valuable tiles, 8 delivered before deadline 100s, 1 at 105s, 1 missed
    events = [
        _make_event(f"t{i}", t_arrived=float(i * 10 + 10), bytes_sent=1_048_576)
        for i in range(9)
    ]
    events.append(_make_event("t9", outcome="evicted", t_arrived=None, bytes_sent=0))
    events.append(_make_event("neg", outcome="delivered", t_arrived=5.0, bytes_sent=1_048_576))

    labels = {f"t{i}": 1 for i in range(10)}
    labels["neg"] = 0

    pm = compute_pipeline_metrics(
        events,
        labels,
        deadline_s=100.0,
        scorer_compute_used_s=1.5,
        heavy_compute_used_s=8.5,
    )
    assert pm.total_tiles == 11
    assert pm.total_valuable == 10
    assert pm.delivered_valuable_by_deadline == 9  # t0..t8 arrive at 10..90 <= 100
    assert pm.valuable_recall_by_deadline == pytest.approx(0.9)
    assert pm.time_to_90pct_v == pytest.approx(90.0)
    assert pm.misses == 1
    assert pm.bytes_downlinked == 10 * 1_048_576
    assert pm.value_density == pytest.approx(0.9)
    assert pm.onboard_compute_used_s == pytest.approx(10.0)


def test_pipeline_metrics_never_hits_90pct_and_raw_only() -> None:
    events = [
        _make_event("t0", t_arrived=5.0, raw_sent_at=None, bytes_sent=256),
        _make_event("t1", t_arrived=10.0, raw_sent_at=10.0, bytes_sent=1024),
    ]
    labels = {"t0": 1, "t1": 1}

    pm = compute_pipeline_metrics(events, labels, raw_only=True)
    assert pm.delivered_valuable_by_deadline == 1
    assert pm.time_to_90pct_v is None
    assert pm.misses == 1

    times, fracs = compute_cumulative_value_curve(events, labels, raw_only=False)
    np.testing.assert_allclose(times, [5.0, 10.0])
    np.testing.assert_allclose(fracs, [0.5, 1.0])
