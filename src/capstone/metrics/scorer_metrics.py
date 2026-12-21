"""Scorer quality metrics (E1): ROC-AUC, PR-AUC, Precision@k, Recall@k."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

DEFAULT_K_FRACTIONS: tuple[float, ...] = (0.10, 0.20, 0.30)


@dataclass(frozen=True)
class ScorerMetrics:
    """Summary ranking and classification metrics for a tile scorer."""

    roc_auc: float
    pr_auc: float
    precision_at_k: dict[int, float]
    recall_at_k: dict[int, float]

    def to_dict(self) -> dict[str, float]:
        """Return a flat dictionary suitable for CSV serialization."""
        out: dict[str, float] = {
            "roc_auc": self.roc_auc,
            "pr_auc": self.pr_auc,
        }
        for pct in sorted(self.precision_at_k.keys()):
            out[f"precision_at_{pct}"] = self.precision_at_k[pct]
            out[f"recall_at_{pct}"] = self.recall_at_k[pct]
        return out


def compute_precision_recall_at_k(
    y_true: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    k_fraction: float,
) -> tuple[float, float]:
    """Compute (Precision@k, Recall@k) for top k_fraction of tiles ranked by score.

    Uses deterministic stable sorting in descending score order.
    """
    if not (0.0 < k_fraction <= 1.0):
        raise ValueError(f"k_fraction must be in (0.0, 1.0], got {k_fraction}")

    y_arr = np.asarray(y_true, dtype=np.int64)
    s_arr = np.asarray(scores, dtype=np.float64)

    if y_arr.ndim != 1 or s_arr.ndim != 1:
        raise ValueError("y_true and scores must be 1-dimensional")
    if len(y_arr) == 0:
        raise ValueError("y_true and scores must not be empty")
    if len(y_arr) != len(s_arr):
        raise ValueError(
            f"Length mismatch: len(y_true)={len(y_arr)} != len(scores)={len(s_arr)}"
        )

    n = len(y_arr)
    k = max(1, min(n, math.ceil(k_fraction * n)))

    # Stable mergesort preserves original order on ties
    top_indices = np.argsort(-s_arr, kind="mergesort")[:k]
    tp = int(np.sum(y_arr[top_indices] == 1))
    total_pos = int(np.sum(y_arr == 1))

    precision = float(tp / k)
    recall = float(tp / total_pos) if total_pos > 0 else 0.0
    return precision, recall


def compute_scorer_metrics(
    y_true: Sequence[int] | np.ndarray,
    scores: Sequence[float] | np.ndarray,
    k_fractions: Sequence[float] = DEFAULT_K_FRACTIONS,
) -> ScorerMetrics:
    """Compute ROC-AUC, PR-AUC, Precision@k, and Recall@k for a scorer."""
    y_arr = np.asarray(y_true, dtype=np.int64)
    s_arr = np.asarray(scores, dtype=np.float64)

    if y_arr.ndim != 1 or s_arr.ndim != 1:
        raise ValueError("y_true and scores must be 1-dimensional")
    if len(y_arr) == 0:
        raise ValueError("y_true and scores must not be empty")
    if len(y_arr) != len(s_arr):
        raise ValueError(
            f"Length mismatch: len(y_true)={len(y_arr)} != len(scores)={len(s_arr)}"
        )

    unique_labels = set(np.unique(y_arr).tolist())
    if not unique_labels.issubset({0, 1}):
        raise ValueError(f"y_true must contain only 0 and 1, got {sorted(unique_labels)}")

    if len(unique_labels) < 2:
        roc_auc = float("nan")
        pr_auc = float("nan")
    else:
        roc_auc = float(roc_auc_score(y_arr, s_arr))
        pr_auc = float(average_precision_score(y_arr, s_arr))

    precision_at_k: dict[int, float] = {}
    recall_at_k: dict[int, float] = {}
    for frac in k_fractions:
        pct = round(frac * 100)
        p_k, r_k = compute_precision_recall_at_k(y_arr, s_arr, frac)
        precision_at_k[pct] = p_k
        recall_at_k[pct] = r_k

    return ScorerMetrics(
        roc_auc=roc_auc,
        pr_auc=pr_auc,
        precision_at_k=precision_at_k,
        recall_at_k=recall_at_k,
    )
