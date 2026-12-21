"""Pipeline metrics (E2/E3): recall by deadline, time to 90% of V, value density, misses."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np

from capstone.pipeline.runner import TileEvent


@dataclass(frozen=True)
class PipelineMetrics:
    """Aggregate end-to-end metrics for a single pipeline execution run."""

    total_tiles: int
    total_valuable: int
    delivered_valuable_by_deadline: int
    valuable_recall_by_deadline: float
    time_to_90pct_v: float | None
    bytes_downlinked: int
    value_density: float
    scorer_compute_used_s: float
    heavy_compute_used_s: float
    onboard_compute_used_s: float
    misses: int

    def to_dict(self) -> dict[str, float | int | None]:
        """Return a flat dictionary suitable for CSV serialization."""
        return {
            "total_tiles": self.total_tiles,
            "total_valuable": self.total_valuable,
            "delivered_valuable_by_deadline": self.delivered_valuable_by_deadline,
            "valuable_recall_by_deadline": self.valuable_recall_by_deadline,
            "time_to_90pct_v": self.time_to_90pct_v,
            "bytes_downlinked": self.bytes_downlinked,
            "value_density": self.value_density,
            "scorer_compute_used_s": self.scorer_compute_used_s,
            "heavy_compute_used_s": self.heavy_compute_used_s,
            "onboard_compute_used_s": self.onboard_compute_used_s,
            "misses": self.misses,
        }


def _arrival_time_for_event(ev: TileEvent, raw_only: bool = False) -> float | None:
    """Return the effective ground arrival timestamp for a tile event."""
    if raw_only:
        return ev.raw_sent_at
    return ev.t_arrived_ground


def compute_cumulative_value_curve(
    tile_events: Sequence[TileEvent],
    labels_by_id: Mapping[str, int],
    deadline_s: float | None = None,
    raw_only: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (times_s, cumulative_fraction_of_v) for valuable tiles delivered over time."""
    total_v = sum(
        1 for ev in tile_events if labels_by_id.get(ev.tile_id, 0) == 1
    )
    if total_v == 0:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)

    arrivals: list[float] = []
    for ev in tile_events:
        if labels_by_id.get(ev.tile_id, 0) != 1:
            continue
        t_arr = _arrival_time_for_event(ev, raw_only=raw_only)
        if t_arr is None:
            continue
        if deadline_s is not None and t_arr > deadline_s:
            continue
        arrivals.append(float(t_arr))

    if not arrivals:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)

    arrivals.sort()
    times = np.asarray(arrivals, dtype=np.float64)
    fractions = np.arange(1, len(arrivals) + 1, dtype=np.float64) / float(total_v)
    return times, fractions


def compute_pipeline_metrics(
    tile_events: Sequence[TileEvent],
    labels_by_id: Mapping[str, int],
    deadline_s: float | None = None,
    scorer_compute_used_s: float = 0.0,
    heavy_compute_used_s: float = 0.0,
    delivery_fraction_target: float = 0.90,
    raw_only: bool = False,
) -> PipelineMetrics:
    """Compute E2/E3 pipeline evaluation metrics from per-tile events and ground-truth labels.

    Args:
        tile_events: Per-tile lifecycle events emitted by the pipeline runner.
        labels_by_id: Mapping from tile_id to binary ground-truth label (0 or 1).
        deadline_s: Optional delivery deadline in seconds. When None, all deliveries count.
        scorer_compute_used_s: Simulated onboard seconds consumed by the lightweight scorer.
        heavy_compute_used_s: Simulated onboard seconds consumed by the heavy model.
        delivery_fraction_target: Target fraction of total valuable tiles for time_to_90pct_v.
        raw_only: If True, only count a valuable tile as delivered when its raw payload arrives.
    """
    if not (0.0 < delivery_fraction_target <= 1.0):
        raise ValueError(
            f"delivery_fraction_target must be in (0.0, 1.0], got {delivery_fraction_target}"
        )

    total_tiles = len(tile_events)
    total_valuable = sum(1 for ev in tile_events if labels_by_id.get(ev.tile_id, 0) == 1)

    valuable_arrivals: list[float] = []
    bytes_downlinked = 0
    valuable_bytes_downlinked = 0

    for ev in tile_events:
        bytes_downlinked += int(ev.bytes_sent)
        if labels_by_id.get(ev.tile_id, 0) != 1:
            continue
        t_arr = _arrival_time_for_event(ev, raw_only=raw_only)
        if t_arr is None:
            continue
        if deadline_s is None or t_arr <= deadline_s:
            valuable_arrivals.append(float(t_arr))
            valuable_bytes_downlinked += int(ev.bytes_sent)

    valuable_arrivals.sort()
    delivered_v = len(valuable_arrivals)
    recall = float(delivered_v / total_valuable) if total_valuable > 0 else 0.0
    misses = total_valuable - delivered_v

    time_to_target: float | None = None
    if total_valuable > 0:
        needed = math.ceil(delivery_fraction_target * total_valuable)
        if delivered_v >= needed:
            time_to_target = float(valuable_arrivals[needed - 1])

    value_density = (
        float(valuable_bytes_downlinked / bytes_downlinked)
        if bytes_downlinked > 0
        else 0.0
    )

    onboard_compute_s = float(scorer_compute_used_s + heavy_compute_used_s)

    return PipelineMetrics(
        total_tiles=total_tiles,
        total_valuable=total_valuable,
        delivered_valuable_by_deadline=delivered_v,
        valuable_recall_by_deadline=recall,
        time_to_90pct_v=time_to_target,
        bytes_downlinked=bytes_downlinked,
        value_density=value_density,
        scorer_compute_used_s=float(scorer_compute_used_s),
        heavy_compute_used_s=float(heavy_compute_used_s),
        onboard_compute_used_s=onboard_compute_s,
        misses=misses,
    )
