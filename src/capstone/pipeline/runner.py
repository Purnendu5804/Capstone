"""End-to-end pipeline runner orchestrating tile ingest, scoring, queueing, and downlink."""

from __future__ import annotations

import csv
import json
from collections import deque
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from capstone.contracts.types import ScoreResult, Tile, TileSource
from capstone.downlink.simulator import DeliveredTile, DownlinkSimulator, Pass
from capstone.pipeline.queue import BoundedPriorityQueue
from capstone.reference import ReferenceTable
from capstone.scorers.base import Scorer, timed_score

RUN_LOG_COLUMNS = [
    "scene_id",
    "tile_id",
    "policy",
    "budget_config",
    "t_captured",
    "t_scored",
    "score",
    "scoring_cost_s",
    "t_enqueued",
    "outcome",
    "t_arrived_ground",
    "bytes_sent",
    "is_valuable",
    "processed",
    "t_processed",
    "heavy_cost_s",
    "result_sent_at",
    "raw_sent_at",
    "is_valuable_flagged",
]


@dataclass(frozen=True)
class TileEvent:
    """Per-tile lifecycle telemetry recorded during a pipeline run."""

    tile_id: str
    scene_id: str
    t_captured: float
    t_score_start: float | None
    t_scored: float | None
    score: float | None
    scoring_cost_s: float | None
    t_enqueued: float | None
    outcome: str
    t_arrived_ground: float | None
    bytes_sent: int
    processed: bool = False
    t_processed: float | None = None
    heavy_cost_s: float | None = None
    result_sent_at: float | None = None
    raw_sent_at: float | None = None
    is_valuable_flagged: bool | None = None


@dataclass(frozen=True)
class RunResult:
    """Telemetry and outcome data from a complete pipeline execution run."""

    delivered_tiles: list[DeliveredTile]
    evicted_tile_ids: list[str]
    rejected_tile_ids: list[str]
    remaining_tile_ids: list[str]
    dropped_unscored_tile_ids: list[str]
    score_results: list[ScoreResult]
    total_bytes_sent: int
    pushed_count: int
    evicted_count: int
    rejected_count: int
    tile_events: list[TileEvent] = field(default_factory=list)
    scorer_compute_used_s: float = 0.0
    heavy_compute_used_s: float = 0.0
    skipped_tile_ids: list[str] = field(default_factory=list)
    not_processed_tile_ids: list[str] = field(default_factory=list)


def _score_with_override(
    scorer: Scorer,
    tile: Tile,
    cost_override: Callable[[Tile], float] | None,
) -> ScoreResult:
    """Score a tile via timed_score and apply cost_override if provided."""
    res = timed_score(scorer, tile)
    if cost_override is None:
        return res

    override_cost = float(cost_override(tile))
    if override_cost < 0.0:
        raise ValueError(f"cost_override returned negative cost: {override_cost}")

    return ScoreResult(
        tile_id=res.tile_id,
        scorer_name=res.scorer_name,
        score=res.score,
        cost_seconds=override_cost,
    )


def run_pipeline(
    source: TileSource,
    scorer: Scorer,
    queue_capacity_bytes: int,
    passes: list[Pass],
    compute_speed_factor: float = 1.0,
    input_buffer_bytes: int | None = None,
    cost_override: Callable[[Tile], float] | None = None,
) -> RunResult:
    """Stream tiles in capture order, simulate single-core scoring, queue, and downlink.

    Args:
        source: Tile provider yielding tiles in capture order.
        scorer: Scorer implementation conforming to Scorer protocol.
        queue_capacity_bytes: Max memory capacity in bytes for the priority queue.
        passes: List of non-overlapping downlink contact windows.
        compute_speed_factor: Simulated onboard seconds per measured scoring second.
        input_buffer_bytes: Max bytes for the FIFO input buffer while the scorer is busy;
            None means unlimited buffering.
        cost_override: Optional deterministic replacement for measured scoring cost (seconds).
    """
    if compute_speed_factor < 0.0:
        raise ValueError(
            f"compute_speed_factor must be non-negative, got {compute_speed_factor}"
        )
    if input_buffer_bytes is not None and input_buffer_bytes < 0:
        raise ValueError(
            f"input_buffer_bytes must be non-negative or None, got {input_buffer_bytes}"
        )

    queue = BoundedPriorityQueue(max_bytes=queue_capacity_bytes)
    simulator = DownlinkSimulator(passes)

    delivered_tiles: list[DeliveredTile] = []
    evicted_tile_ids: list[str] = []
    rejected_tile_ids: list[str] = []
    dropped_unscored_tile_ids: list[str] = []
    score_results: list[ScoreResult] = []
    tile_sizes: dict[str, int] = {}
    events_by_id: dict[str, dict[str, Any]] = {}

    tile_iter = iter(source.tiles())
    next_tile: Tile | None = next(tile_iter, None)

    pass_idx = 0
    num_passes = len(simulator.passes)

    input_buffer: deque[Tile] = deque()
    input_buffer_used = 0
    # (tile, score_res, finish_time_s) when the single simulated core is busy
    scoring_in_flight: tuple[Tile, ScoreResult, float] | None = None

    def record_delivered(deliv: list[DeliveredTile]) -> None:
        delivered_tiles.extend(deliv)
        for dt in deliv:
            ev = events_by_id[dt.tile_id]
            ev["outcome"] = "delivered"
            ev["t_arrived_ground"] = dt.sent_at_s
            ev["bytes_sent"] = tile_sizes[dt.tile_id]

    def start_scoring(tile: Tile, now_s: float) -> tuple[Tile, ScoreResult, float]:
        ev = events_by_id[tile.tile_id]
        ev["t_score_start"] = now_s
        res = _score_with_override(scorer, tile, cost_override)
        score_results.append(res)
        finish_s = now_s + res.cost_seconds * compute_speed_factor
        ev["score"] = res.score
        ev["scoring_cost_s"] = res.cost_seconds
        ev["t_scored"] = finish_s
        return (tile, res, finish_s)

    while (
        next_tile is not None
        or scoring_in_flight is not None
        or pass_idx < num_passes
    ):
        t_finish = scoring_in_flight[2] if scoring_in_flight is not None else float("inf")
        t_arrival = next_tile.timestamp if next_tile is not None else float("inf")
        t_pass = simulator.passes[pass_idx].start_s if pass_idx < num_passes else float("inf")

        earliest = min(t_finish, t_arrival, t_pass)

        # Tie-break at equal timestamps: scoring_finish -> arrival -> pass_start
        if t_finish == earliest and scoring_in_flight is not None:
            finished_tile, finished_res, now_s = scoring_in_flight
            scoring_in_flight = None

            push_result = queue.push(finished_tile, finished_res.score)
            if push_result == [finished_tile.tile_id]:
                rejected_tile_ids.append(finished_tile.tile_id)
                events_by_id[finished_tile.tile_id]["outcome"] = "rejected"
            else:
                events_by_id[finished_tile.tile_id]["t_enqueued"] = now_s
                if push_result:
                    evicted_tile_ids.extend(push_result)
                    for ev_id in push_result:
                        events_by_id[ev_id]["outcome"] = "evicted"

            if simulator.is_pass_active(now_s):
                record_delivered(simulator.transmit(queue, now_s))

            if input_buffer:
                buffered_tile = input_buffer.popleft()
                input_buffer_used -= buffered_tile.size_bytes
                scoring_in_flight = start_scoring(buffered_tile, now_s)

        elif t_arrival == earliest and next_tile is not None:
            arriving = next_tile
            next_tile = next(tile_iter, None)
            tile_sizes[arriving.tile_id] = arriving.size_bytes
            now_s = arriving.timestamp
            events_by_id[arriving.tile_id] = {
                "tile_id": arriving.tile_id,
                "scene_id": arriving.strip_id,
                "t_captured": arriving.timestamp,
                "t_score_start": None,
                "t_scored": None,
                "score": None,
                "scoring_cost_s": None,
                "t_enqueued": None,
                "outcome": None,
                "t_arrived_ground": None,
                "bytes_sent": 0,
            }

            if scoring_in_flight is None:
                scoring_in_flight = start_scoring(arriving, now_s)
            elif (
                input_buffer_bytes is None
                or input_buffer_used + arriving.size_bytes <= input_buffer_bytes
            ):
                input_buffer.append(arriving)
                input_buffer_used += arriving.size_bytes
            else:
                dropped_unscored_tile_ids.append(arriving.tile_id)
                events_by_id[arriving.tile_id]["outcome"] = "dropped_unscored"

        else:
            p = simulator.passes[pass_idx]
            pass_idx += 1
            record_delivered(simulator.transmit(queue, p.start_s))

    remaining_ids = queue.tile_ids()
    for rem_id in remaining_ids:
        events_by_id[rem_id]["outcome"] = "remaining"

    tile_events = [TileEvent(**ev) for ev in events_by_id.values()]
    total_bytes_sent = sum(tile_sizes[dt.tile_id] for dt in delivered_tiles)

    return RunResult(
        delivered_tiles=delivered_tiles,
        evicted_tile_ids=evicted_tile_ids,
        rejected_tile_ids=rejected_tile_ids,
        remaining_tile_ids=remaining_ids,
        dropped_unscored_tile_ids=dropped_unscored_tile_ids,
        score_results=score_results,
        total_bytes_sent=total_bytes_sent,
        pushed_count=queue.pushed,
        evicted_count=queue.evicted,
        rejected_count=queue.rejected,
        tile_events=tile_events,
    )


def write_run_log(
    path: Path | str,
    tile_events: Iterable[TileEvent],
    budget_config: dict[str, Any],
    policy: str = "scorer_order",
    reference: ReferenceTable | None = None,
) -> Path:
    """Write per-tile events to run_log.csv with deterministic formatting."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    budget_json = json.dumps(budget_config, sort_keys=True, separators=(",", ":"))

    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RUN_LOG_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for ev in tile_events:
            if reference is not None and ev.tile_id in reference:
                is_val: str | int = reference.lookup(ev.tile_id).is_valuable
            else:
                is_val = ""

            writer.writerow(
                {
                    "scene_id": ev.scene_id,
                    "tile_id": ev.tile_id,
                    "policy": policy,
                    "budget_config": budget_json,
                    "t_captured": ev.t_captured,
                    "t_scored": "" if ev.t_scored is None else ev.t_scored,
                    "score": "" if ev.score is None else ev.score,
                    "scoring_cost_s": "" if ev.scoring_cost_s is None else ev.scoring_cost_s,
                    "t_enqueued": "" if ev.t_enqueued is None else ev.t_enqueued,
                    "outcome": ev.outcome,
                    "t_arrived_ground": (
                        "" if ev.t_arrived_ground is None else ev.t_arrived_ground
                    ),
                    "bytes_sent": ev.bytes_sent,
                    "is_valuable": is_val,
                    "processed": ev.processed,
                    "t_processed": "" if ev.t_processed is None else ev.t_processed,
                    "heavy_cost_s": "" if ev.heavy_cost_s is None else ev.heavy_cost_s,
                    "result_sent_at": (
                        "" if ev.result_sent_at is None else ev.result_sent_at
                    ),
                    "raw_sent_at": "" if ev.raw_sent_at is None else ev.raw_sent_at,
                    "is_valuable_flagged": (
                        "" if ev.is_valuable_flagged is None else ev.is_valuable_flagged
                    ),
                }
            )

    return out_path
