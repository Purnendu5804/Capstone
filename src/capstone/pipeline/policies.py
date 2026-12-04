"""Policy-driven dual-core pipeline simulation (p0, p1, p2, p3, oracle)."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from typing import Any

from capstone.contracts.types import ResultItem, ScoreResult, Tile, TileSource
from capstone.downlink.simulator import DeliveredTile, DownlinkSimulator, Pass
from capstone.models.base import HeavyModel, InferenceResult
from capstone.pipeline.queue import BoundedPriorityQueue
from capstone.pipeline.runner import RunResult, TileEvent, _score_with_override
from capstone.reference import ReferenceTable
from capstone.scorers.base import Scorer

POLICY_NAMES = ("p0", "p1", "p2", "p3", "oracle")


def _init_tile_event(tile: Tile) -> dict[str, Any]:
    """Create initial mutable event record for a captured tile."""
    return {
        "tile_id": tile.tile_id,
        "scene_id": tile.strip_id,
        "t_captured": tile.timestamp,
        "t_score_start": None,
        "t_scored": None,
        "score": None,
        "scoring_cost_s": None,
        "t_enqueued": None,
        "outcome": None,
        "t_arrived_ground": None,
        "bytes_sent": 0,
        "processed": False,
        "t_processed": None,
        "heavy_cost_s": None,
        "result_sent_at": None,
        "raw_sent_at": None,
        "is_valuable_flagged": None,
    }


def _resolve_oracle_valuable(
    tile: Tile,
    reference: ReferenceTable | None,
    heavy_model: HeavyModel | None,
) -> bool:
    """Determine ground-truth value for the oracle policy."""
    if reference is not None and tile.tile_id in reference:
        return bool(reference.lookup(tile.tile_id).is_valuable)
    if heavy_model is not None:
        return heavy_model.infer(tile).is_valuable
    raise ValueError("oracle policy requires either reference or heavy_model")


def run_policy_pipeline(
    source: TileSource,
    policy: str,
    queue_capacity_bytes: int,
    passes: list[Pass],
    scorer: Scorer | None = None,
    heavy_model: HeavyModel | None = None,
    downlink_buffer_bytes: int | None = None,
    input_buffer_bytes: int | None = None,
    compute_speed_factor: float = 1.0,
    heavy_speed_factor: float = 1.0,
    compute_budget_s: float | None = None,
    result_bytes: int = 256,
    skip_threshold: float = 0.0,
    cost_override: Callable[[Tile], float] | None = None,
    heavy_cost_override: Callable[[Tile], float] | None = None,
    reference: ReferenceTable | None = None,
) -> RunResult:
    """Execute the dual-core onboard pipeline under a specified policy (p0..p3, oracle)."""
    if policy not in POLICY_NAMES:
        raise ValueError(f"policy must be one of {POLICY_NAMES}, got {policy!r}")
    if policy in ("p2", "p3") and scorer is None:
        raise ValueError(f"policy {policy!r} requires a scorer")
    if policy in ("p1", "p2", "p3") and heavy_model is None:
        raise ValueError(f"policy {policy!r} requires a heavy_model")
    if compute_speed_factor < 0.0 or heavy_speed_factor < 0.0:
        raise ValueError("speed factors must be non-negative")
    if compute_budget_s is not None and compute_budget_s < 0.0:
        raise ValueError(f"compute_budget_s must be non-negative, got {compute_budget_s}")
    if input_buffer_bytes is not None and input_buffer_bytes < 0:
        raise ValueError(f"input_buffer_bytes must be non-negative, got {input_buffer_bytes}")

    dl_cap = downlink_buffer_bytes if downlink_buffer_bytes is not None else queue_capacity_bytes
    pending_queue = BoundedPriorityQueue(max_bytes=queue_capacity_bytes)
    downlink_queue = BoundedPriorityQueue(max_bytes=dl_cap)
    simulator = DownlinkSimulator(passes)

    delivered_tiles: list[DeliveredTile] = []
    score_results: list[ScoreResult] = []
    events_by_id: dict[str, dict[str, Any]] = {}
    tile_sizes: dict[str, int] = {}

    # Track per-key eviction/rejection on downlink_queue
    dl_evicted_raw: set[str] = set()
    dl_rejected_raw: set[str] = set()
    dl_evicted_res: set[str] = set()
    dl_rejected_res: set[str] = set()
    pending_evicted: set[str] = set()
    pending_rejected: set[str] = set()

    remaining_budget_s = float(compute_budget_s) if compute_budget_s is not None else float("inf")
    scorer_compute_used_s = 0.0
    heavy_compute_used_s = 0.0
    heavy_stopped = False

    tile_iter = iter(source.tiles())
    next_tile: Tile | None = next(tile_iter, None)
    pass_idx = 0
    num_passes = len(simulator.passes)

    input_buffer: deque[Tile] = deque()
    input_buffer_used = 0
    scoring_in_flight: tuple[Tile, ScoreResult, float] | None = None
    # (tile, inference_result, raw_heavy_cost, finish_time_s)
    heavy_in_flight: tuple[Tile, InferenceResult, float, float] | None = None

    def _key_to_tile_id(key: str) -> str:
        return key.removeprefix("result:")

    def _record_dl_push_outcome(keys: list[str], pushed_key: str) -> None:
        is_res_push = pushed_key.startswith("result:")
        if keys == [pushed_key]:
            tid = _key_to_tile_id(pushed_key)
            if is_res_push:
                dl_rejected_res.add(tid)
            else:
                dl_rejected_raw.add(tid)
            return
        for k in keys:
            tid = _key_to_tile_id(k)
            if k.startswith("result:"):
                dl_evicted_res.add(tid)
            else:
                dl_evicted_raw.add(tid)

    def _record_delivered(deliv: list[DeliveredTile]) -> None:
        delivered_tiles.extend(deliv)
        for dt in deliv:
            ev = events_by_id[dt.tile_id]
            ev["bytes_sent"] += dt.size_bytes
            if dt.kind == "result":
                ev["result_sent_at"] = dt.sent_at_s
                if ev["t_arrived_ground"] is None:
                    ev["t_arrived_ground"] = dt.sent_at_s
            else:
                ev["raw_sent_at"] = dt.sent_at_s
                ev["t_arrived_ground"] = dt.sent_at_s

    def _start_scoring(tile: Tile, now_s: float) -> tuple[Tile, ScoreResult, float]:
        nonlocal remaining_budget_s, scorer_compute_used_s
        assert scorer is not None
        ev = events_by_id[tile.tile_id]
        ev["t_score_start"] = now_s
        res = _score_with_override(scorer, tile, cost_override)
        score_results.append(res)
        scaled = res.cost_seconds * compute_speed_factor
        scorer_compute_used_s += scaled
        if compute_budget_s is not None:
            remaining_budget_s = max(0.0, remaining_budget_s - scaled)
        finish_s = now_s + scaled
        ev["score"] = res.score
        ev["scoring_cost_s"] = res.cost_seconds
        ev["t_scored"] = finish_s
        return (tile, res, finish_s)

    def _try_start_heavy(now_s: float) -> None:
        nonlocal heavy_in_flight, heavy_stopped, remaining_budget_s, heavy_compute_used_s
        if policy not in ("p1", "p2", "p3") or heavy_in_flight is not None or heavy_stopped:
            return
        if len(pending_queue) == 0:
            return
        assert heavy_model is not None

        best_entry = pending_queue.peek_best()
        if best_entry is None:
            return
        cand_tile = best_entry.tile
        raw_cost = (
            float(heavy_cost_override(cand_tile)) if heavy_cost_override is not None else 1.0
        )
        if raw_cost < 0.0:
            raise ValueError(f"heavy_cost_override returned negative cost: {raw_cost}")
        scaled_cost = raw_cost * heavy_speed_factor

        if compute_budget_s is not None and scaled_cost > remaining_budget_s + 1e-12:
            heavy_stopped = True
            return

        popped = pending_queue.pop_best()
        if popped is None:
            return
        if compute_budget_s is not None:
            remaining_budget_s -= scaled_cost
        heavy_compute_used_s += scaled_cost

        inf_res = heavy_model.infer(popped.tile)
        heavy_in_flight = (popped.tile, inf_res, raw_cost, now_s + scaled_cost)

    def _push_pending(tile: Tile, pending_score: float, now_s: float) -> None:
        res_keys = pending_queue.push(tile, pending_score)
        if res_keys == [tile.tile_id]:
            pending_rejected.add(tile.tile_id)
        else:
            events_by_id[tile.tile_id]["t_enqueued"] = now_s
            for ev_id in res_keys:
                pending_evicted.add(ev_id)

    while (
        next_tile is not None
        or scoring_in_flight is not None
        or heavy_in_flight is not None
        or pass_idx < num_passes
    ):
        t_score_fin = scoring_in_flight[2] if scoring_in_flight is not None else float("inf")
        t_heavy_fin = heavy_in_flight[3] if heavy_in_flight is not None else float("inf")
        t_arrival = next_tile.timestamp if next_tile is not None else float("inf")
        t_pass = simulator.passes[pass_idx].start_s if pass_idx < num_passes else float("inf")

        earliest = min(t_score_fin, t_heavy_fin, t_arrival, t_pass)

        # Tie-break: scoring_finish -> heavy_finish -> arrival -> pass_start
        if t_score_fin == earliest and scoring_in_flight is not None:
            finished_tile, finished_res, now_s = scoring_in_flight
            scoring_in_flight = None

            if policy == "p2" and finished_res.score < skip_threshold:
                events_by_id[finished_tile.tile_id]["outcome"] = "skipped"
            else:
                p_score = (
                    -finished_tile.timestamp if policy == "p2" else finished_res.score
                )
                _push_pending(finished_tile, p_score, now_s)
                _try_start_heavy(now_s)

            if input_buffer:
                buf_tile = input_buffer.popleft()
                input_buffer_used -= buf_tile.size_bytes
                scoring_in_flight = _start_scoring(buf_tile, now_s)

        elif t_heavy_fin == earliest and heavy_in_flight is not None:
            proc_tile, inf_res, raw_h_cost, now_s = heavy_in_flight
            heavy_in_flight = None

            ev = events_by_id[proc_tile.tile_id]
            ev["processed"] = True
            ev["t_processed"] = now_s
            ev["heavy_cost_s"] = raw_h_cost
            ev["is_valuable_flagged"] = inf_res.is_valuable

            # Enqueue compact RESULT item with priority strictly above all RAW items
            res_item = ResultItem(
                tile_id=proc_tile.tile_id,
                size_bytes=result_bytes,
                is_valuable=inf_res.is_valuable,
                confidence=inf_res.confidence,
                capture_timestamp=proc_tile.timestamp,
            )
            res_push = downlink_queue.push(res_item, 1_000_000.0 + inf_res.confidence)
            _record_dl_push_outcome(res_push, res_item.key)

            # Enqueue RAW tile only if heavy model flagged it valuable
            if inf_res.is_valuable:
                raw_push = downlink_queue.push(proc_tile, float(inf_res.confidence))
                _record_dl_push_outcome(raw_push, proc_tile.key)
                if raw_push != [proc_tile.key]:
                    ev["t_enqueued"] = now_s

            if simulator.is_pass_active(now_s):
                _record_delivered(simulator.transmit(downlink_queue, now_s))

            _try_start_heavy(now_s)

        elif t_arrival == earliest and next_tile is not None:
            arriving = next_tile
            next_tile = next(tile_iter, None)
            tile_sizes[arriving.tile_id] = arriving.size_bytes
            now_s = arriving.timestamp
            events_by_id[arriving.tile_id] = _init_tile_event(arriving)

            if policy == "p0":
                dl_push = downlink_queue.push(arriving, 0.0)
                _record_dl_push_outcome(dl_push, arriving.key)
                if dl_push != [arriving.key]:
                    events_by_id[arriving.tile_id]["t_enqueued"] = now_s
                if simulator.is_pass_active(now_s):
                    _record_delivered(simulator.transmit(downlink_queue, now_s))

            elif policy == "oracle":
                if _resolve_oracle_valuable(arriving, reference, heavy_model):
                    dl_push = downlink_queue.push(arriving, 1.0)
                    _record_dl_push_outcome(dl_push, arriving.key)
                    if dl_push != [arriving.key]:
                        events_by_id[arriving.tile_id]["t_enqueued"] = now_s
                    if simulator.is_pass_active(now_s):
                        _record_delivered(simulator.transmit(downlink_queue, now_s))
                else:
                    events_by_id[arriving.tile_id]["outcome"] = "skipped"

            elif policy == "p1":
                _push_pending(arriving, -arriving.timestamp, now_s)
                _try_start_heavy(now_s)

            else:
                # p2 or p3: enter scoring core or bounded input buffer
                if scoring_in_flight is None:
                    scoring_in_flight = _start_scoring(arriving, now_s)
                elif (
                    input_buffer_bytes is None
                    or input_buffer_used + arriving.size_bytes <= input_buffer_bytes
                ):
                    input_buffer.append(arriving)
                    input_buffer_used += arriving.size_bytes
                else:
                    events_by_id[arriving.tile_id]["outcome"] = "dropped_unscored"

        else:
            p = simulator.passes[pass_idx]
            pass_idx += 1
            _record_delivered(simulator.transmit(downlink_queue, p.start_s))

    # Assign final outcomes so every tile is partitioned into exactly one category
    pending_remaining = {e.tile_id for e in pending_queue.entries()}
    dl_remaining_raw = {e.tile_id for e in downlink_queue.entries() if e.kind == "raw"}
    dl_remaining_res = {e.tile_id for e in downlink_queue.entries() if e.kind == "result"}

    delivered_ids_set = {dt.tile_id for dt in delivered_tiles}
    evicted_tile_ids: list[str] = []
    rejected_tile_ids: list[str] = []
    remaining_tile_ids: list[str] = []
    dropped_unscored_tile_ids: list[str] = []
    skipped_tile_ids: list[str] = []
    not_processed_tile_ids: list[str] = []

    for tid, ev in events_by_id.items():
        if ev["outcome"] == "dropped_unscored":
            dropped_unscored_tile_ids.append(tid)
        elif ev["outcome"] == "skipped":
            skipped_tile_ids.append(tid)
        elif tid in pending_evicted:
            ev["outcome"] = "evicted"
            evicted_tile_ids.append(tid)
        elif tid in pending_rejected:
            ev["outcome"] = "rejected"
            rejected_tile_ids.append(tid)
        elif tid in pending_remaining:
            ev["outcome"] = "not_processed"
            not_processed_tile_ids.append(tid)
        elif tid in delivered_ids_set:
            ev["outcome"] = "delivered"
        elif tid in dl_evicted_raw or tid in dl_evicted_res:
            ev["outcome"] = "evicted"
            evicted_tile_ids.append(tid)
        elif tid in dl_rejected_raw or tid in dl_rejected_res:
            ev["outcome"] = "rejected"
            rejected_tile_ids.append(tid)
        elif tid in dl_remaining_raw or tid in dl_remaining_res:
            ev["outcome"] = "remaining"
            remaining_tile_ids.append(tid)
        else:
            ev["outcome"] = "not_processed"
            not_processed_tile_ids.append(tid)

    tile_events = [TileEvent(**ev) for ev in events_by_id.values()]
    total_bytes_sent = sum(ev.bytes_sent for ev in tile_events)

    return RunResult(
        delivered_tiles=delivered_tiles,
        evicted_tile_ids=evicted_tile_ids,
        rejected_tile_ids=rejected_tile_ids,
        remaining_tile_ids=remaining_tile_ids,
        dropped_unscored_tile_ids=dropped_unscored_tile_ids,
        score_results=score_results,
        total_bytes_sent=total_bytes_sent,
        pushed_count=downlink_queue.pushed,
        evicted_count=downlink_queue.evicted,
        rejected_count=downlink_queue.rejected,
        tile_events=tile_events,
        scorer_compute_used_s=scorer_compute_used_s,
        heavy_compute_used_s=heavy_compute_used_s,
        skipped_tile_ids=skipped_tile_ids,
        not_processed_tile_ids=not_processed_tile_ids,
    )
