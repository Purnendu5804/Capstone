"""Tests for Step 5 policies (p0, p1, p2, p3, oracle), compute budget, and log partitioning."""

import csv
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from capstone.cli import main
from capstone.contracts.types import Tile
from capstone.downlink.simulator import Pass
from capstone.models.mock import MockHeavyModel
from capstone.pipeline.policies import run_policy_pipeline
from capstone.pipeline.runner import RUN_LOG_COLUMNS
from capstone.reference import ReferenceTable
from capstone.scorers.registry import build_scorer
from capstone.sources.folder import save_tiles_to_folder
from capstone.sources.synthetic import SyntheticTileSource


class _ListSource:
    def __init__(self, tiles: list[Tile]) -> None:
        self._tiles = tiles

    def tiles(self) -> Iterator[Tile]:
        yield from self._tiles


def _make_valued_tile(tile_id: str, timestamp: float, high_edge: bool) -> Tile:
    pixels = np.full((16, 16, 4), 1000, dtype=np.uint16)
    if high_edge:
        pixels[:, :8, :] = 1000
        pixels[:, 8:, :] = 9000
    return Tile(
        tile_id=tile_id,
        strip_id="strip_01",
        row=0,
        col=0,
        pixels=pixels,
        band_names=("B02", "B03", "B04", "B08"),
        timestamp=timestamp,
    )


def _assert_partition(res, total_tiles: int) -> None:
    """Assert that outcomes partition all tiles exactly once."""
    valid_outcomes = {
        "delivered",
        "evicted",
        "rejected",
        "remaining",
        "dropped_unscored",
        "skipped",
        "not_processed",
    }
    assert len(res.tile_events) == total_tiles
    seen = set()
    for ev in res.tile_events:
        assert ev.outcome in valid_outcomes
        assert ev.tile_id not in seen
        seen.add(ev.tile_id)


class TestPolicies:
    """Tests for p0, p1, p2, p3, and oracle policies."""

    def test_p0_delivers_in_capture_order(self) -> None:
        tiles = [_make_valued_tile(f"t_{i:02d}", float(i * 2), i % 2 == 0) for i in range(5)]
        tile_size = tiles[0].size_bytes
        passes = [Pass(start_s=20.0, duration_s=10.0, bandwidth_bytes_per_s=float(tile_size))]

        res = run_policy_pipeline(
            source=_ListSource(tiles),
            policy="p0",
            queue_capacity_bytes=tile_size * 10,
            downlink_buffer_bytes=tile_size * 10,
            passes=passes,
        )
        _assert_partition(res, 5)
        assert res.scorer_compute_used_s == 0.0
        assert res.heavy_compute_used_s == 0.0
        delivered_ids = [dt.tile_id for dt in res.delivered_tiles]
        assert delivered_ids == [t.tile_id for t in tiles]

    def test_p1_and_p3_differ_only_in_processing_order(self) -> None:
        # 4 tiles: t_0, t_1 (low), t_2, t_3 (high). All arrive before heavy finishes t_0.
        tiles = [
            _make_valued_tile("t_0", 0.0, high_edge=False),
            _make_valued_tile("t_1", 1.0, high_edge=False),
            _make_valued_tile("t_2", 2.0, high_edge=True),
            _make_valued_tile("t_3", 3.0, high_edge=True),
        ]
        tile_size = tiles[0].size_bytes
        heavy = MockHeavyModel(valuable_tile_ids={"t_2", "t_3"})
        scorer = build_scorer("s2")
        passes = [Pass(start_s=100.0, duration_s=10.0, bandwidth_bytes_per_s=float(tile_size * 5))]

        res_p1 = run_policy_pipeline(
            source=_ListSource(tiles),
            policy="p1",
            queue_capacity_bytes=tile_size * 10,
            downlink_buffer_bytes=tile_size * 10,
            passes=passes,
            heavy_model=heavy,
            heavy_cost_override=lambda _t: 5.0,
        )
        res_p3 = run_policy_pipeline(
            source=_ListSource(tiles),
            policy="p3",
            queue_capacity_bytes=tile_size * 10,
            downlink_buffer_bytes=tile_size * 10,
            passes=passes,
            scorer=scorer,
            heavy_model=heavy,
            cost_override=lambda _t: 0.01,
            heavy_cost_override=lambda _t: 5.0,
        )

        _assert_partition(res_p1, 4)
        _assert_partition(res_p3, 4)

        p1_order = [
            ev.tile_id for ev in sorted(res_p1.tile_events, key=lambda e: e.t_processed or 0.0)
        ]
        p3_order = [
            ev.tile_id for ev in sorted(res_p3.tile_events, key=lambda e: e.t_processed or 0.0)
        ]
        # p1 processes in capture order (t_0, t_1, t_2, t_3)
        assert p1_order == ["t_0", "t_1", "t_2", "t_3"]
        # p3 processes t_0 (arrived first while core was idle), then high-scored t_2, t_3 before t_1
        assert p3_order[0] == "t_0"
        assert set(p3_order[1:3]) == {"t_2", "t_3"}
        assert p3_order[3] == "t_1"

    def test_p3_processes_more_valuable_tiles_than_p1_under_tight_budget(self) -> None:
        # t_0..t_3 arrive at t=0 (all available in pending queue before heavy starts?
        # With t=0.0, t=0.01, t=0.02, t=0.03 and scorer cost 0.001, t_0 starts at t=0.0 in p1,
        # while in p3 t_0..t_3 are scored by t=0.004, or we make t_0 valuable and t_1..t_3 mixed).
        # Specifically: t_0 (low), t_1 (low), t_2 (high), t_3 (high).
        # Budget = 2.05s; heavy_cost = 1.0s; scorer_cost = 0.01s (total scorer = 0.04s).
        # Under p1: processes t_0 (low), t_1 (low) -> 0 valuable tiles!
        # Under p3: if t_0 starts at t=0, t_0 (low) is processed (1.0s), then t_2 (high) is processed (1.0s)!
        # Total valuable processed: p3 (1) > p1 (0).
        tiles = [
            _make_valued_tile("t_0", 0.0, high_edge=False),
            _make_valued_tile("t_1", 0.1, high_edge=False),
            _make_valued_tile("t_2", 0.2, high_edge=True),
            _make_valued_tile("t_3", 0.3, high_edge=True),
        ]
        tile_size = tiles[0].size_bytes
        heavy = MockHeavyModel(valuable_tile_ids={"t_2", "t_3"})
        scorer = build_scorer("s2")
        passes = [Pass(start_s=50.0, duration_s=10.0, bandwidth_bytes_per_s=float(tile_size * 5))]

        res_p1 = run_policy_pipeline(
            source=_ListSource(tiles),
            policy="p1",
            queue_capacity_bytes=tile_size * 10,
            downlink_buffer_bytes=tile_size * 10,
            passes=passes,
            heavy_model=heavy,
            compute_budget_s=2.05,
            heavy_cost_override=lambda _t: 1.0,
        )
        res_p3 = run_policy_pipeline(
            source=_ListSource(tiles),
            policy="p3",
            queue_capacity_bytes=tile_size * 10,
            downlink_buffer_bytes=tile_size * 10,
            passes=passes,
            scorer=scorer,
            heavy_model=heavy,
            compute_budget_s=2.05,
            cost_override=lambda _t: 0.01,
            heavy_cost_override=lambda _t: 1.0,
        )

        p1_val = sum(1 for ev in res_p1.tile_events if ev.processed and ev.is_valuable_flagged)
        p3_val = sum(1 for ev in res_p3.tile_events if ev.processed and ev.is_valuable_flagged)
        assert p3_val > p1_val
        assert res_p1.heavy_compute_used_s <= 2.05
        assert res_p3.scorer_compute_used_s + res_p3.heavy_compute_used_s <= 2.05

    def test_scorer_cost_reduces_heavy_budget_and_never_exceeds_budget(self) -> None:
        tiles = [_make_valued_tile(f"t_{i}", float(i) * 0.01, True) for i in range(4)]
        tile_size = tiles[0].size_bytes
        heavy = MockHeavyModel(valuable_tile_ids={t.tile_id for t in tiles})
        scorer = build_scorer("s2")
        passes = [Pass(start_s=50.0, duration_s=10.0, bandwidth_bytes_per_s=float(tile_size * 5))]

        # Budget = 2.5s. Scorer takes 0.25s per tile (1.0s total for 4 tiles).
        # Remaining heavy budget after scoring = 1.5s -> only 1 tile (1.0s) can be heavy-processed!
        res = run_policy_pipeline(
            source=_ListSource(tiles),
            policy="p3",
            queue_capacity_bytes=tile_size * 10,
            downlink_buffer_bytes=tile_size * 10,
            passes=passes,
            scorer=scorer,
            heavy_model=heavy,
            compute_budget_s=2.5,
            cost_override=lambda _t: 0.25,
            heavy_cost_override=lambda _t: 1.0,
        )
        _assert_partition(res, 4)
        assert res.scorer_compute_used_s == 1.0
        assert res.heavy_compute_used_s == 1.0
        assert res.scorer_compute_used_s + res.heavy_compute_used_s <= 2.5
        processed_count = sum(1 for ev in res.tile_events if ev.processed)
        assert processed_count == 1
        assert len(res.not_processed_tile_ids) == 3

    def test_p2_skips_below_threshold(self) -> None:
        tiles = [
            _make_valued_tile("low_0", 0.0, high_edge=False),
            _make_valued_tile("high_1", 2.0, high_edge=True),
        ]
        tile_size = tiles[0].size_bytes
        heavy = MockHeavyModel(valuable_tile_ids={"high_1"})
        passes = [Pass(start_s=20.0, duration_s=10.0, bandwidth_bytes_per_s=float(tile_size * 5))]

        res = run_policy_pipeline(
            source=_ListSource(tiles),
            policy="p2",
            queue_capacity_bytes=tile_size * 10,
            downlink_buffer_bytes=tile_size * 10,
            passes=passes,
            scorer=build_scorer("s2"),
            heavy_model=heavy,
            skip_threshold=0.01,
            cost_override=lambda _t: 0.01,
            heavy_cost_override=lambda _t: 0.5,
        )
        _assert_partition(res, 2)
        ev_map = {ev.tile_id: ev for ev in res.tile_events}
        assert ev_map["low_0"].outcome == "skipped"
        assert ev_map["low_0"].processed is False
        assert ev_map["high_1"].outcome == "delivered"
        assert ev_map["high_1"].processed is True
        assert ev_map["high_1"].result_sent_at is not None
        assert ev_map["high_1"].raw_sent_at is not None

    def test_oracle_never_sends_non_valuable_raw_tile(self, tmp_path: Path) -> None:
        tiles = [
            _make_valued_tile("t_0", 0.0, high_edge=False),
            _make_valued_tile("t_1", 2.0, high_edge=True),
            _make_valued_tile("t_2", 4.0, high_edge=False),
        ]
        ref_csv = tmp_path / "ref.csv"
        ref_csv.write_text(
            "tile_id,is_valuable\n"
            "t_0,0\n"
            "t_1,1\n"
            "t_2,0\n",
            encoding="utf-8",
        )
        ref = ReferenceTable.from_csv(ref_csv)
        tile_size = tiles[0].size_bytes
        passes = [Pass(start_s=10.0, duration_s=10.0, bandwidth_bytes_per_s=float(tile_size * 5))]

        res = run_policy_pipeline(
            source=_ListSource(tiles),
            policy="oracle",
            queue_capacity_bytes=tile_size * 10,
            downlink_buffer_bytes=tile_size * 10,
            passes=passes,
            reference=ref,
        )
        _assert_partition(res, 3)
        assert res.scorer_compute_used_s == 0.0
        assert res.heavy_compute_used_s == 0.0
        delivered_ids = [dt.tile_id for dt in res.delivered_tiles]
        assert delivered_ids == ["t_1"]

    def test_cli_determinism_across_reruns_with_policy_and_reference(self, tmp_path: Path) -> None:
        folder = tmp_path / "tiles"
        src = SyntheticTileSource(num_tiles=6, height=16, width=16, seed=42)
        tiles = list(src.tiles())
        save_tiles_to_folder(tiles, folder)

        ref_csv = tmp_path / "ref.csv"
        lines = ["tile_id,is_valuable,label,confidence,heavy_time_s"]
        for i, t in enumerate(tiles):
            lines.append(f"{t.tile_id},{i % 2},cls,0.9,0.5")
        ref_csv.write_text("\n".join(lines) + "\n", encoding="utf-8")

        cfg_path = tmp_path / "cfg_p3.yaml"
        cfg_path.write_text(
            f"""
run_id: test_p3
seed: 42
policy: p3
tile_source:
  type: folder
  path: {folder}
  scene_id: null
scorer:
  name: s2
  params: {{}}
heavy_model:
  name: reference_lookup
  params: {{}}
queue_capacity_bytes: 16384
downlink_buffer_bytes: 16384
input_buffer_bytes: 8192
compute_speed_factor: 1.0
heavy_speed_factor: 1.0
compute_budget_s: 3.0
result_bytes: 256
passes:
  - start_s: 20.0
    duration_s: 10.0
    bandwidth_bytes_per_s: 4096.0
costs:
  s2: 0.05
reference_path: {ref_csv}
""",
            encoding="utf-8",
        )

        out1 = tmp_path / "out1"
        out2 = tmp_path / "out2"
        main(["run", "--config", str(cfg_path), "--out", str(out1)])
        main(["run", "--config", str(cfg_path), "--out", str(out2)])

        assert (out1 / "run_log.csv").read_bytes() == (out2 / "run_log.csv").read_bytes()

        with (out1 / "run_log.csv").open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            assert reader.fieldnames == RUN_LOG_COLUMNS
            rows = list(reader)
        assert len(rows) == 6
