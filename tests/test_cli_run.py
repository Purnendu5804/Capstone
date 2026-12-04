"""Tests for CLI runner, run_log.csv, summary.json, and determinism."""

import csv
import json
from pathlib import Path

from capstone.cli import main
from capstone.pipeline.runner import RUN_LOG_COLUMNS
from capstone.sources.folder import save_tiles_to_folder
from capstone.sources.synthetic import SyntheticTileSource


class TestCliRun:
    """End-to-end tests for `python -m capstone run`."""

    def test_run_log_one_row_per_tile_and_outcomes_sum(self, tmp_path: Path) -> None:
        out_dir = tmp_path / "run_out"
        exit_code = main(
            ["run", "--config", "configs/example_synthetic.yaml", "--out", str(out_dir)]
        )
        assert exit_code == 0

        log_path = out_dir / "run_log.csv"
        summary_path = out_dir / "summary.json"
        cfg_copy_path = out_dir / "config.yaml"

        assert log_path.is_file()
        assert summary_path.is_file()
        assert cfg_copy_path.is_file()

        with log_path.open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            assert reader.fieldnames == RUN_LOG_COLUMNS
            rows = list(reader)

        # example_synthetic.yaml has num_tiles=12
        assert len(rows) == 12
        tile_ids = [r["tile_id"] for r in rows]
        assert len(tile_ids) == len(set(tile_ids))
        for r in rows:
            assert r["policy"] == "scorer_order"
            assert r["is_valuable"] == ""
            assert json.loads(r["budget_config"])["queue_capacity_bytes"] == 131072

        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        assert summary["run_id"] == "example_synthetic"
        assert summary["seed"] == 42
        assert summary["total_tiles"] == 12
        assert sum(summary["counts_per_outcome"].values()) == 12
        assert "config_hash" in summary
        assert "library_versions" in summary
        assert summary["scorer_costs"]["cost_source"] == "cost_override"

    def test_two_identical_runs_produce_byte_identical_logs(self, tmp_path: Path) -> None:
        out1 = tmp_path / "run1"
        out2 = tmp_path / "run2"

        main(["run", "--config", "configs/example_synthetic.yaml", "--out", str(out1)])
        main(["run", "--config", "configs/example_synthetic.yaml", "--out", str(out2)])

        bytes1 = (out1 / "run_log.csv").read_bytes()
        bytes2 = (out2 / "run_log.csv").read_bytes()
        assert bytes1 == bytes2

    def test_changing_seed_changes_synthetic_data(self, tmp_path: Path) -> None:
        cfg_a = tmp_path / "cfg_a.yaml"
        cfg_b = tmp_path / "cfg_b.yaml"
        base_yaml = Path("configs/example_synthetic.yaml").read_text(encoding="utf-8")

        cfg_a.write_text(base_yaml, encoding="utf-8")
        cfg_b.write_text(base_yaml.replace("seed: 42", "seed: 999"), encoding="utf-8")

        out_a = tmp_path / "out_a"
        out_b = tmp_path / "out_b"

        main(["run", "--config", str(cfg_a), "--out", str(out_a)])
        main(["run", "--config", str(cfg_b), "--out", str(out_b)])

        assert (out_a / "run_log.csv").read_bytes() != (out_b / "run_log.csv").read_bytes()

    def test_folder_source_with_reference_and_multi_scene(self, tmp_path: Path) -> None:
        folder = tmp_path / "tiles"
        src_a = SyntheticTileSource(num_tiles=3, height=16, width=16, seed=1, strip_id="scene_A")
        src_b = SyntheticTileSource(num_tiles=2, height=16, width=16, seed=2, strip_id="scene_B")
        all_tiles = list(src_a.tiles()) + list(src_b.tiles())
        save_tiles_to_folder(all_tiles, folder)

        ref_csv = tmp_path / "ref.csv"
        ref_lines = ["tile_id,is_valuable"]
        for i, t in enumerate(all_tiles):
            ref_lines.append(f"{t.tile_id},{i % 2}")
        ref_csv.write_text("\n".join(ref_lines) + "\n", encoding="utf-8")

        cfg_path = tmp_path / "folder_cfg.yaml"
        cfg_path.write_text(
            f"""
run_id: folder_test
seed: 7
tile_source:
  type: folder
  path: {folder}
  scene_id: null
scorer:
  name: s1
  params: {{}}
queue_capacity_bytes: 16384
input_buffer_bytes: null
compute_speed_factor: 1.0
passes:
  - start_s: 10.0
    duration_s: 5.0
    bandwidth_bytes_per_s: 4096.0
costs:
  s1: 0.05
reference_path: {ref_csv}
""",
            encoding="utf-8",
        )

        out_dir = tmp_path / "out_folder"
        main(["run", "--config", str(cfg_path), "--out", str(out_dir)])

        with (out_dir / "run_log.csv").open("r", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))

        assert len(rows) == 5
        assert {r["scene_id"] for r in rows} == {"scene_A", "scene_B"}
        assert all(r["is_valuable"] in ("0", "1") for r in rows)
