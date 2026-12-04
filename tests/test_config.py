"""Tests for RunConfig YAML loading and validation."""

from pathlib import Path

import pytest

from capstone.config import RunConfig, load_run_config


def _valid_raw_config() -> dict:
    return {
        "run_id": "test_run",
        "seed": 42,
        "tile_source": {
            "type": "synthetic",
            "path": None,
            "scene_id": None,
            "num_tiles": 5,
            "height": 32,
            "width": 32,
        },
        "scorer": {"name": "s1", "params": {"band": "B08"}},
        "queue_capacity_bytes": 65536,
        "input_buffer_bytes": 32768,
        "compute_speed_factor": 1.0,
        "passes": [
            {"start_s": 5.0, "duration_s": 4.0, "bandwidth_bytes_per_s": 8192.0}
        ],
        "costs": {"s1": 0.01},
        "reference_path": None,
    }


class TestRunConfig:
    """Tests for RunConfig schema and validation."""

    def test_load_example_synthetic_yaml(self) -> None:
        cfg = load_run_config(Path("configs/example_synthetic.yaml"))
        assert cfg.run_id == "example_synthetic"
        assert cfg.seed == 42
        assert cfg.tile_source.type == "synthetic"
        assert cfg.scorer.name == "s2"
        assert cfg.costs == {"s2": 0.5}
        assert len(cfg.passes) == 2

    def test_missing_required_fields_raises(self) -> None:
        raw = _valid_raw_config()
        del raw["queue_capacity_bytes"]
        with pytest.raises(ValueError, match="Missing required config fields"):
            RunConfig.from_dict(raw)

    def test_invalid_tile_source_type_raises(self) -> None:
        raw = _valid_raw_config()
        raw["tile_source"]["type"] = "s3_bucket"
        with pytest.raises(ValueError, match="tile_source.type must be 'folder' or 'synthetic'"):
            RunConfig.from_dict(raw)

    def test_folder_source_without_path_raises(self) -> None:
        raw = _valid_raw_config()
        raw["tile_source"]["type"] = "folder"
        raw["tile_source"]["path"] = None
        with pytest.raises(ValueError, match="tile_source.path must be a non-empty string"):
            RunConfig.from_dict(raw)

    def test_negative_queue_capacity_raises(self) -> None:
        raw = _valid_raw_config()
        raw["queue_capacity_bytes"] = 0
        with pytest.raises(ValueError, match="queue_capacity_bytes must be a positive int"):
            RunConfig.from_dict(raw)

    def test_overlapping_passes_raise(self) -> None:
        raw = _valid_raw_config()
        raw["passes"] = [
            {"start_s": 5.0, "duration_s": 5.0, "bandwidth_bytes_per_s": 1000.0},
            {"start_s": 8.0, "duration_s": 3.0, "bandwidth_bytes_per_s": 1000.0},
        ]
        with pytest.raises(ValueError, match="passes must not overlap"):
            RunConfig.from_dict(raw)

    def test_negative_cost_raises(self) -> None:
        raw = _valid_raw_config()
        raw["costs"] = {"s1": -0.5}
        with pytest.raises(ValueError, match="must be a non-negative number"):
            RunConfig.from_dict(raw)

    def test_config_hash_deterministic(self) -> None:
        cfg1 = RunConfig.from_dict(_valid_raw_config())
        cfg2 = RunConfig.from_dict(_valid_raw_config())
        assert cfg1.config_hash() == cfg2.config_hash()

        raw_diff = _valid_raw_config()
        raw_diff["seed"] = 99
        cfg3 = RunConfig.from_dict(raw_diff)
        assert cfg1.config_hash() != cfg3.config_hash()

    def test_missing_yaml_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError, match="Config file not found"):
            load_run_config(tmp_path / "missing.yaml")
