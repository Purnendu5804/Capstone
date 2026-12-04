"""Configuration schema, YAML loading, and validation for pipeline runs."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from capstone.downlink.simulator import Pass


@dataclass(frozen=True)
class TileSourceConfig:
    """Configuration for the tile source (folder or synthetic)."""

    type: str
    path: str | None = None
    scene_id: str | None = None
    num_tiles: int = 12
    height: int = 64
    width: int = 64
    band_names: tuple[str, ...] = ("B02", "B03", "B04", "B08")
    strip_id: str = "strip-001"

    def __post_init__(self) -> None:
        if self.type not in ("folder", "synthetic"):
            raise ValueError(
                f"tile_source.type must be 'folder' or 'synthetic', got {self.type!r}"
            )
        if self.type == "folder" and (not isinstance(self.path, str) or not self.path.strip()):
            raise ValueError("tile_source.path must be a non-empty string when type='folder'")
        if self.scene_id is not None and (
            not isinstance(self.scene_id, str) or not self.scene_id.strip()
        ):
            raise ValueError("tile_source.scene_id must be a non-empty string or null")
        if self.num_tiles <= 0:
            raise ValueError(f"tile_source.num_tiles must be positive, got {self.num_tiles}")
        if self.height <= 0 or self.width <= 0:
            raise ValueError(
                f"tile_source.height and width must be positive, got ({self.height}, {self.width})"
            )
        if not self.band_names:
            raise ValueError("tile_source.band_names must not be empty")
        if not isinstance(self.strip_id, str) or not self.strip_id.strip():
            raise ValueError("tile_source.strip_id must be a non-empty string")

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return {
            "type": self.type,
            "path": self.path,
            "scene_id": self.scene_id,
            "num_tiles": self.num_tiles,
            "height": self.height,
            "width": self.width,
            "band_names": list(self.band_names),
            "strip_id": self.strip_id,
        }


@dataclass(frozen=True)
class ScorerConfig:
    """Configuration for the tile scorer."""

    name: str
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError(f"scorer.name must be a non-empty string, got {self.name!r}")
        if not isinstance(self.params, dict):
            raise TypeError(f"scorer.params must be a dict, got {type(self.params).__name__}")

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return {"name": self.name, "params": dict(self.params)}


VALID_POLICIES = ("scorer_order", "p0", "p1", "p2", "p3", "oracle")


@dataclass(frozen=True)
class ModelConfig:
    """Configuration for the heavy ML model."""

    name: str
    params: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError(f"heavy_model.name must be a non-empty string, got {self.name!r}")
        if not isinstance(self.params, dict):
            raise TypeError(f"heavy_model.params must be a dict, got {type(self.params).__name__}")

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-compatible dictionary."""
        return {"name": self.name, "params": dict(self.params)}


@dataclass(frozen=True)
class PassConfig:
    """Configuration for a single downlink pass."""

    start_s: float
    duration_s: float
    bandwidth_bytes_per_s: float

    def __post_init__(self) -> None:
        if self.start_s < 0.0:
            raise ValueError(f"pass.start_s must be non-negative, got {self.start_s}")
        if self.duration_s <= 0.0:
            raise ValueError(f"pass.duration_s must be strictly positive, got {self.duration_s}")
        if self.bandwidth_bytes_per_s <= 0.0:
            raise ValueError(
                "pass.bandwidth_bytes_per_s must be strictly positive, "
                f"got {self.bandwidth_bytes_per_s}"
            )

    def to_pass(self) -> Pass:
        """Convert to a downlink Pass instance."""
        return Pass(
            start_s=float(self.start_s),
            duration_s=float(self.duration_s),
            bandwidth_bytes_per_s=float(self.bandwidth_bytes_per_s),
        )

    def to_dict(self) -> dict[str, float]:
        """Serialize to a JSON-compatible dictionary."""
        return {
            "start_s": float(self.start_s),
            "duration_s": float(self.duration_s),
            "bandwidth_bytes_per_s": float(self.bandwidth_bytes_per_s),
        }


@dataclass(frozen=True)
class RunConfig:
    """Top-level validated configuration for a pipeline experiment run."""

    run_id: str
    seed: int
    tile_source: TileSourceConfig
    scorer: ScorerConfig
    queue_capacity_bytes: int
    passes: tuple[PassConfig, ...]
    input_buffer_bytes: int | None = None
    compute_speed_factor: float = 1.0
    costs: dict[str, float] | None = None
    reference_path: str | None = None
    policy: str = "scorer_order"
    compute_budget_s: float | None = None
    heavy_speed_factor: float = 1.0
    heavy_cost_s: float = 1.0
    result_bytes: int = 256
    downlink_buffer_bytes: int | None = None
    skip_threshold: float = 0.0
    heavy_model: ModelConfig | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.run_id, str) or not self.run_id.strip():
            raise ValueError(f"run_id must be a non-empty string, got {self.run_id!r}")
        if not isinstance(self.seed, int) or isinstance(self.seed, bool):
            raise TypeError(f"seed must be an int, got {type(self.seed).__name__}")
        if not isinstance(self.queue_capacity_bytes, int) or self.queue_capacity_bytes <= 0:
            raise ValueError(
                f"queue_capacity_bytes must be a positive int, got {self.queue_capacity_bytes!r}"
            )
        if self.input_buffer_bytes is not None and (
            not isinstance(self.input_buffer_bytes, int) or self.input_buffer_bytes < 0
        ):
            raise ValueError(
                f"input_buffer_bytes must be a non-negative int or None, "
                f"got {self.input_buffer_bytes!r}"
            )
        if self.compute_speed_factor < 0.0:
            raise ValueError(
                f"compute_speed_factor must be non-negative, got {self.compute_speed_factor}"
            )
        if self.costs is not None:
            if not isinstance(self.costs, dict):
                raise TypeError(f"costs must be a dict or None, got {type(self.costs).__name__}")
            for k, v in self.costs.items():
                if not isinstance(k, str) or not k.strip():
                    raise ValueError(f"costs key must be a non-empty string, got {k!r}")
                if not isinstance(v, (int, float)) or isinstance(v, bool) or v < 0.0:
                    raise ValueError(
                        f"costs[{k!r}] must be a non-negative number, got {v!r}"
                    )
        if self.reference_path is not None and (
            not isinstance(self.reference_path, str) or not self.reference_path.strip()
        ):
            raise ValueError("reference_path must be a non-empty string or None")
        if self.policy not in VALID_POLICIES:
            raise ValueError(
                f"policy must be one of {VALID_POLICIES}, got {self.policy!r}"
            )
        if self.compute_budget_s is not None and self.compute_budget_s < 0.0:
            raise ValueError(
                f"compute_budget_s must be non-negative or None, got {self.compute_budget_s}"
            )
        if self.heavy_speed_factor < 0.0:
            raise ValueError(
                f"heavy_speed_factor must be non-negative, got {self.heavy_speed_factor}"
            )
        if self.heavy_cost_s < 0.0:
            raise ValueError(f"heavy_cost_s must be non-negative, got {self.heavy_cost_s}")
        if not isinstance(self.result_bytes, int) or self.result_bytes <= 0:
            raise ValueError(f"result_bytes must be a positive int, got {self.result_bytes!r}")
        if self.downlink_buffer_bytes is not None and (
            not isinstance(self.downlink_buffer_bytes, int) or self.downlink_buffer_bytes <= 0
        ):
            raise ValueError(
                "downlink_buffer_bytes must be a positive int or None, "
                f"got {self.downlink_buffer_bytes!r}"
            )

        # Validate non-overlapping passes
        sorted_passes = sorted(self.passes, key=lambda p: p.start_s)
        for i in range(1, len(sorted_passes)):
            prev_p = sorted_passes[i - 1]
            curr_p = sorted_passes[i]
            if curr_p.start_s < prev_p.start_s + prev_p.duration_s:
                raise ValueError(
                    f"passes must not overlap: {prev_p} overlaps with {curr_p}"
                )

    def to_dict(self) -> dict[str, Any]:
        """Serialize full config to a JSON-compatible dictionary."""
        return {
            "run_id": self.run_id,
            "seed": self.seed,
            "tile_source": self.tile_source.to_dict(),
            "scorer": self.scorer.to_dict(),
            "queue_capacity_bytes": self.queue_capacity_bytes,
            "input_buffer_bytes": self.input_buffer_bytes,
            "compute_speed_factor": float(self.compute_speed_factor),
            "passes": [p.to_dict() for p in self.passes],
            "costs": dict(self.costs) if self.costs is not None else None,
            "reference_path": self.reference_path,
            "policy": self.policy,
            "compute_budget_s": self.compute_budget_s,
            "heavy_speed_factor": float(self.heavy_speed_factor),
            "heavy_cost_s": float(self.heavy_cost_s),
            "result_bytes": self.result_bytes,
            "downlink_buffer_bytes": self.downlink_buffer_bytes,
            "skip_threshold": float(self.skip_threshold),
            "heavy_model": self.heavy_model.to_dict() if self.heavy_model is not None else None,
        }

    def config_hash(self) -> str:
        """Compute deterministic SHA-256 hex digest of the canonical config."""
        canonical = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> RunConfig:
        """Construct and validate a RunConfig from a parsed dictionary."""
        if not isinstance(data, dict):
            raise TypeError(f"Config root must be a mapping, got {type(data).__name__}")

        required_top = {"run_id", "seed", "tile_source", "scorer", "queue_capacity_bytes", "passes"}
        missing = required_top - set(data.keys())
        if missing:
            raise ValueError(f"Missing required config fields: {sorted(missing)}")

        ts_raw = data["tile_source"]
        if not isinstance(ts_raw, dict):
            raise TypeError("tile_source must be a mapping")
        if "type" not in ts_raw:
            raise ValueError("tile_source.type is required")

        band_names_raw = ts_raw.get("band_names", ("B02", "B03", "B04", "B08"))
        if not isinstance(band_names_raw, (list, tuple)):
            raise TypeError("tile_source.band_names must be a list of strings")

        tile_source = TileSourceConfig(
            type=ts_raw["type"],
            path=ts_raw.get("path"),
            scene_id=ts_raw.get("scene_id"),
            num_tiles=int(ts_raw.get("num_tiles", 12)),
            height=int(ts_raw.get("height", 64)),
            width=int(ts_raw.get("width", 64)),
            band_names=tuple(str(b) for b in band_names_raw),
            strip_id=str(ts_raw.get("strip_id", "strip-001")),
        )

        sc_raw = data["scorer"]
        if not isinstance(sc_raw, dict):
            raise TypeError("scorer must be a mapping")
        if "name" not in sc_raw:
            raise ValueError("scorer.name is required")
        scorer = ScorerConfig(
            name=sc_raw["name"],
            params=dict(sc_raw.get("params") or {}),
        )

        passes_raw = data["passes"]
        if not isinstance(passes_raw, list):
            raise TypeError("passes must be a list of pass mappings")
        passes: list[PassConfig] = []
        for idx, p_raw in enumerate(passes_raw):
            if not isinstance(p_raw, dict):
                raise TypeError(f"passes[{idx}] must be a mapping")
            for req_key in ("start_s", "duration_s", "bandwidth_bytes_per_s"):
                if req_key not in p_raw:
                    raise ValueError(f"passes[{idx}] missing required field {req_key!r}")
            passes.append(
                PassConfig(
                    start_s=float(p_raw["start_s"]),
                    duration_s=float(p_raw["duration_s"]),
                    bandwidth_bytes_per_s=float(p_raw["bandwidth_bytes_per_s"]),
                )
            )

        costs_raw = data.get("costs")
        costs: dict[str, float] | None = None
        if costs_raw is not None:
            if not isinstance(costs_raw, dict):
                raise ValueError("costs must be a mapping of scorer_name -> seconds")
            costs = {str(k): float(v) for k, v in costs_raw.items()}

        hm_raw = data.get("heavy_model")
        heavy_model: ModelConfig | None = None
        if hm_raw is not None:
            if not isinstance(hm_raw, dict):
                raise TypeError("heavy_model must be a mapping")
            if "name" not in hm_raw:
                raise ValueError("heavy_model.name is required")
            heavy_model = ModelConfig(
                name=hm_raw["name"],
                params=dict(hm_raw.get("params") or {}),
            )

        cb_raw = data.get("compute_budget_s")
        compute_budget_s = float(cb_raw) if cb_raw is not None else None

        return cls(
            run_id=data["run_id"],
            seed=data["seed"],
            tile_source=tile_source,
            scorer=scorer,
            queue_capacity_bytes=data["queue_capacity_bytes"],
            passes=tuple(passes),
            input_buffer_bytes=data.get("input_buffer_bytes"),
            compute_speed_factor=float(data.get("compute_speed_factor", 1.0)),
            costs=costs,
            reference_path=data.get("reference_path"),
            policy=str(data.get("policy", "scorer_order")),
            compute_budget_s=compute_budget_s,
            heavy_speed_factor=float(data.get("heavy_speed_factor", 1.0)),
            heavy_cost_s=float(data.get("heavy_cost_s", 1.0)),
            result_bytes=int(data.get("result_bytes", 256)),
            downlink_buffer_bytes=data.get("downlink_buffer_bytes"),
            skip_threshold=float(data.get("skip_threshold", 0.0)),
            heavy_model=heavy_model,
        )

    @classmethod
    def from_yaml(cls, path: Path | str) -> RunConfig:
        """Load and validate a RunConfig from a YAML file."""
        yaml_path = Path(path)
        if not yaml_path.is_file():
            raise FileNotFoundError(f"Config file not found: {yaml_path}")

        with yaml_path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f)

        if data is None:
            raise ValueError(f"Config file is empty: {yaml_path}")
        return cls.from_dict(data)


def load_run_config(path: Path | str) -> RunConfig:
    """Convenience function to load a RunConfig from YAML."""
    return RunConfig.from_yaml(path)
