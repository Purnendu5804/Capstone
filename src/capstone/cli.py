"""Command-line interface for running configured Capstone pipeline experiments."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import shutil
import subprocess
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import skimage
import yaml

from capstone.config import RunConfig, load_run_config
from capstone.contracts.types import ScoreResult, Tile
from capstone.models import HeavyModel, MockHeavyModel, ReferenceLookupModel, build_model
from capstone.pipeline.policies import run_policy_pipeline
from capstone.pipeline.runner import TileEvent, run_pipeline, write_run_log
from capstone.reference import ReferenceTable
from capstone.scorers.registry import build_scorer
from capstone.sources.folder import FolderTileSource
from capstone.sources.synthetic import SyntheticTileSource


class _ListTileSource:
    """Internal TileSource adapter over an in-memory list of tiles."""

    def __init__(self, tiles: list[Tile]) -> None:
        self._tiles = tiles

    def tiles(self) -> Iterator[Tile]:
        yield from self._tiles


def _get_git_commit() -> str | None:
    """Return current git commit hash if inside a git repository, else None."""
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip() or None
    except (subprocess.SubprocessError, FileNotFoundError):
        return None


def _get_library_versions() -> dict[str, str]:
    """Collect versions of Python and core dependencies."""
    try:
        capstone_ver = importlib.metadata.version("capstone")
    except importlib.metadata.PackageNotFoundError:
        capstone_ver = "0.1.0"

    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scikit-image": skimage.__version__,
        "pyyaml": yaml.__version__,
        "capstone": capstone_ver,
    }


def _load_tiles_by_scene(config: RunConfig) -> dict[str, list[Tile]]:
    """Load tiles from configured source and group by strip_id (scene_id)."""
    ts_cfg = config.tile_source
    if ts_cfg.type == "synthetic":
        source = SyntheticTileSource(
            num_tiles=ts_cfg.num_tiles,
            height=ts_cfg.height,
            width=ts_cfg.width,
            band_names=ts_cfg.band_names,
            seed=config.seed,
            strip_id=ts_cfg.strip_id,
        )
    else:
        assert ts_cfg.path is not None
        source = FolderTileSource(folder=ts_cfg.path)

    scenes: dict[str, list[Tile]] = {}
    for tile in source.tiles():
        if ts_cfg.scene_id is not None and tile.strip_id != ts_cfg.scene_id:
            continue
        scenes.setdefault(tile.strip_id, []).append(tile)

    if not scenes:
        raise ValueError(
            f"No tiles found for scene_id={ts_cfg.scene_id!r} from source {ts_cfg.type!r}"
        )
    return scenes


def execute_run(
    config: RunConfig,
    out_dir: Path | str,
    source_config_path: Path | None = None,
) -> dict[str, Any]:
    """Execute a configured run and write run_log.csv, summary.json, and config.yaml."""
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    reference: ReferenceTable | None = None
    if config.reference_path is not None:
        manifest_path = (
            Path(config.tile_source.path) / "manifest.csv"
            if config.tile_source.type == "folder" and config.tile_source.path is not None
            else None
        )
        reference = ReferenceTable.from_csv(config.reference_path, manifest_path=manifest_path)

    scenes = _load_tiles_by_scene(config)
    passes = [p.to_pass() for p in config.passes]

    cost_override = None
    if config.costs is not None and config.scorer.name in config.costs:
        fixed_cost = float(config.costs[config.scorer.name])

        def _fixed_cost_fn(_tile: Tile, c: float = fixed_cost) -> float:
            return c

        cost_override = _fixed_cost_fn

    all_events: list[TileEvent] = []
    all_score_results: list[ScoreResult] = []
    total_bytes_sent = 0
    total_scorer_compute_s = 0.0
    total_heavy_compute_s = 0.0

    # Build heavy model and cost override when running a Step 5 policy
    heavy_model: HeavyModel | None = None
    if config.policy in ("p1", "p2", "p3", "oracle"):
        if config.heavy_model is not None:
            hm_params = dict(config.heavy_model.params)
            if config.heavy_model.name.strip().lower() == "reference_lookup":
                if reference is None:
                    raise ValueError("reference_lookup heavy_model requires reference_path")
                hm_params.setdefault("reference", reference)
            heavy_model = build_model(config.heavy_model.name, **hm_params)
        elif reference is not None:
            heavy_model = ReferenceLookupModel(reference)
        else:
            heavy_model = MockHeavyModel()

    def _heavy_cost_fn(tile: Tile) -> float:
        if reference is not None and tile.tile_id in reference:
            ht = reference.lookup(tile.tile_id).heavy_time_s
            if ht is not None:
                return float(ht)
        return float(config.heavy_cost_s)

    for scene_tiles in scenes.values():
        scorer_params = dict(config.scorer.params)
        if config.scorer.name.strip().lower() == "random" and "seed" not in scorer_params:
            scorer_params["seed"] = config.seed
        scorer = build_scorer(config.scorer.name, **scorer_params)

        if config.policy == "scorer_order":
            result = run_pipeline(
                source=_ListTileSource(scene_tiles),
                scorer=scorer,
                queue_capacity_bytes=config.queue_capacity_bytes,
                passes=passes,
                compute_speed_factor=config.compute_speed_factor,
                input_buffer_bytes=config.input_buffer_bytes,
                cost_override=cost_override,
            )
            total_scorer_compute_s += sum(
                sr.cost_seconds * config.compute_speed_factor for sr in result.score_results
            )
        else:
            result = run_policy_pipeline(
                source=_ListTileSource(scene_tiles),
                policy=config.policy,
                queue_capacity_bytes=config.queue_capacity_bytes,
                passes=passes,
                scorer=scorer,
                heavy_model=heavy_model,
                downlink_buffer_bytes=config.downlink_buffer_bytes,
                input_buffer_bytes=config.input_buffer_bytes,
                compute_speed_factor=config.compute_speed_factor,
                heavy_speed_factor=config.heavy_speed_factor,
                compute_budget_s=config.compute_budget_s,
                result_bytes=config.result_bytes,
                skip_threshold=config.skip_threshold,
                cost_override=cost_override,
                heavy_cost_override=_heavy_cost_fn,
                reference=reference,
            )
            total_scorer_compute_s += result.scorer_compute_used_s
            total_heavy_compute_s += result.heavy_compute_used_s

        all_events.extend(result.tile_events)
        all_score_results.extend(result.score_results)
        total_bytes_sent += result.total_bytes_sent

    budget_config: dict[str, Any] = {
        "queue_capacity_bytes": config.queue_capacity_bytes,
        "input_buffer_bytes": config.input_buffer_bytes,
        "compute_speed_factor": config.compute_speed_factor,
        "passes": [p.to_dict() for p in config.passes],
    }
    if config.policy != "scorer_order":
        budget_config.update(
            {
                "compute_budget_s": config.compute_budget_s,
                "heavy_speed_factor": config.heavy_speed_factor,
                "heavy_cost_s": config.heavy_cost_s,
                "result_bytes": config.result_bytes,
                "downlink_buffer_bytes": config.downlink_buffer_bytes,
                "skip_threshold": config.skip_threshold,
            }
        )

    write_run_log(
        path=out_path / "run_log.csv",
        tile_events=all_events,
        budget_config=budget_config,
        policy=config.policy,
        reference=reference,
    )

    counts_per_outcome = {
        "delivered": 0,
        "evicted": 0,
        "rejected": 0,
        "remaining": 0,
        "dropped_unscored": 0,
        "skipped": 0,
        "not_processed": 0,
    }
    for ev in all_events:
        counts_per_outcome[ev.outcome] = counts_per_outcome.get(ev.outcome, 0) + 1

    total_cost_s = sum(sr.cost_seconds for sr in all_score_results)
    mean_cost_s = (
        total_cost_s / len(all_score_results) if all_score_results else 0.0
    )

    summary: dict[str, Any] = {
        "run_id": config.run_id,
        "policy": config.policy,
        "seed": config.seed,
        "scenes": list(scenes.keys()),
        "total_tiles": len(all_events),
        "counts_per_outcome": counts_per_outcome,
        "total_bytes_sent": total_bytes_sent,
        "compute_used": {
            "scorer_s": total_scorer_compute_s,
            "heavy_s": total_heavy_compute_s,
            "total_s": total_scorer_compute_s + total_heavy_compute_s,
            "budget_s": config.compute_budget_s,
        },
        "scorer_costs": {
            "scorer_name": config.scorer.name,
            "scored_tiles": len(all_score_results),
            "total_cost_s": total_cost_s,
            "mean_cost_s": mean_cost_s,
            "cost_source": "cost_override" if cost_override is not None else "measured",
        },
        "config_hash": config.config_hash(),
        "git_commit": _get_git_commit(),
        "library_versions": _get_library_versions(),
    }

    summary_path = out_path / "summary.json"
    with summary_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")

    config_copy_path = out_path / "config.yaml"
    if source_config_path is not None and source_config_path.is_file():
        shutil.copy2(source_config_path, config_copy_path)
    else:
        with config_copy_path.open("w", encoding="utf-8") as f:
            yaml.safe_dump(config.to_dict(), f, sort_keys=False)

    return summary


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for `python -m capstone`."""
    parser = argparse.ArgumentParser(
        prog="capstone",
        description="Capstone onboard satellite tile prioritization CLI.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_parser = subparsers.add_parser("run", help="Run a configured pipeline experiment.")
    run_parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to RunConfig YAML file.",
    )
    run_parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="Output directory (defaults to results/<run_id>/).",
    )

    args = parser.parse_args(argv)

    if args.command == "run":
        cfg_path = Path(args.config)
        config = load_run_config(cfg_path)
        out_dir = Path(args.out) if args.out is not None else Path("results") / config.run_id
        execute_run(config=config, out_dir=out_dir, source_config_path=cfg_path)
        return 0

    return 1
