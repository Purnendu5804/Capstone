"""Batch experiment suite implementing E1, E2, E3, and E4."""

from __future__ import annotations

import csv
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from capstone.contracts.types import Tile
from capstone.downlink.simulator import Pass
from capstone.experiments.data import ExperimentDataset, ListTileSource, build_synthetic_dataset
from capstone.metrics.pipeline_metrics import (
    compute_cumulative_value_curve,
    compute_pipeline_metrics,
)
from capstone.metrics.scorer_metrics import compute_scorer_metrics
from capstone.models.reference_model import ReferenceLookupModel
from capstone.pipeline.policies import run_policy_pipeline
from capstone.pipeline.runner import TileEvent
from capstone.scorers.base import Scorer
from capstone.scorers.ml import S3MLScorer, cross_val_s3_group_kfold
from capstone.scorers.registry import build_scorer
from capstone.scorers.timing import benchmark_scorer

E1_COLUMNS = [
    "scorer",
    "roc_auc",
    "pr_auc",
    "precision_at_10",
    "recall_at_10",
    "precision_at_20",
    "recall_at_20",
    "precision_at_30",
    "recall_at_30",
    "median_ms",
    "p95_ms",
]

E2_COLUMNS = [
    "budget_fraction",
    "budget_s",
    "policy",
    "total_tiles",
    "total_valuable",
    "delivered_valuable_by_deadline",
    "valuable_recall_by_deadline",
    "time_to_90pct_v",
    "bytes_downlinked",
    "value_density",
    "scorer_compute_used_s",
    "heavy_compute_used_s",
    "onboard_compute_used_s",
    "misses",
]

E3_COLUMNS = [
    "bandwidth_fraction",
    "policy",
    "total_tiles",
    "total_valuable",
    "delivered_valuable_by_deadline",
    "valuable_recall_by_deadline",
    "time_to_90pct_v",
    "bytes_downlinked",
    "value_density",
    "scorer_compute_used_s",
    "heavy_compute_used_s",
    "onboard_compute_used_s",
    "misses",
]

E4_COLUMNS = [
    "scorer",
    "tile_size",
    "roc_auc",
    "pr_auc",
    "precision_at_20",
    "recall_at_20",
    "median_ms",
    "p95_ms",
]


def _format_value(val: Any) -> Any:
    """Format floats cleanly for CSV output."""
    if val is None:
        return ""
    if isinstance(val, float):
        if np.isnan(val):
            return "nan"
        return f"{val:.6f}"
    return val


def write_csv(
    path: Path | str,
    rows: Sequence[dict[str, Any]],
    fieldnames: Sequence[str],
) -> Path:
    """Write a list of row dicts to CSV with deterministic formatting."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _format_value(row.get(k)) for k in fieldnames})
    return out_path


def _fit_oof_s3_by_scene(
    dataset: ExperimentDataset,
    seed: int = 42,
) -> dict[str, S3MLScorer]:
    """Fit one leak-free S3MLScorer per scene using all other scenes as training data."""
    scene_ids = dataset.scene_ids
    models: dict[str, S3MLScorer] = {}
    for target_scene in scene_ids:
        train_tiles: list[Tile] = []
        train_labels: list[int] = []
        for sid, tiles in dataset.scenes.items():
            if sid == target_scene:
                continue
            train_tiles.extend(tiles)
            train_labels.extend(dataset.labels_by_id[t.tile_id] for t in tiles)
        scorer = S3MLScorer(seed=seed)
        scorer.fit(train_tiles, train_labels)
        models[target_scene] = scorer
    return models


def _build_scene_passes(
    scene_tiles: Sequence[Tile],
    bandwidth_fraction: float,
    pass_duration_s: float = 20.0,
) -> tuple[list[Pass], float]:
    """Build a single downlink pass after capture finishes covering bandwidth_fraction of bytes."""
    total_bytes = sum(t.size_bytes for t in scene_tiles)
    last_capture = max(t.timestamp for t in scene_tiles) if scene_tiles else 0.0
    start_s = last_capture + 25.0
    capacity_bytes = max(1.0, total_bytes * bandwidth_fraction)
    bw_bps = capacity_bytes / pass_duration_s
    p = Pass(start_s=start_s, duration_s=pass_duration_s, bandwidth_bytes_per_s=bw_bps)
    return [p], p.end_s


def _evaluate_scorer_on_dataset(
    scorer_name: str,
    dataset: ExperimentDataset,
    seed: int,
    warmup: int,
    repeats: int,
    n_splits: int,
) -> dict[str, Any]:
    """Compute quality metrics and timing stats for a single scorer."""
    tiles = dataset.tiles
    y_true = np.asarray([dataset.labels_by_id[t.tile_id] for t in tiles], dtype=np.int64)
    groups = [t.strip_id for t in tiles]

    if scorer_name == "oracle":
        scores = y_true.astype(np.float64)
        median_ms = 0.0
        p95_ms = 0.0
    elif scorer_name == "s3":
        cv = cross_val_s3_group_kfold(
            tiles=tiles,
            labels=y_true,
            groups=groups,
            n_splits=n_splits,
            seed=seed,
        )
        scores = cv.oof_scores
        bench_model = cv.fold_models[0]
        bench = benchmark_scorer(bench_model, tiles[: min(len(tiles), 20)], warmup=warmup, repeats=repeats)
        median_ms = bench["median"] * 1000.0
        p95_ms = bench["p95"] * 1000.0
    else:
        kwargs: dict[str, Any] = {}
        if scorer_name == "random":
            kwargs["seed"] = seed
        scorer = build_scorer(scorer_name, **kwargs)
        scores = np.asarray([scorer.score(t) for t in tiles], dtype=np.float64)
        bench = benchmark_scorer(scorer, tiles[: min(len(tiles), 20)], warmup=warmup, repeats=repeats)
        median_ms = bench["median"] * 1000.0
        p95_ms = bench["p95"] * 1000.0

    m = compute_scorer_metrics(y_true, scores)
    row: dict[str, Any] = {"scorer": scorer_name}
    row.update(m.to_dict())
    row["median_ms"] = median_ms
    row["p95_ms"] = p95_ms
    return row


def run_e1(
    dataset: ExperimentDataset,
    scorers: Sequence[str] = ("random", "s1", "s2", "s3", "oracle"),
    seed: int = 42,
    warmup: int = 3,
    repeats: int = 5,
    n_splits: int = 5,
) -> list[dict[str, Any]]:
    """E1: Scorer quality (ROC-AUC, PR-AUC, P@k, R@k) and latency (median/p95 ms)."""
    return [
        _evaluate_scorer_on_dataset(
            scorer_name=s_name,
            dataset=dataset,
            seed=seed,
            warmup=warmup,
            repeats=repeats,
            n_splits=n_splits,
        )
        for s_name in scorers
    ]


def _run_policy_across_scenes(
    dataset: ExperimentDataset,
    policy: str,
    scorer_name: str,
    oof_s3: dict[str, S3MLScorer] | None,
    seed: int,
    bandwidth_fraction: float,
    heavy_cost_s: float,
    compute_budget_fraction: float | None,
    skip_threshold: float = 0.5,
) -> tuple[list[TileEvent], float, float, float]:
    """Run a single policy across every scene and return aggregated events & compute stats."""
    heavy_model = ReferenceLookupModel(dataset.reference)
    all_events: list[TileEvent] = []
    total_scorer_s = 0.0
    total_heavy_s = 0.0
    max_deadline = 0.0

    def _heavy_cost(_tile: Tile) -> float:
        return heavy_cost_s

    for scene_id, scene_tiles in dataset.scenes.items():
        passes, deadline_s = _build_scene_passes(scene_tiles, bandwidth_fraction=bandwidth_fraction)
        max_deadline = max(max_deadline, deadline_s)
        queue_cap = sum(t.size_bytes for t in scene_tiles)

        scorer: Scorer | None = None
        if policy in ("p2", "p3"):
            if scorer_name == "s3":
                assert oof_s3 is not None
                scorer = oof_s3[scene_id]
            else:
                kwargs: dict[str, Any] = {"seed": seed} if scorer_name == "random" else {}
                scorer = build_scorer(scorer_name, **kwargs)

        scorer_cost_per_tile = 0.002 if scorer is not None else 0.0
        budget_s: float | None = None
        if compute_budget_fraction is not None:
            # Give the heavy model the full budget_s without losing a tile to scorer overhead
            heavy_budget_s = len(scene_tiles) * heavy_cost_s * compute_budget_fraction
            budget_s = heavy_budget_s + len(scene_tiles) * scorer_cost_per_tile

        res = run_policy_pipeline(
            source=ListTileSource(scene_tiles),
            policy=policy,
            queue_capacity_bytes=queue_cap,
            passes=passes,
            scorer=scorer,
            heavy_model=heavy_model,
            downlink_buffer_bytes=queue_cap,
            compute_budget_s=budget_s,
            heavy_cost_override=_heavy_cost,
            reference=dataset.reference,
            skip_threshold=skip_threshold,
            cost_override=(
                (lambda _t, c=scorer_cost_per_tile: c) if scorer is not None else None
            ),
        )
        all_events.extend(res.tile_events)
        total_scorer_s += res.scorer_compute_used_s
        total_heavy_s += res.heavy_compute_used_s

    return all_events, total_scorer_s, total_heavy_s, max_deadline


def run_e2(
    dataset: ExperimentDataset,
    scorer_name: str = "s3",
    seed: int = 42,
    budget_fractions: Sequence[float] = (0.25, 0.50, 0.75, 1.00),
    bandwidth_fraction: float = 0.50,
    heavy_cost_s: float = 1.0,
) -> list[dict[str, Any]]:
    """E2: Compute-budget sweep (25%, 50%, 75%, 100%) for P1 vs. P3."""
    oof_s3 = _fit_oof_s3_by_scene(dataset, seed=seed) if scorer_name == "s3" else None
    rows: list[dict[str, Any]] = []

    for frac in budget_fractions:
        for policy in ("p1", "p3"):
            events, sc_s, hv_s, deadline_s = _run_policy_across_scenes(
                dataset=dataset,
                policy=policy,
                scorer_name=scorer_name,
                oof_s3=oof_s3,
                seed=seed,
                bandwidth_fraction=bandwidth_fraction,
                heavy_cost_s=heavy_cost_s,
                compute_budget_fraction=frac,
            )
            pm = compute_pipeline_metrics(
                tile_events=events,
                labels_by_id=dataset.labels_by_id,
                deadline_s=deadline_s,
                scorer_compute_used_s=sc_s,
                heavy_compute_used_s=hv_s,
                raw_only=True,
            )
            row: dict[str, Any] = {
                "budget_fraction": float(frac),
                "budget_s": float(len(dataset.tiles) * heavy_cost_s * frac),
                "policy": policy,
            }
            row.update(pm.to_dict())
            rows.append(row)

    return rows


def run_e3(
    dataset: ExperimentDataset,
    scorer_name: str = "s3",
    seed: int = 42,
    bandwidth_fractions: Sequence[float] = (0.15, 0.30, 0.50, 0.75, 1.00, 1.50),
    policies: Sequence[str] = ("p0", "p1", "p2", "p3", "oracle"),
    heavy_cost_s: float = 1.0,
    skip_threshold: float = 0.5,
    curve_bandwidth_fraction: float = 0.30,
) -> tuple[list[dict[str, Any]], dict[str, tuple[np.ndarray, np.ndarray]]]:
    """E3: Bandwidth sweep from scarce to plentiful + cumulative V curves."""
    oof_s3 = _fit_oof_s3_by_scene(dataset, seed=seed) if scorer_name == "s3" else None
    rows: list[dict[str, Any]] = []
    curves_by_policy: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    target_bw = min(bandwidth_fractions, key=lambda x: abs(x - curve_bandwidth_fraction))

    for bw_frac in bandwidth_fractions:
        for policy in policies:
            events, sc_s, hv_s, deadline_s = _run_policy_across_scenes(
                dataset=dataset,
                policy=policy,
                scorer_name=scorer_name,
                oof_s3=oof_s3,
                seed=seed,
                bandwidth_fraction=bw_frac,
                heavy_cost_s=heavy_cost_s,
                compute_budget_fraction=None,
                skip_threshold=skip_threshold,
            )
            pm = compute_pipeline_metrics(
                tile_events=events,
                labels_by_id=dataset.labels_by_id,
                deadline_s=deadline_s,
                scorer_compute_used_s=sc_s,
                heavy_compute_used_s=hv_s,
                raw_only=True,
            )
            row: dict[str, Any] = {
                "bandwidth_fraction": float(bw_frac),
                "policy": policy,
            }
            row.update(pm.to_dict())
            rows.append(row)

            if bw_frac == target_bw:
                curves_by_policy[policy] = compute_cumulative_value_curve(
                    tile_events=events,
                    labels_by_id=dataset.labels_by_id,
                    deadline_s=deadline_s,
                    raw_only=True,
                )

    return rows, curves_by_policy


def run_e4(
    num_scenes: int = 4,
    tiles_per_scene: int = 16,
    tile_sizes: Sequence[int] = (128, 256, 512),
    scorers: Sequence[str] = ("s1", "s2", "s2_mean", "s3"),
    seed: int = 42,
    warmup: int = 2,
    repeats: int = 3,
    n_splits: int = 4,
    sentinel2_dir: Path | str | None = None,
    reference_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """E4: Ablations across scorers (S1, S2, S2-mean-gradient, S3) and tile sizes (128, 256, 512)."""
    from capstone.experiments.data import load_sentinel2_dataset

    rows: list[dict[str, Any]] = []
    for size in tile_sizes:
        if sentinel2_dir is not None and reference_path is not None:
            if size == 256:
                ds = load_sentinel2_dataset(sentinel2_dir, reference_path, tile_size=size)
            else:
                # Re-tile real scenes at the ablation size and inherit parent tile labels by center
                from capstone.reference import ReferenceEntry, ReferenceTable
                from capstone.sources.sentinel2 import Sentinel2WindowedSource

                ref = ReferenceTable.from_csv(reference_path)
                root = Path(sentinel2_dir)
                s_dirs = sorted(p for p in root.iterdir() if p.is_dir() and (p / "B02.tif").is_file())
                all_t: list[Tile] = []
                sc_map: dict[str, list[Tile]] = {}
                lbl_map: dict[str, int] = {}
                ref_entries: dict[str, ReferenceEntry] = {}
                for sd in s_dirs:
                    src = Sentinel2WindowedSource(scene_dir=sd, tile_size=size)
                    st: list[Tile] = []
                    for t in src.tiles():
                        # Map center pixel back to 256x256 reference grid
                        pr = (t.row * size + size // 2) // 256
                        pc = (t.col * size + size // 2) // 256
                        parent_id = f"{sd.name}_r{pr:03d}_c{pc:03d}"
                        if parent_id not in ref:
                            continue
                        is_v = int(ref.lookup(parent_id).is_valuable)
                        st.append(t)
                        lbl_map[t.tile_id] = is_v
                        ref_entries[t.tile_id] = ReferenceEntry(tile_id=t.tile_id, is_valuable=is_v)
                    if st:
                        sc_map[sd.name] = st
                        all_t.extend(st)
                ds = ExperimentDataset(
                    tiles=all_t,
                    scenes=sc_map,
                    labels_by_id=lbl_map,
                    reference=ReferenceTable(ref_entries),
                )
        else:
            ds = build_synthetic_dataset(
                num_scenes=num_scenes,
                tiles_per_scene=tiles_per_scene,
                height=size,
                width=size,
                seed=seed,
            )
        for s_name in scorers:
            res = _evaluate_scorer_on_dataset(
                scorer_name=s_name,
                dataset=ds,
                seed=seed,
                warmup=warmup,
                repeats=repeats,
                n_splits=n_splits,
            )
            rows.append(
                {
                    "scorer": s_name,
                    "tile_size": int(size),
                    "roc_auc": res["roc_auc"],
                    "pr_auc": res["pr_auc"],
                    "precision_at_20": res["precision_at_20"],
                    "recall_at_20": res["recall_at_20"],
                    "median_ms": res["median_ms"],
                    "p95_ms": res["p95_ms"],
                }
            )
    return rows
