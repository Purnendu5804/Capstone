"""Smoke tests for the E1-E4 batch experiment harness and plotting CLI."""

from __future__ import annotations

from pathlib import Path

from capstone.experiments.__main__ import main as experiments_main
from capstone.experiments.data import build_synthetic_dataset
from capstone.experiments.suite import run_e1, run_e2, run_e3, run_e4


def test_experiment_suite_functions() -> None:
    ds = build_synthetic_dataset(num_scenes=3, tiles_per_scene=10, height=32, width=32, seed=42)

    e1_rows = run_e1(ds, warmup=1, repeats=1, n_splits=3)
    assert [r["scorer"] for r in e1_rows] == ["random", "s1", "s2", "s3", "oracle"]
    oracle_row = next(r for r in e1_rows if r["scorer"] == "oracle")
    assert oracle_row["roc_auc"] == 1.0

    e2_rows = run_e2(ds, budget_fractions=(0.25, 1.0), seed=42)
    assert len(e2_rows) == 4
    assert {r["policy"] for r in e2_rows} == {"p1", "p3"}

    e3_rows, curves = run_e3(
        ds,
        bandwidth_fractions=(0.30, 1.00),
        curve_bandwidth_fraction=0.30,
        seed=42,
    )
    assert len(e3_rows) == 10
    assert set(curves.keys()) == {"p0", "p1", "p2", "p3", "oracle"}

    e4_rows = run_e4(
        num_scenes=2,
        tiles_per_scene=6,
        tile_sizes=(32, 64),
        warmup=1,
        repeats=1,
        n_splits=2,
        seed=42,
    )
    assert len(e4_rows) == 8


def test_experiments_cli_writes_csvs_and_plots(tmp_path: Path) -> None:
    rc = experiments_main(
        [
            "--out",
            str(tmp_path),
            "--num-scenes",
            "3",
            "--tiles-per-scene",
            "8",
            "--tile-size",
            "32",
            "--warmup",
            "1",
            "--repeats",
            "1",
        ]
    )
    assert rc == 0

    for fname in (
        "e1_table.csv",
        "e2_table.csv",
        "e3_table.csv",
        "e4_table.csv",
        "fig_e3_main.pdf",
        "fig_e3_main.png",
        "fig_e2e4_sweeps.pdf",
        "fig_e2e4_sweeps.png",
    ):
        p = tmp_path / fname
        assert p.is_file(), f"Missing output file: {p}"
        assert p.stat().st_size > 0
