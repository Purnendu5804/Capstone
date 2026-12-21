"""CLI entrypoint for running the E1-E4 batch experiment suite."""

from __future__ import annotations

import argparse
from pathlib import Path

from capstone.experiments.data import (
    build_synthetic_dataset,
    load_folder_dataset,
    load_sentinel2_dataset,
)
from capstone.experiments.plots import plot_e2e4_sweeps, plot_e3_main
from capstone.experiments.suite import (
    E1_COLUMNS,
    E2_COLUMNS,
    E3_COLUMNS,
    E4_COLUMNS,
    run_e1,
    run_e2,
    run_e3,
    run_e4,
    write_csv,
)


def main(argv: list[str] | None = None) -> int:
    """Run E1, E2, E3, and E4 experiments and write CSV tables and PDF/PNG plots."""
    parser = argparse.ArgumentParser(
        prog="capstone.experiments",
        description="Run Capstone E1-E4 batch experiment suite.",
    )
    parser.add_argument(
        "--source",
        choices=("synthetic", "folder", "sentinel2"),
        default="synthetic",
        help="Tile dataset source (default: synthetic).",
    )
    parser.add_argument("--tiles-dir", type=str, default=None, help="Folder or Sentinel-2 dataset directory.")
    parser.add_argument("--reference", type=str, default=None, help="Reference labels CSV path.")
    parser.add_argument("--out", type=str, default="results", help="Output directory (default: results).")
    parser.add_argument("--num-scenes", type=int, default=5, help="Synthetic scenes (default: 5).")
    parser.add_argument("--tiles-per-scene", type=int, default=20, help="Tiles per scene (default: 20).")
    parser.add_argument("--tile-size", type=int, default=256, help="Base tile size in px (default: 256).")
    parser.add_argument("--seed", type=int, default=42, help="RNG seed (default: 42).")
    parser.add_argument("--warmup", type=int, default=3, help="Benchmark warmup iterations.")
    parser.add_argument("--repeats", type=int, default=5, help="Benchmark repeat iterations.")
    parser.add_argument("--skip-plots", action="store_true", help="Skip matplotlib figure export.")
    args = parser.parse_args(argv)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.source == "folder":
        if not args.tiles_dir or not args.reference:
            parser.error("--tiles-dir and --reference are required when --source folder")
        dataset = load_folder_dataset(args.tiles_dir, args.reference)
    elif args.source == "sentinel2":
        if not args.tiles_dir or not args.reference:
            parser.error("--tiles-dir and --reference are required when --source sentinel2")
        dataset = load_sentinel2_dataset(
            args.tiles_dir,
            args.reference,
            tile_size=args.tile_size,
        )
    else:
        dataset = build_synthetic_dataset(
            num_scenes=args.num_scenes,
            tiles_per_scene=args.tiles_per_scene,
            height=args.tile_size,
            width=args.tile_size,
            seed=args.seed,
        )

    print(f"Running E1 on {len(dataset.tiles)} tiles across {len(dataset.scenes)} scenes...")
    e1_rows = run_e1(
        dataset=dataset,
        seed=args.seed,
        warmup=args.warmup,
        repeats=args.repeats,
    )
    e1_path = write_csv(out_dir / "e1_table.csv", e1_rows, E1_COLUMNS)
    print(f"Saved {e1_path}")

    print("Running E2 compute-budget sweep (P1 vs. P3)...")
    e2_rows = run_e2(dataset=dataset, seed=args.seed)
    e2_path = write_csv(out_dir / "e2_table.csv", e2_rows, E2_COLUMNS)
    print(f"Saved {e2_path}")

    print("Running E3 bandwidth sweep (P0, P1, P2, P3, Oracle)...")
    e3_rows, curves = run_e3(dataset=dataset, seed=args.seed)
    e3_path = write_csv(out_dir / "e3_table.csv", e3_rows, E3_COLUMNS)
    print(f"Saved {e3_path}")

    print("Running E4 ablations (S1, S2, S2-mean, S3; tile sizes 128, 256, 512)...")
    e4_rows = run_e4(
        num_scenes=min(4, max(2, args.num_scenes)),
        tiles_per_scene=min(16, args.tiles_per_scene),
        tile_sizes=(128, 256, 512),
        seed=args.seed,
        warmup=min(2, args.warmup),
        repeats=min(3, args.repeats),
        sentinel2_dir=args.tiles_dir if args.source == "sentinel2" else None,
        reference_path=args.reference if args.source == "sentinel2" else None,
    )
    e4_path = write_csv(out_dir / "e4_table.csv", e4_rows, E4_COLUMNS)
    print(f"Saved {e4_path}")

    if not args.skip_plots:
        fig_e3_pdf = plot_e3_main(
            curves_by_policy=curves,
            out_pdf=out_dir / "fig_e3_main.pdf",
            out_png=out_dir / "fig_e3_main.png",
        )
        print(f"Saved {fig_e3_pdf} (and .png)")

        fig_e2e4_pdf = plot_e2e4_sweeps(
            e2_rows=e2_rows,
            e4_rows=e4_rows,
            out_pdf=out_dir / "fig_e2e4_sweeps.pdf",
            out_png=out_dir / "fig_e2e4_sweeps.png",
        )
        print(f"Saved {fig_e2e4_pdf} (and .png)")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
