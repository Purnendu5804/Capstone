"""E5 Memory Benchmark: whole-scene loading vs. windowed streaming on a real Sentinel-2 granule."""

from __future__ import annotations

import argparse
import csv
import json
import resource
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import rasterio

from capstone.sources.sentinel2 import DEFAULT_BANDS, Sentinel2WindowedSource

E5_COLUMNS = [
    "mode",
    "scene_id",
    "height",
    "width",
    "tile_size",
    "tiles_yielded",
    "peak_rss_mb",
    "wall_time_s",
]


def _ru_maxrss_to_mb(ru_maxrss: int) -> float:
    """Convert platform-specific ru_maxrss (bytes on macOS, KiB on Linux) to MiB."""
    if sys.platform == "darwin":
        return float(ru_maxrss) / (1024.0 * 1024.0)
    return float(ru_maxrss) / 1024.0


def _run_whole_scene(scene_dir: Path, tile_size: int) -> dict[str, Any]:
    """Load all 4 bands completely into RAM before slicing into tiles."""
    t0 = time.perf_counter()
    bands: list[np.ndarray] = []
    height = 0
    width = 0
    for b in DEFAULT_BANDS:
        with rasterio.open(scene_dir / f"{b}.tif") as src:
            arr = src.read(1)
            height, width = arr.shape
            bands.append(arr)
    cube = np.stack(bands, axis=-1)
    # Materialize float64 working copy typical of naive full-scene preprocessing
    _ = cube.astype(np.float64)

    tiles_yielded = 0
    for r in range(0, height - tile_size + 1, tile_size):
        for c in range(0, width - tile_size + 1, tile_size):
            patch = cube[r : r + tile_size, c : c + tile_size, :]
            if float(np.mean(np.all(patch == 0, axis=2))) <= 0.10:
                tiles_yielded += 1

    wall_s = time.perf_counter() - t0
    peak_mb = _ru_maxrss_to_mb(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return {
        "mode": "whole_scene",
        "scene_id": scene_dir.name,
        "height": height,
        "width": width,
        "tile_size": tile_size,
        "tiles_yielded": tiles_yielded,
        "peak_rss_mb": peak_mb,
        "wall_time_s": wall_s,
    }


def _run_windowed(scene_dir: Path, tile_size: int) -> dict[str, Any]:
    """Stream tiles via Sentinel2WindowedSource using horizontal strip windows."""
    t0 = time.perf_counter()
    with rasterio.open(scene_dir / f"{DEFAULT_BANDS[0]}.tif") as src:
        height, width = src.height, src.width

    source = Sentinel2WindowedSource(scene_dir=scene_dir, tile_size=tile_size)
    tiles_yielded = 0
    for tile in source.tiles():
        _ = float(np.var(tile.pixels[:, :, 3].astype(np.float64)))
        tiles_yielded += 1

    wall_s = time.perf_counter() - t0
    peak_mb = _ru_maxrss_to_mb(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return {
        "mode": "windowed_streaming",
        "scene_id": scene_dir.name,
        "height": height,
        "width": width,
        "tile_size": tile_size,
        "tiles_yielded": tiles_yielded,
        "peak_rss_mb": peak_mb,
        "wall_time_s": wall_s,
    }


def _measure_in_subprocess(mode: str, scene_dir: Path, tile_size: int) -> dict[str, Any]:
    """Run a single memory mode in an isolated child process for clean peak RSS."""
    out = subprocess.check_output(
        [
            sys.executable,
            "-m",
            "capstone.experiments.e5_memory",
            "--worker",
            mode,
            "--scene-dir",
            str(scene_dir),
            "--tile-size",
            str(tile_size),
        ],
        text=True,
    )
    return json.loads(out.strip().splitlines()[-1])


def pick_largest_scene(data_dir: Path) -> Path:
    """Return the scene directory in data_dir with the largest pixel footprint."""
    candidates = [
        p for p in sorted(data_dir.iterdir()) if p.is_dir() and (p / "B02.tif").is_file()
    ]
    if not candidates:
        raise FileNotFoundError(f"No Sentinel-2 scene directories with B02.tif found in {data_dir}")

    def _area(scene_dir: Path) -> int:
        with rasterio.open(scene_dir / "B02.tif") as src:
            return int(src.height * src.width)

    return max(candidates, key=_area)


def run_e5(scene_dir: Path, out_csv: Path | str, tile_size: int = 256) -> list[dict[str, Any]]:
    """Run both whole-scene and windowed modes in isolated subprocesses and save CSV."""
    rows = [
        _measure_in_subprocess("whole_scene", scene_dir, tile_size),
        _measure_in_subprocess("windowed_streaming", scene_dir, tile_size),
    ]
    out_path = Path(out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=E5_COLUMNS, lineterminator="\n")
        writer.writeheader()
        for r in rows:
            writer.writerow(
                {
                    "mode": r["mode"],
                    "scene_id": r["scene_id"],
                    "height": r["height"],
                    "width": r["width"],
                    "tile_size": r["tile_size"],
                    "tiles_yielded": r["tiles_yielded"],
                    "peak_rss_mb": f"{r['peak_rss_mb']:.2f}",
                    "wall_time_s": f"{r['wall_time_s']:.4f}",
                }
            )
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="E5 memory benchmark: whole-scene vs. windowed.")
    parser.add_argument("--data-dir", type=str, default="data/sentinel2", help="Sentinel-2 root dir.")
    parser.add_argument("--scene-dir", type=str, default=None, help="Specific scene directory.")
    parser.add_argument("--tile-size", type=int, default=256, help="Tile size in px (default: 256).")
    parser.add_argument("--out", type=str, default="results/e5_table.csv", help="Output CSV path.")
    parser.add_argument("--worker", choices=("whole_scene", "windowed_streaming"), default=None)
    args = parser.parse_args(argv)

    scene_dir = Path(args.scene_dir) if args.scene_dir else pick_largest_scene(Path(args.data_dir))

    if args.worker == "whole_scene":
        print(json.dumps(_run_whole_scene(scene_dir, args.tile_size)))
        return 0
    if args.worker == "windowed_streaming":
        print(json.dumps(_run_windowed(scene_dir, args.tile_size)))
        return 0

    rows = run_e5(scene_dir=scene_dir, out_csv=Path(args.out), tile_size=args.tile_size)
    print(f"Saved {args.out}:")
    for r in rows:
        print(
            f"  {r['mode']:<20} {r['height']}x{r['width']} | "
            f"{r['tiles_yielded']:>4} tiles | peak RSS = {r['peak_rss_mb']:.2f} MB | "
            f"time = {r['wall_time_s']:.3f}s"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
