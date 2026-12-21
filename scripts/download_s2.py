"""Download 12 diverse Sentinel-2 L2A scenes from AWS Earth Search STAC API (no auth)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import rasterio
from pystac_client import Client
from rasterio.windows import Window

STAC_URL = "https://earth-search.aws.element84.com/v1"
COLLECTION = "sentinel-2-l2a"

# Asset name in Earth Search STAC -> canonical Sentinel-2 band name
BAND_MAP: dict[str, str] = {
    "blue": "B02",
    "green": "B03",
    "red": "B04",
    "nir": "B08",
}

# 12 diverse scenes spanning urban, farmland, ocean, desert, and cloud cover
SCENE_SPECS: list[dict[str, Any]] = [
    # Urban (3)
    {"slug": "urban_tokyo", "category": "urban", "split": "train", "bbox": [139.60, 35.55, 139.90, 35.80], "cloud_range": (0, 15)},
    {"slug": "urban_london", "category": "urban", "split": "val", "bbox": [-0.25, 51.40, 0.05, 51.60], "cloud_range": (0, 15)},
    {"slug": "urban_mumbai", "category": "urban", "split": "test", "bbox": [72.75, 18.90, 73.00, 19.20], "cloud_range": (0, 15)},
    # Farmland (3)
    {"slug": "farmland_fresno", "category": "farmland", "split": "train", "bbox": [-119.95, 36.60, -119.60, 36.90], "cloud_range": (0, 15)},
    {"slug": "farmland_punjab", "category": "farmland", "split": "train", "bbox": [75.60, 30.80, 75.95, 31.10], "cloud_range": (0, 15)},
    {"slug": "farmland_iowa", "category": "farmland", "split": "test", "bbox": [-93.80, 41.90, -93.45, 42.20], "cloud_range": (0, 15)},
    # Ocean (2)
    {"slug": "ocean_bahamas", "category": "ocean", "split": "train", "bbox": [-77.50, 24.00, -77.10, 24.30], "cloud_range": (0, 15)},
    {"slug": "ocean_med", "category": "ocean", "split": "test", "bbox": [15.10, 36.10, 15.50, 36.40], "cloud_range": (0, 15)},
    # Desert (2)
    {"slug": "desert_sahara", "category": "desert", "split": "train", "bbox": [2.20, 24.80, 2.60, 25.10], "cloud_range": (0, 10)},
    {"slug": "desert_mojave", "category": "desert", "split": "val", "bbox": [-115.70, 35.10, -115.30, 35.40], "cloud_range": (0, 10)},
    # Cloud cover (2)
    {"slug": "cloud_seattle", "category": "cloud", "split": "train", "bbox": [-122.45, 47.45, -122.15, 47.75], "cloud_range": (40, 85)},
    {"slug": "cloud_manaus", "category": "cloud", "split": "train", "bbox": [-60.15, -3.25, -59.85, -2.95], "cloud_range": (40, 85)},
]


def _pick_item(
    client: Client,
    bbox: list[float],
    cloud_range: tuple[float, float],
    datetime_range: str = "2023-01-01/2024-12-31",
) -> Any:
    """Query STAC for the first item matching bbox and cloud cover range."""
    c_min, c_max = cloud_range
    search = client.search(
        collections=[COLLECTION],
        bbox=bbox,
        datetime=datetime_range,
        query={"eo:cloud_cover": {"gte": c_min, "lte": c_max}},
        max_items=10,
    )
    items = list(search.items())
    if not items:
        raise RuntimeError(
            f"No Sentinel-2 items found for bbox={bbox} cloud={cloud_range} date={datetime_range}"
        )
    # Prefer items containing all 4 required 10m assets
    for item in items:
        if all(k in item.assets for k in BAND_MAP):
            return item
    raise RuntimeError(f"Matching items lacked required 10m assets: {list(BAND_MAP.keys())}")


def _download_band_window(
    href: str,
    out_path: Path,
    window_size: int | None,
    max_retries: int = 4,
) -> tuple[int, int]:
    """Read a centered window (or full band if window_size is None) and write GeoTIFF."""
    gdal_env = {
        "GDAL_DISABLE_READDIR_ON_OPEN": "EMPTY_DIR",
        "GDAL_HTTP_MAX_RETRY": "5",
        "GDAL_HTTP_RETRY_DELAY": "2",
        "GDAL_HTTP_TIMEOUT": "120",
        "CPL_VSIL_CURL_CHUNK_SIZE": "1048576",
    }
    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            with rasterio.Env(**gdal_env), rasterio.open(href) as src:
                h, w = src.height, src.width
                if window_size is None or (window_size >= h and window_size >= w):
                    win = Window(0, 0, w, h)
                else:
                    cw = min(window_size, w)
                    ch = min(window_size, h)
                    col_off = (w - cw) // 2
                    row_off = (h - ch) // 2
                    win = Window(col_off, row_off, cw, ch)

                data = src.read(1, window=win).astype(np.uint16)
                transform = src.window_transform(win)
                profile = src.profile.copy()
                profile.update(
                    driver="GTiff",
                    height=int(win.height),
                    width=int(win.width),
                    count=1,
                    dtype="uint16",
                    transform=transform,
                    compress="deflate",
                    tiled=True,
                    blockxsize=256,
                    blockysize=256,
                )
                out_path.parent.mkdir(parents=True, exist_ok=True)
                with rasterio.open(out_path, "w", **profile) as dst:
                    dst.write(data, 1)
                return int(win.height), int(win.width)
        except (rasterio.errors.RasterioIOError, OSError) as exc:
            last_err = exc
            if attempt < max_retries:
                sleep_s = 2.0 * attempt
                print(f"    Retry {attempt}/{max_retries - 1} for {out_path.name} after error: {exc}")
                time.sleep(sleep_s)
    assert last_err is not None
    raise last_err


def download_scenes(
    out_dir: Path,
    splits_path: Path,
    window_size: int = 2048,
    e5_window_size: int | None = 4096,
) -> dict[str, list[str]]:
    """Download all 12 Sentinel-2 scenes and write data/scene_splits.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    client = Client.open(STAC_URL)

    splits: dict[str, list[str]] = {"train": [], "val": [], "test": []}
    manifest: list[dict[str, Any]] = []

    for idx, spec in enumerate(SCENE_SPECS):
        slug = spec["slug"]
        scene_dir = out_dir / slug
        meta_path = scene_dir / "metadata.json"

        # Use a larger crop for the first scene so E5 shows dramatic RSS savings
        win_sz = e5_window_size if idx == 0 and e5_window_size is not None else window_size

        if meta_path.is_file() and all((scene_dir / f"{b}.tif").is_file() for b in BAND_MAP.values()):
            with meta_path.open("r", encoding="utf-8") as f:
                meta = json.load(f)
            print(f"[{idx + 1}/12] Skipping {slug} (already downloaded: {meta['stac_id']})")
            splits[spec["split"]].append(slug)
            manifest.append(meta)
            continue

        print(f"[{idx + 1}/12] Querying {slug} ({spec['category']}, split={spec['split']})...")
        t0 = time.perf_counter()
        item = _pick_item(client, spec["bbox"], spec["cloud_range"])
        dims: tuple[int, int] = (0, 0)
        for asset_name, band_name in BAND_MAP.items():
            href = item.assets[asset_name].href
            out_tif = scene_dir / f"{band_name}.tif"
            dims = _download_band_window(href, out_tif, window_size=win_sz)

        elapsed = time.perf_counter() - t0
        meta = {
            "scene_id": slug,
            "stac_id": item.id,
            "category": spec["category"],
            "split": spec["split"],
            "datetime": item.properties.get("datetime"),
            "cloud_cover": item.properties.get("eo:cloud_cover"),
            "bbox": spec["bbox"],
            "height": dims[0],
            "width": dims[1],
            "bands": list(BAND_MAP.values()),
        }
        with meta_path.open("w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
            f.write("\n")

        splits[spec["split"]].append(slug)
        manifest.append(meta)
        print(f"    Saved {slug} ({dims[0]}x{dims[1]}, cloud={meta['cloud_cover']:.1f}%) in {elapsed:.1f}s")

    splits_path.parent.mkdir(parents=True, exist_ok=True)
    with splits_path.open("w", encoding="utf-8") as f:
        json.dump(splits, f, indent=2)
        f.write("\n")

    with (out_dir / "manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")

    print(f"\nSaved scene splits to {splits_path}: "
          f"train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])}")
    return splits


def main() -> int:
    parser = argparse.ArgumentParser(description="Download 12 diverse Sentinel-2 L2A scenes.")
    parser.add_argument("--out", type=str, default="data/sentinel2", help="Output directory.")
    parser.add_argument("--splits", type=str, default="data/scene_splits.json", help="Splits JSON path.")
    parser.add_argument(
        "--window-size",
        type=int,
        default=2048,
        help="Centered crop window in pixels per scene (default: 2048).",
    )
    parser.add_argument(
        "--e5-window-size",
        type=int,
        default=4096,
        help="Larger crop for first scene used by E5 memory benchmark (default: 4096).",
    )
    args = parser.parse_args()

    download_scenes(
        out_dir=Path(args.out),
        splits_path=Path(args.splits),
        window_size=args.window_size,
        e5_window_size=args.e5_window_size,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
