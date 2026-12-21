"""Unit tests for windowed Sentinel-2 tiler and EuroSAT model helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from capstone.models.eurosat import EuroSATHeavyModel, tile_to_rgb_image
from capstone.models.registry import build_model, list_models
from capstone.sources.sentinel2 import DEFAULT_BANDS, Sentinel2WindowedSource


def _write_scene(
    scene_dir: Path,
    height: int = 128,
    width: int = 128,
    nodata_bottom: bool = False,
) -> None:
    scene_dir.mkdir(parents=True, exist_ok=True)
    transform = from_origin(0.0, float(height * 10), 10.0, 10.0)
    for idx, band in enumerate(DEFAULT_BANDS):
        arr = np.full((height, width), 1000 + idx * 200, dtype=np.uint16)
        if nodata_bottom:
            arr[height // 2 :, :] = 0
        with rasterio.open(
            scene_dir / f"{band}.tif",
            "w",
            driver="GTiff",
            height=height,
            width=width,
            count=1,
            dtype="uint16",
            crs="EPSG:32632",
            transform=transform,
        ) as dst:
            dst.write(arr, 1)


def test_windowed_source_yields_tiles_in_order(tmp_path: Path) -> None:
    _write_scene(tmp_path / "scene_a", height=128, width=128)
    src = Sentinel2WindowedSource(
        scene_dir=tmp_path / "scene_a",
        tile_size=64,
        overlap=0,
        capture_interval_s=1.0,
    )
    tiles = list(src.tiles())
    assert len(tiles) == 4
    assert [(t.row, t.col) for t in tiles] == [(0, 0), (0, 1), (1, 0), (1, 1)]
    assert [t.timestamp for t in tiles] == [0.0, 1.0, 2.0, 3.0]
    assert all(t.pixels.shape == (64, 64, 4) for t in tiles)
    assert all(t.band_names == DEFAULT_BANDS for t in tiles)


def test_windowed_source_filters_nodata_tiles(tmp_path: Path) -> None:
    _write_scene(tmp_path / "scene_nd", height=128, width=128, nodata_bottom=True)
    src = Sentinel2WindowedSource(
        scene_dir=tmp_path / "scene_nd",
        tile_size=64,
        max_nodata_fraction=0.10,
    )
    tiles = list(src.tiles())
    assert len(tiles) == 2
    assert all(t.row == 0 for t in tiles)


def test_windowed_source_validation_and_missing_band(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        Sentinel2WindowedSource(tmp_path / "missing")
    _write_scene(tmp_path / "scene_b", height=64, width=64)
    with pytest.raises(ValueError, match="overlap"):
        Sentinel2WindowedSource(tmp_path / "scene_b", tile_size=64, overlap=64)


def test_eurosat_registered_and_rgb_conversion(tmp_path: Path) -> None:
    assert "eurosat" in list_models()
    model = build_model("eurosat")
    assert isinstance(model, EuroSATHeavyModel)

    _write_scene(tmp_path / "scene_rgb", height=64, width=64)
    tile = next(Sentinel2WindowedSource(tmp_path / "scene_rgb", tile_size=64).tiles())
    img = tile_to_rgb_image(tile)
    assert img.mode == "RGB"
    assert img.size == (64, 64)
