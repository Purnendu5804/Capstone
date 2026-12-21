"""Windowed streaming TileSource for Sentinel-2 GeoTIFF scenes."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window

from capstone.contracts.types import Tile

DEFAULT_BANDS: tuple[str, ...] = ("B02", "B03", "B04", "B08")


class Sentinel2WindowedSource:
    """Streams square tiles from Sentinel-2 GeoTIFF bands using horizontal strip windows.

    Never loads the entire granule into RAM: each read fetches a strip of height
    ``tile_size`` rows across the 4 bands, slices it into tiles, filters nodata tiles,
    and yields ``Tile`` records in capture order.
    """

    def __init__(
        self,
        scene_dir: Path | str,
        scene_id: str | None = None,
        band_names: Sequence[str] = DEFAULT_BANDS,
        tile_size: int = 256,
        overlap: int = 0,
        max_nodata_fraction: float = 0.10,
        nodata_value: int = 0,
        capture_interval_s: float = 0.5,
        start_timestamp_s: float = 0.0,
    ) -> None:
        if tile_size <= 0:
            raise ValueError(f"tile_size must be positive, got {tile_size}")
        if not (0 <= overlap < tile_size):
            raise ValueError(f"overlap must be in [0, tile_size), got {overlap}")
        if not (0.0 <= max_nodata_fraction <= 1.0):
            raise ValueError(
                f"max_nodata_fraction must be in [0.0, 1.0], got {max_nodata_fraction}"
            )
        if capture_interval_s < 0.0:
            raise ValueError(f"capture_interval_s must be non-negative, got {capture_interval_s}")

        self.scene_dir = Path(scene_dir)
        self.scene_id = scene_id if scene_id is not None else self.scene_dir.name
        self.band_names = tuple(band_names)
        self.tile_size = tile_size
        self.overlap = overlap
        self.stride = tile_size - overlap
        self.max_nodata_fraction = max_nodata_fraction
        self.nodata_value = nodata_value
        self.capture_interval_s = capture_interval_s
        self.start_timestamp_s = start_timestamp_s

        self._band_paths = [self.scene_dir / f"{b}.tif" for b in self.band_names]
        for bp in self._band_paths:
            if not bp.is_file():
                raise FileNotFoundError(f"Missing Sentinel-2 band GeoTIFF: {bp}")

    def tiles(self) -> Iterator[Tile]:
        """Yield valid uint16 Tile objects in row-major capture order."""
        datasets = [rasterio.open(p) for p in self._band_paths]
        try:
            height = datasets[0].height
            width = datasets[0].width
            for ds in datasets[1:]:
                if ds.height != height or ds.width != width:
                    raise ValueError(
                        f"Band dimensions mismatch in {self.scene_dir}: "
                        f"expected ({height}, {width}), got ({ds.height}, {ds.width})"
                    )

            ts = self.start_timestamp_s
            tile_idx = 0
            row_idx = 0
            for row_off in range(0, height - self.tile_size + 1, self.stride):
                win = Window(0, row_off, width, self.tile_size)
                # Read one horizontal strip per band; stack to (H, W, C)
                strip_bands = [ds.read(1, window=win).astype(np.uint16, copy=False) for ds in datasets]
                strip = np.stack(strip_bands, axis=-1)

                col_idx = 0
                for col_off in range(0, width - self.tile_size + 1, self.stride):
                    patch = strip[:, col_off : col_off + self.tile_size, :]
                    # Nodata pixel: all bands equal nodata_value
                    nodata_mask = np.all(patch == self.nodata_value, axis=2)
                    nodata_frac = float(np.mean(nodata_mask))
                    if nodata_frac > self.max_nodata_fraction:
                        col_idx += 1
                        continue

                    tile_id = f"{self.scene_id}_r{row_idx:03d}_c{col_idx:03d}"
                    yield Tile(
                        tile_id=tile_id,
                        strip_id=self.scene_id,
                        row=row_idx,
                        col=col_idx,
                        pixels=np.ascontiguousarray(patch),
                        band_names=self.band_names,
                        timestamp=float(ts),
                    )
                    ts += self.capture_interval_s
                    tile_idx += 1
                    col_idx += 1

                del strip_bands, strip
                row_idx += 1
        finally:
            for ds in datasets:
                ds.close()
