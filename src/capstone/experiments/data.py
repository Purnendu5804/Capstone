"""Dataset loaders and synthetic multi-scene builder for batch experiments."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

from capstone.contracts.types import Tile
from capstone.reference import ReferenceEntry, ReferenceTable
from capstone.sources.folder import FolderTileSource
from capstone.sources.synthetic import SyntheticTileSource


class ListTileSource:
    """TileSource adapter over an in-memory sequence of tiles."""

    def __init__(self, tiles: list[Tile]) -> None:
        self._tiles = list(tiles)

    def tiles(self) -> Iterator[Tile]:
        yield from self._tiles


@dataclass(frozen=True)
class ExperimentDataset:
    """Grouped multi-scene tiles paired with binary ground-truth labels."""

    tiles: list[Tile]
    scenes: dict[str, list[Tile]]
    labels_by_id: dict[str, int]
    reference: ReferenceTable

    @property
    def scene_ids(self) -> list[str]:
        return list(self.scenes.keys())

    @property
    def total_bytes(self) -> int:
        return sum(t.size_bytes for t in self.tiles)


def build_synthetic_dataset(
    num_scenes: int = 5,
    tiles_per_scene: int = 20,
    height: int = 256,
    width: int = 256,
    band_names: tuple[str, ...] = ("B02", "B03", "B04", "B08"),
    seed: int = 42,
    value_threshold: float = 0.5,
) -> ExperimentDataset:
    """Build a deterministic multi-scene synthetic dataset for pipeline verification."""
    if num_scenes < 2:
        raise ValueError(f"num_scenes must be >= 2 for GroupKFold, got {num_scenes}")
    if tiles_per_scene <= 0:
        raise ValueError(f"tiles_per_scene must be positive, got {tiles_per_scene}")

    all_tiles: list[Tile] = []
    scenes: dict[str, list[Tile]] = {}
    labels_by_id: dict[str, int] = {}
    entries: dict[str, ReferenceEntry] = {}

    for s_idx in range(num_scenes):
        scene_id = f"scene-{s_idx:03d}"
        source = SyntheticTileSource(
            num_tiles=tiles_per_scene,
            height=height,
            width=width,
            band_names=band_names,
            seed=seed + s_idx * 101,
            strip_id=scene_id,
        )
        scene_tiles = list(source.tiles())
        scenes[scene_id] = scene_tiles
        all_tiles.extend(scene_tiles)

        for tile in scene_tiles:
            gt_val = source.ground_truth_value(tile.tile_id)
            is_val = 1 if gt_val >= value_threshold else 0
            labels_by_id[tile.tile_id] = is_val
            entries[tile.tile_id] = ReferenceEntry(
                tile_id=tile.tile_id,
                is_valuable=is_val,
                label="valuable" if is_val == 1 else "not_valuable",
                confidence=1.0,
            )

    return ExperimentDataset(
        tiles=all_tiles,
        scenes=scenes,
        labels_by_id=labels_by_id,
        reference=ReferenceTable(entries),
    )


def load_folder_dataset(
    folder_path: Path | str,
    reference_path: Path | str,
) -> ExperimentDataset:
    """Load a real multi-scene dataset from a tile folder and reference CSV."""
    folder = Path(folder_path)
    manifest_path = folder / "manifest.csv"
    reference = ReferenceTable.from_csv(
        reference_path,
        manifest_path=manifest_path if manifest_path.is_file() else None,
    )

    source = FolderTileSource(folder=folder)
    all_tiles = list(source.tiles())
    if not all_tiles:
        raise ValueError(f"No tiles found in {folder}")

    scenes: dict[str, list[Tile]] = {}
    labels_by_id: dict[str, int] = {}
    for tile in all_tiles:
        scenes.setdefault(tile.strip_id, []).append(tile)
        labels_by_id[tile.tile_id] = int(reference.lookup(tile.tile_id).is_valuable)

    return ExperimentDataset(
        tiles=all_tiles,
        scenes=scenes,
        labels_by_id=labels_by_id,
        reference=reference,
    )


def load_sentinel2_dataset(
    data_dir: Path | str,
    reference_path: Path | str,
    tile_size: int = 256,
    overlap: int = 0,
    max_nodata_fraction: float = 0.10,
) -> ExperimentDataset:
    """Load real Sentinel-2 scenes using windowed streaming and a reference CSV."""
    from capstone.sources.sentinel2 import Sentinel2WindowedSource

    root = Path(data_dir)
    reference = ReferenceTable.from_csv(reference_path)

    scene_dirs = sorted(
        p for p in root.iterdir() if p.is_dir() and (p / "B02.tif").is_file()
    )
    if not scene_dirs:
        raise ValueError(f"No Sentinel-2 scene directories found in {root}")

    all_tiles: list[Tile] = []
    scenes: dict[str, list[Tile]] = {}
    labels_by_id: dict[str, int] = {}

    for s_dir in scene_dirs:
        source = Sentinel2WindowedSource(
            scene_dir=s_dir,
            tile_size=tile_size,
            overlap=overlap,
            max_nodata_fraction=max_nodata_fraction,
        )
        scene_tiles: list[Tile] = []
        for tile in source.tiles():
            if tile.tile_id not in reference:
                continue
            scene_tiles.append(tile)
            labels_by_id[tile.tile_id] = int(reference.lookup(tile.tile_id).is_valuable)
        if scene_tiles:
            scenes[s_dir.name] = scene_tiles
            all_tiles.extend(scene_tiles)

    if not all_tiles:
        raise ValueError(
            f"No tiles matched between {root} and reference CSV {reference_path}"
        )

    return ExperimentDataset(
        tiles=all_tiles,
        scenes=scenes,
        labels_by_id=labels_by_id,
        reference=reference,
    )
