"""Unit tests for S3 lightweight ML scorer and feature extraction."""

from __future__ import annotations

import numpy as np
import pytest

from capstone.contracts.types import Tile
from capstone.experiments.data import build_synthetic_dataset
from capstone.scorers.ml import (
    FEATURE_NAMES,
    S3MLScorer,
    cross_val_s3_group_kfold,
    extract_tile_features,
)
from capstone.scorers.registry import build_scorer, list_scorers


def _make_tile(
    tile_id: str,
    b02: int,
    b03: int,
    b04: int,
    b08: int,
    strip_id: str = "scene-0",
    size: int = 16,
) -> Tile:
    arr = np.zeros((size, size, 4), dtype=np.uint16)
    arr[:, :, 0] = b02
    arr[:, :, 1] = b03
    arr[:, :, 2] = b04
    arr[:, :, 3] = b08
    return Tile(
        tile_id=tile_id,
        strip_id=strip_id,
        row=0,
        col=0,
        pixels=arr,
        band_names=("B02", "B03", "B04", "B08"),
        timestamp=0.0,
    )


def test_registry_contains_s3() -> None:
    assert "s3" in list_scorers()
    assert isinstance(build_scorer("s3"), S3MLScorer)
    assert isinstance(build_scorer("s3_ml"), S3MLScorer)
    assert isinstance(build_scorer("ml"), S3MLScorer)


def test_extract_tile_features_values() -> None:
    # B02=1000, B03=2000, B04=1000, B08=3000 -> scale 10000
    tile = _make_tile("t1", 1000, 2000, 1000, 3000)
    feats = extract_tile_features(tile, scale=10000.0, bright_threshold=0.15)
    assert feats.shape == (len(FEATURE_NAMES),)
    assert np.all(np.isfinite(feats))

    # NDVI = (0.3 - 0.1) / (0.3 + 0.1) = 0.5
    assert feats[11] == pytest.approx(0.5, abs=1e-4)
    # NDWI = (0.2 - 0.3) / (0.2 + 0.3) = -0.2
    assert feats[12] == pytest.approx(-0.2, abs=1e-4)
    # Overall brightness = (0.1+0.2+0.1+0.3)/4 = 0.175 > 0.15 -> bright fraction 1.0
    assert feats[13] == pytest.approx(1.0)


def test_s3_unfitted_raises_and_fit_scores_in_unit_interval() -> None:
    ds = build_synthetic_dataset(num_scenes=2, tiles_per_scene=10, height=32, width=32, seed=7)
    scorer = S3MLScorer(seed=7)
    with pytest.raises(RuntimeError, match="fitted"):
        scorer.score(ds.tiles[0])

    labels = [ds.labels_by_id[t.tile_id] for t in ds.tiles]
    scorer.fit(ds.tiles, labels)
    assert scorer.is_fitted
    for t in ds.tiles[:5]:
        s = scorer.score(t)
        assert 0.0 <= s <= 1.0


def test_s3_single_class_fallback() -> None:
    t0 = _make_tile("t0", 1000, 1000, 1000, 1000)
    scorer = S3MLScorer().fit([t0], [1])
    assert scorer.score(t0) == pytest.approx(1.0)


def test_cross_val_s3_group_kfold_deterministic() -> None:
    ds = build_synthetic_dataset(num_scenes=3, tiles_per_scene=10, height=32, width=32, seed=11)
    labels = [ds.labels_by_id[t.tile_id] for t in ds.tiles]

    res1 = cross_val_s3_group_kfold(ds.tiles, labels, n_splits=3, seed=11)
    res2 = cross_val_s3_group_kfold(ds.tiles, labels, n_splits=3, seed=11)

    assert res1.oof_scores.shape == (len(ds.tiles),)
    assert res1.n_splits == 3
    assert len(res1.fold_models) == 3
    assert np.all((res1.oof_scores >= 0.0) & (res1.oof_scores <= 1.0))
    np.testing.assert_allclose(res1.oof_scores, res2.oof_scores)


def test_cross_val_s3_requires_two_groups() -> None:
    ds = build_synthetic_dataset(num_scenes=2, tiles_per_scene=4, height=16, width=16, seed=1)
    labels = [ds.labels_by_id[t.tile_id] for t in ds.tiles]
    with pytest.raises(ValueError, match="2 distinct"):
        cross_val_s3_group_kfold(ds.tiles, labels, groups=["only-one"] * len(ds.tiles))
