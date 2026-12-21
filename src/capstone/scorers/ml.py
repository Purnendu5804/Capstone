"""S3 lightweight ML scorer using cheap per-tile spectral and spatial features."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from skimage.filters import sobel
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from capstone.contracts.types import Tile

DEFAULT_BANDS: tuple[str, ...] = ("B02", "B03", "B04", "B08")

FEATURE_NAMES: tuple[str, ...] = (
    "b02_mean",
    "b02_std",
    "b03_mean",
    "b03_std",
    "b04_mean",
    "b04_std",
    "b08_mean",
    "b08_std",
    "brightness",
    "variance",
    "edge_density",
    "ndvi_mean",
    "ndwi_mean",
    "bright_pixel_fraction",
)

_EPS = 1e-6


def extract_tile_features(
    tile: Tile,
    scale: float = 10000.0,
    edge_threshold: float = 0.02,
    bright_threshold: float = 0.6,
) -> np.ndarray:
    """Extract 14 cheap per-tile features in float64 precision.

    Features:
        - Per-band mean and std for B02, B03, B04, B08 (8 features)
        - Overall brightness (mean across all pixels/bands)
        - Overall variance (variance across all pixels/bands)
        - Sobel edge density (on B08 if present, else channel 0)
        - Mean NDVI: (B08 - B04) / (B08 + B04 + eps)
        - Mean NDWI: (B03 - B08) / (B03 + B08 + eps)
        - Bright-pixel fraction (mean pixel brightness > bright_threshold)
    """
    if scale <= 0.0:
        raise ValueError(f"scale must be strictly positive, got {scale}")

    norm = tile.pixels.astype(np.float64) / scale
    band_index = {name: idx for idx, name in enumerate(tile.band_names)}

    features = np.zeros(len(FEATURE_NAMES), dtype=np.float64)

    # Per-band mean and std for B02, B03, B04, B08
    for i, band in enumerate(DEFAULT_BANDS):
        ch = band_index.get(band)
        if ch is not None:
            b_arr = norm[:, :, ch]
            features[2 * i] = float(np.mean(b_arr))
            features[2 * i + 1] = float(np.std(b_arr))

    # Overall brightness and variance
    features[8] = float(np.mean(norm))
    features[9] = float(np.var(norm))

    # Sobel edge density on B08 (or channel 0 fallback)
    edge_ch = band_index.get("B08", 0)
    edge_map = sobel(norm[:, :, edge_ch])
    features[10] = float(np.mean(edge_map > edge_threshold, dtype=np.float64))

    # NDVI = (B08 - B04) / (B08 + B04 + eps)
    if "B08" in band_index and "B04" in band_index:
        nir = norm[:, :, band_index["B08"]]
        red = norm[:, :, band_index["B04"]]
        features[11] = float(np.mean((nir - red) / (nir + red + _EPS)))

    # NDWI = (B03 - B08) / (B03 + B08 + eps)
    if "B03" in band_index and "B08" in band_index:
        green = norm[:, :, band_index["B03"]]
        nir = norm[:, :, band_index["B08"]]
        features[12] = float(np.mean((green - nir) / (green + nir + _EPS)))

    # Bright-pixel fraction across per-pixel mean brightness
    pixel_brightness = np.mean(norm, axis=2)
    features[13] = float(np.mean(pixel_brightness > bright_threshold, dtype=np.float64))

    return features


def _build_classifier(seed: int) -> Pipeline:
    """Create a class-balanced standardized LogisticRegression pipeline."""
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(
            class_weight="balanced",
            random_state=seed,
            max_iter=1000,
        ),
    )


class S3MLScorer:
    """Lightweight ML scorer (S3) trained with class-balanced LogisticRegression."""

    def __init__(
        self,
        model: Pipeline | None = None,
        scale: float = 10000.0,
        edge_threshold: float = 0.02,
        bright_threshold: float = 0.6,
        seed: int = 42,
        name: str = "s3",
        constant_prob: float | None = None,
    ) -> None:
        if scale <= 0.0:
            raise ValueError(f"scale must be strictly positive, got {scale}")
        if edge_threshold < 0.0:
            raise ValueError(f"edge_threshold must be non-negative, got {edge_threshold}")
        if bright_threshold < 0.0:
            raise ValueError(f"bright_threshold must be non-negative, got {bright_threshold}")

        self.model = model
        self.scale = float(scale)
        self.edge_threshold = float(edge_threshold)
        self.bright_threshold = float(bright_threshold)
        self.seed = seed
        self.name = name
        self._constant_prob = constant_prob

    @property
    def is_fitted(self) -> bool:
        """Return True if the scorer has a trained model or constant fallback."""
        return self.model is not None or self._constant_prob is not None

    def extract_features(self, tile: Tile) -> np.ndarray:
        """Extract the feature vector for a single tile."""
        return extract_tile_features(
            tile,
            scale=self.scale,
            edge_threshold=self.edge_threshold,
            bright_threshold=self.bright_threshold,
        )

    def fit(self, tiles: Sequence[Tile], labels: Sequence[int] | np.ndarray) -> S3MLScorer:
        """Fit the class-balanced LogisticRegression model on extracted tile features."""
        if len(tiles) == 0:
            raise ValueError("Cannot fit S3MLScorer on empty tiles")
        y_arr = np.asarray(labels, dtype=np.int64)
        if len(y_arr) != len(tiles):
            raise ValueError(
                f"Length mismatch: len(tiles)={len(tiles)} != len(labels)={len(y_arr)}"
            )

        x_mat = np.vstack([self.extract_features(t) for t in tiles])
        unique = np.unique(y_arr)
        if len(unique) < 2:
            self.model = None
            self._constant_prob = float(unique[0])
            return self

        self._constant_prob = None
        pipeline = _build_classifier(self.seed)
        pipeline.fit(x_mat, y_arr)
        self.model = pipeline
        return self

    def score(self, tile: Tile) -> float:
        """Predict probability of the tile being valuable in [0.0, 1.0]."""
        if not self.is_fitted:
            raise RuntimeError(
                "S3MLScorer must be fitted before calling score(). "
                "Call fit(tiles, labels) or pass a fitted model."
            )
        feats = self.extract_features(tile).reshape(1, -1)
        if self._constant_prob is not None:
            return self._constant_prob
        assert self.model is not None
        proba = self.model.predict_proba(feats)
        return float(proba[0, 1])


@dataclass(frozen=True)
class GroupKFoldS3Result:
    """Out-of-fold results from training S3MLScorer with GroupKFold by scene_id."""

    oof_scores: np.ndarray
    fold_models: list[S3MLScorer]
    n_splits: int
    feature_matrix: np.ndarray


def cross_val_s3_group_kfold(
    tiles: Sequence[Tile],
    labels: Sequence[int] | np.ndarray,
    groups: Sequence[str] | None = None,
    n_splits: int = 5,
    seed: int = 42,
    scale: float = 10000.0,
    edge_threshold: float = 0.02,
    bright_threshold: float = 0.6,
) -> GroupKFoldS3Result:
    """Train and evaluate S3MLScorer with leak-free GroupKFold split by scene_id.

    Args:
        tiles: Sequence of Tile objects.
        labels: Binary ground-truth labels (0 or 1) aligned with tiles.
        groups: Optional scene_id group per tile. Defaults to tile.strip_id.
        n_splits: Desired number of GroupKFold splits (clamped to unique group count).
        seed: Random seed for LogisticRegression.
        scale: Normalization scale factor for pixel values.
        edge_threshold: Threshold for Sobel edge density feature.
        bright_threshold: Threshold for bright-pixel fraction feature.
    """
    if len(tiles) == 0:
        raise ValueError("Cannot run GroupKFold on empty tiles")
    y_arr = np.asarray(labels, dtype=np.int64)
    if len(y_arr) != len(tiles):
        raise ValueError(
            f"Length mismatch: len(tiles)={len(tiles)} != len(labels)={len(y_arr)}"
        )

    group_arr = (
        np.asarray(groups)
        if groups is not None
        else np.asarray([t.strip_id for t in tiles])
    )
    if len(group_arr) != len(tiles):
        raise ValueError(
            f"Length mismatch: len(tiles)={len(tiles)} != len(groups)={len(group_arr)}"
        )

    unique_groups = np.unique(group_arr)
    if len(unique_groups) < 2:
        raise ValueError(
            f"GroupKFold requires at least 2 distinct scene_id groups, got {len(unique_groups)}"
        )
    effective_splits = min(n_splits, len(unique_groups))

    x_mat = np.vstack(
        [
            extract_tile_features(
                t,
                scale=scale,
                edge_threshold=edge_threshold,
                bright_threshold=bright_threshold,
            )
            for t in tiles
        ]
    )

    gkf = GroupKFold(n_splits=effective_splits)
    oof_scores = np.zeros(len(tiles), dtype=np.float64)
    fold_models: list[S3MLScorer] = []

    for train_idx, val_idx in gkf.split(x_mat, y_arr, group_arr):
        y_train = y_arr[train_idx]
        unique_train = np.unique(y_train)
        if len(unique_train) < 2:
            const_p = float(unique_train[0])
            oof_scores[val_idx] = const_p
            fold_models.append(
                S3MLScorer(
                    model=None,
                    scale=scale,
                    edge_threshold=edge_threshold,
                    bright_threshold=bright_threshold,
                    seed=seed,
                    constant_prob=const_p,
                )
            )
        else:
            pipe = _build_classifier(seed)
            pipe.fit(x_mat[train_idx], y_train)
            oof_scores[val_idx] = pipe.predict_proba(x_mat[val_idx])[:, 1]
            fold_models.append(
                S3MLScorer(
                    model=pipe,
                    scale=scale,
                    edge_threshold=edge_threshold,
                    bright_threshold=bright_threshold,
                    seed=seed,
                )
            )

    return GroupKFoldS3Result(
        oof_scores=oof_scores,
        fold_models=fold_models,
        n_splits=effective_splits,
        feature_matrix=x_mat,
    )
