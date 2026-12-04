"""Mock heavy model for testing and synthetic experiments."""

from __future__ import annotations

from collections.abc import Callable

from capstone.contracts.types import Tile
from capstone.models.base import InferenceResult
from capstone.scorers.edge import S2EdgeScorer


class MockHeavyModel:
    """Deterministic mock heavy model for testing and synthetic pipelines."""

    def __init__(
        self,
        valuable_tile_ids: set[str] | None = None,
        fn: Callable[[Tile], InferenceResult] | None = None,
        edge_threshold: float = 0.02,
        name: str = "mock_heavy",
    ) -> None:
        self.valuable_tile_ids = valuable_tile_ids
        self.fn = fn
        self.edge_threshold = edge_threshold
        self.name = name
        self._edge_scorer = S2EdgeScorer(mode="density", threshold=edge_threshold, strict=False)

    def infer(self, tile: Tile) -> InferenceResult:
        """Return deterministic mock inference result for a tile."""
        if self.fn is not None:
            return self.fn(tile)

        if self.valuable_tile_ids is not None:
            is_val = tile.tile_id in self.valuable_tile_ids
            return InferenceResult(
                label="valuable" if is_val else "not_valuable",
                confidence=0.95 if is_val else 0.90,
                is_valuable=is_val,
            )

        # Default heuristic on synthetic tiles: edge density above threshold
        density = self._edge_scorer.score(tile)
        is_val = density >= self.edge_threshold
        conf = float(min(1.0, max(0.5, 0.5 + density)))
        return InferenceResult(
            label="valuable" if is_val else "not_valuable",
            confidence=conf,
            is_valuable=is_val,
        )
