"""Reference lookup heavy model that replays precomputed labels from ReferenceTable."""

from __future__ import annotations

from capstone.contracts.types import Tile
from capstone.models.base import InferenceResult
from capstone.reference import ReferenceTable


class ReferenceLookupModel:
    """HeavyModel implementation that returns precomputed rows from ReferenceTable."""

    def __init__(self, reference: ReferenceTable, name: str = "reference_lookup") -> None:
        self.reference = reference
        self.name = name

    def infer(self, tile: Tile) -> InferenceResult:
        """Return precomputed InferenceResult from the reference table."""
        entry = self.reference.lookup(tile.tile_id)
        is_valuable = bool(entry.is_valuable)
        label = (
            entry.label
            if entry.label is not None
            else ("valuable" if is_valuable else "not_valuable")
        )
        confidence = (
            float(entry.confidence)
            if entry.confidence is not None
            else (1.0 if is_valuable else 0.0)
        )
        return InferenceResult(
            label=label,
            confidence=confidence,
            is_valuable=is_valuable,
        )
