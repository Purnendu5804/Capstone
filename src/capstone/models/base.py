"""Base protocol and result contract for heavy onboard ML models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from capstone.contracts.types import Tile


@dataclass(frozen=True)
class InferenceResult:
    """Output of a heavy model inference on a single tile."""

    label: str
    confidence: float
    is_valuable: bool

    def __post_init__(self) -> None:
        if not isinstance(self.label, str) or not self.label.strip():
            raise ValueError(f"label must be a non-empty string, got {self.label!r}")
        if not isinstance(self.confidence, (int, float)) or not (0.0 <= self.confidence <= 1.0):
            raise ValueError(f"confidence must be in [0.0, 1.0], got {self.confidence!r}")
        if not isinstance(self.is_valuable, bool):
            raise TypeError(f"is_valuable must be a bool, got {type(self.is_valuable).__name__}")


@runtime_checkable
class HeavyModel(Protocol):
    """Protocol for heavy onboard ML models."""

    name: str

    def infer(self, tile: Tile) -> InferenceResult:
        """Run heavy inference on a tile and return an InferenceResult."""
        ...
