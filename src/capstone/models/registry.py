"""Registry and factory utilities for heavy models."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from capstone.models.base import HeavyModel
from capstone.models.eurosat import EuroSATHeavyModel
from capstone.models.mock import MockHeavyModel
from capstone.models.reference_model import ReferenceLookupModel

HeavyModelFactory = Callable[..., HeavyModel]

_CANONICAL_MODELS: dict[str, HeavyModelFactory] = {
    "reference_lookup": ReferenceLookupModel,
    "mock_heavy": MockHeavyModel,
    "eurosat": EuroSATHeavyModel,
}


def register_model(name: str, factory: HeavyModelFactory) -> None:
    """Register a custom heavy model factory under a canonical name."""
    clean_name = name.strip().lower()
    if not clean_name:
        raise ValueError("Model name cannot be empty")
    _CANONICAL_MODELS[clean_name] = factory


def build_model(name: str, **kwargs: Any) -> HeavyModel:
    """Instantiate a heavy model by registered name."""
    clean_name = name.strip().lower()
    if clean_name not in _CANONICAL_MODELS:
        available = sorted(_CANONICAL_MODELS.keys())
        raise KeyError(f"Unknown heavy model: {name!r}. Available models: {available}")
    return _CANONICAL_MODELS[clean_name](**kwargs)


def list_models() -> list[str]:
    """Return a sorted list of canonical registered heavy model names."""
    return sorted(_CANONICAL_MODELS.keys())
