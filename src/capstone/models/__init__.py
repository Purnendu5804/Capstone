"""Heavy ML model interfaces, registry, and built-in implementations."""

from capstone.models.base import HeavyModel, InferenceResult
from capstone.models.eurosat import EuroSATHeavyModel
from capstone.models.mock import MockHeavyModel
from capstone.models.reference_model import ReferenceLookupModel
from capstone.models.registry import build_model, list_models, register_model

__all__ = [
    "EuroSATHeavyModel",
    "HeavyModel",
    "InferenceResult",
    "MockHeavyModel",
    "ReferenceLookupModel",
    "build_model",
    "list_models",
    "register_model",
]
