"""Core module containing base classes and type definitions."""

from xeries.core.base import BaseExplainer, BasePartitioner
from xeries.core.types import (
    ArrayLike,
    FeatureImportanceResult,
    GroupLabels,
    InteractionValuesResult,
    ModelProtocol,
)

__all__ = [
    "ArrayLike",
    "BaseExplainer",
    "BasePartitioner",
    "FeatureImportanceResult",
    "GroupLabels",
    "InteractionValuesResult",
    "ModelProtocol",
]
