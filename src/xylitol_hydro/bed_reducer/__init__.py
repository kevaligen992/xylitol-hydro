"""Deterministic cross-bed-shard and microbatch gradient reduction."""

from .contracts import BedWeightVector, ReducedGradient, ShardGradientPacket
from .service import BedReducerService

__all__ = [
    "BedReducerService",
    "BedWeightVector",
    "ReducedGradient",
    "ShardGradientPacket",
]
