"""Public service facade for deterministic cross-bed gradient reduction."""

from __future__ import annotations

from typing import Sequence

from ..sugar_scaler.contracts import BrixScaleProfile, ScaledShard
from ..sugar_scaler.service import SugarScalerService
from ..syrup_ingester.contracts import MicroBatchShard
from .catalyst_fold import compute_row_gradient_exact, compute_shard_packet, fold_gradient_packets
from .contracts import BedWeightVector, ReducedGradient, ShardGradientPacket


class BedReducerService:
    """Computes and folds exact gradients across catalyst bed shards and microbatches."""

    def __init__(self, scaler: SugarScalerService | None = None) -> None:
        self._scaler = scaler or SugarScalerService()

    def evaluate_shard(
        self,
        shard: ScaledShard,
        params: BedWeightVector,
        weight_factor: float = 1.0,
    ) -> ShardGradientPacket:
        return compute_shard_packet(shard=shard, params=params, weight_factor=weight_factor)

    def evaluate_raw_shards(
        self,
        shards: Sequence[MicroBatchShard],
        profile: BrixScaleProfile,
        params: BedWeightVector,
    ) -> list[ShardGradientPacket]:
        scaled = self._scaler.transform_shards(
            shards=shards,
            profile=profile,
            expected_version_id=profile.version_id,
        )
        return [self.evaluate_shard(shard=s, params=params) for s in scaled]

    def reduce_packets(
        self,
        packets: Sequence[ShardGradientPacket],
        version_id: str,
    ) -> ReducedGradient:
        return fold_gradient_packets(packets=packets, version_id=version_id)

    def reduce_shards(
        self,
        scaled_shards: Sequence[ScaledShard],
        params: BedWeightVector,
        version_id: str,
        shard_weights: dict[str, float] | None = None,
    ) -> tuple[ReducedGradient, list[ShardGradientPacket]]:
        weights_map = shard_weights or {}
        packets = [
            compute_shard_packet(
                shard=shard,
                params=params,
                weight_factor=weights_map.get(shard.shard_id, 1.0),
            )
            for shard in scaled_shards
        ]
        reduced = fold_gradient_packets(packets=packets, version_id=version_id)
        return reduced, packets

    def single_row_delta(
        self,
        shard: ScaledShard,
        sample_id: str,
        params: BedWeightVector,
    ) -> tuple[tuple[float, float, float, float], float]:
        """Compute exact gradient contribution of one named sample for late assay retraction."""
        for row in shard.rows:
            if row.sample_id == sample_id:
                gw, gb, _ = compute_row_gradient_exact(row=row, params=params)
                return (float(gw[0]), float(gw[1]), float(gw[2]), float(gw[3])), float(gb)
        return (0.0, 0.0, 0.0, 0.0), 0.0
