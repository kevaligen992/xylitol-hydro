"""Public contracts for cross-bed catalyst gradient reduction."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BedWeightVector:
    """Linear residual reducing-sugar model parameters for a hydrogenation tower."""

    weights: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 0.0)
    bias: float = 0.0

    def to_dict(self) -> dict[str, object]:
        return {
            "weights": list(self.weights),
            "bias": self.bias,
        }


@dataclass(frozen=True)
class ShardGradientPacket:
    """Exact gradient sum packet produced for a single catalyst bed microbatch shard."""

    shard_id: str
    reactor_no: str
    bed_zone: str
    version_id: str
    valid_count: int
    masked_count: int
    grad_w_sum: tuple[str, str, str, str]
    grad_b_sum: str
    loss_sum: str
    mean_sugar_ppm: float
    mean_raney_age_h: float
    sample_ids: tuple[str, ...]
    weight_factor: float = 1.0


@dataclass(frozen=True)
class ReducedGradient:
    """Batch-invariant reduced gradient across shards and microbatches."""

    version_id: str
    valid_count: int
    masked_count: int
    shard_count: int
    grad_w_sum: tuple[str, str, str, str]
    grad_b_sum: str
    loss_sum: str
    mean_grad_w: tuple[float, float, float, float]
    mean_grad_b: float
    mean_loss: float
    mean_sugar_ppm: float
    mean_raney_age_h: float
    grad_l2_norm: float
    digest: str

    def to_dict(self) -> dict[str, object]:
        return {
            "version_id": self.version_id,
            "valid_count": self.valid_count,
            "masked_count": self.masked_count,
            "shard_count": self.shard_count,
            "mean_grad_w": list(self.mean_grad_w),
            "mean_grad_b": self.mean_grad_b,
            "mean_loss": self.mean_loss,
            "mean_sugar_ppm": self.mean_sugar_ppm,
            "mean_raney_age_h": self.mean_raney_age_h,
            "grad_l2_norm": self.grad_l2_norm,
            "digest": self.digest,
        }
