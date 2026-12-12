"""Public contracts for Raney-nickel catalyst aging schedule and gradient stepping."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..bed_reducer.contracts import ShardGradientPacket


@dataclass(frozen=True)
class StepScheduleConfig:
    """Learning-rate decay, global gradient clipping, and L2 regularization parameters."""

    base_lr: float = 0.04
    min_lr: float = 0.002
    age_decay_rate: float = 0.25
    age_reference_h: float = 240.0
    max_grad_norm: float = 1.5
    l2_weight_decay: float = 1e-4

    def __post_init__(self) -> None:
        if self.base_lr <= 0.0:
            raise ValueError("base_lr must be positive")
        if self.max_grad_norm <= 0.0:
            raise ValueError("max_grad_norm must be positive")
        if self.age_reference_h <= 0.0:
            raise ValueError("age_reference_h must be positive")


@dataclass
class AccumulationBuffer:
    """Version-bound microbatch accumulator holding raw unclipped shard packets."""

    reactor_no: str
    version_id: str
    packets: list[ShardGradientPacket] = field(default_factory=list)
    invalidated: bool = False

    @property
    def packet_count(self) -> int:
        return len(self.packets)

    @property
    def valid_sample_count(self) -> int:
        return sum(p.valid_count for p in self.packets if p.weight_factor > 0.0)


@dataclass(frozen=True)
class StepOutcome:
    """Result of committing an accumulated hydrogenation microbatch step."""

    batch_key: str
    reactor_no: str
    version_id: str
    checkpoint_revision: int
    valid_samples: int
    effective_lr: float
    raw_grad_norm: float
    clipped_grad_norm: float
    was_clipped: bool
    weights: tuple[float, float, float, float]
    bias: float
    mean_loss: float
    grad_digest: str
    replayed: bool = False

    def to_dict(self) -> dict[str, object]:
        return {
            "batch_key": self.batch_key,
            "reactor_no": self.reactor_no,
            "version_id": self.version_id,
            "checkpoint_revision": self.checkpoint_revision,
            "valid_samples": self.valid_samples,
            "effective_lr": self.effective_lr,
            "raw_grad_norm": self.raw_grad_norm,
            "clipped_grad_norm": self.clipped_grad_norm,
            "was_clipped": self.was_clipped,
            "weights": list(self.weights),
            "bias": self.bias,
            "mean_loss": self.mean_loss,
            "grad_digest": self.grad_digest,
            "replayed": self.replayed,
        }
