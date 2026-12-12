"""Public data contracts and errors for hydrogenation process persistence."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


class OptimisticLockError(RuntimeError):
    """Raised when a checkpoint write loses an optimistic revision race."""


class VersionMismatchError(ValueError):
    """Raised when an operation references an inactive or rolled-back process version."""


@dataclass(frozen=True)
class ProcessVersion:
    """Registered hydrogenation control rule version."""

    version_id: str
    status: str
    target_sugar_ppm: float
    max_grad_norm: float
    base_lr: float
    notes: str = ""
    created_at_s: int = 0

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class CheckpointRecord:
    """Persisted weight checkpoint for a reactor tower and process version."""

    reactor_no: str
    version_id: str
    revision: int
    weights: tuple[float, float, float, float]
    bias: float
    sample_count: int
    grad_digest: str
    updated_at_s: int

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["weights"] = list(self.weights)
        return data


@dataclass(frozen=True)
class BatchCommitReceipt:
    """Idempotent commit receipt for a processed hydrogenation batch."""

    batch_key: str
    reactor_no: str
    version_id: str
    checkpoint_revision: int
    valid_samples: int
    grad_digest: str
    replayed: bool = False
    committed_at_s: int = 0

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class QuarantineEntry:
    """Isolated poisoned catalyst bed shard persisted for audit."""

    shard_id: str
    reactor_no: str
    bed_zone: str
    version_id: str
    mean_sugar_ppm: float
    reason: str
    weight_factor: float = 0.0
    recorded_at_s: int = 0

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class RetractionEntry:
    """Idempotent late HPLC assay retraction ledger entry."""

    retraction_id: str
    sample_id: str
    syrup_lot: str
    version_id: str
    delta_weights: tuple[float, float, float, float]
    delta_bias: float
    reason: str
    applied_at_s: int = 0
    metadata: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["delta_weights"] = list(self.delta_weights)
        return data
