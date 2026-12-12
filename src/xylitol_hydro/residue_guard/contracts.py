"""Public contracts for reducing-sugar drift gating, bed quarantine, and rollback."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class DriftPolicy:
    """Thresholds governing batch sugar drift and poisoned catalyst bed isolation."""

    alert_drift_ppm: float = 180.0
    block_drift_ppm: float = 420.0
    max_shard_sugar_ppm: float = 1450.0
    max_shard_grad_norm: float = 8.0
    degraded_weight_factor: float = 0.25


@dataclass(frozen=True)
class DriftVerdict:
    """Batch-to-batch reducing sugar drift evaluation."""

    status: str
    baseline_sugar_ppm: float
    current_sugar_ppm: float
    drift_ppm: float
    reason: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class ShardHealthDecision:
    """Health decision assigning quarantine or weight attenuation to a catalyst bed shard."""

    shard_id: str
    reactor_no: str
    bed_zone: str
    quarantined: bool
    weight_factor: float
    mean_sugar_ppm: float
    grad_norm: float
    reason: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


@dataclass(frozen=True)
class RetractionResult:
    """Outcome of applying an idempotent late HPLC assay retraction."""

    retraction_id: str
    sample_id: str
    syrup_lot: str
    version_id: str
    applied: bool
    already_retracted: bool
    checkpoint_revision: int
    weights: tuple[float, float, float, float]
    bias: float

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["weights"] = list(self.weights)
        return data


@dataclass(frozen=True)
class RollbackReport:
    """Summary of process version rollback and downstream accumulator invalidation."""

    previous_version_id: str
    active_version_id: str
    invalidated_buffers: int
    reason: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)
