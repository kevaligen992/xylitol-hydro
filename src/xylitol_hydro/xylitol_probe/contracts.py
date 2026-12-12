"""Public contracts for reconciliation audit, 5-mode replay, and throughput benchmark."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class EquivalenceModeResult:
    """Recorded numerical outcome for one execution mode in equivalence replay."""

    mode_name: str
    valid_samples: int
    shard_count: int
    grad_digest: str
    weights: tuple[float, float, float, float]
    bias: float
    max_abs_diff_vs_ref: float

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["weights"] = list(self.weights)
        return data


@dataclass(frozen=True)
class EquivalenceAuditReport:
    """5-mode batch-invariance and version-rollback dirty-batch isolation report."""

    reference_mode: str
    tolerance: float
    all_modes_equivalent: bool
    max_abs_diff: float
    version_swap_isolated: bool
    modes: tuple[EquivalenceModeResult, ...]

    def to_dict(self) -> dict[str, object]:
        return {
            "reference_mode": self.reference_mode,
            "tolerance": self.tolerance,
            "all_modes_equivalent": self.all_modes_equivalent,
            "max_abs_diff": self.max_abs_diff,
            "version_swap_isolated": self.version_swap_isolated,
            "modes": [m.to_dict() for m in self.modes],
        }


@dataclass(frozen=True)
class ReconcileReport:
    """Before/after reducing-sugar batch reconciliation digest."""

    batch_key: str
    reactor_no: str
    active_version: str
    checkpoint_revision: int
    received_samples: int
    valid_samples: int
    fault_isolated_samples: int
    quarantined_shards: int
    batch_drift_ppm: float
    drift_status: str
    loss_before: float
    loss_after: float
    reconcile_digest: str
    weights: tuple[float, float, float, float]
    bias: float

    def to_dict(self) -> dict[str, object]:
        data = asdict(self)
        data["weights"] = list(self.weights)
        return data


@dataclass(frozen=True)
class BenchMetrics:
    """Streaming O(N) throughput, latency, and peak memory metrics."""

    items: int
    batch_size: int
    elapsed_ms: float
    throughput_items_per_sec: float
    p95_latency_ms: float
    peak_memory_kb: float
    final_grad_digest: str

    def to_dict(self) -> dict[str, object]:
        return asdict(self)
