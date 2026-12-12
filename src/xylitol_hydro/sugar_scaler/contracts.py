"""Public contracts for hydrogenation syrup normalization and sentinel masking."""

from __future__ import annotations

from dataclasses import dataclass

FEATURE_NAMES: tuple[str, str, str, str] = ("h2_mpa", "brix_pct", "bed_temp_c", "feed_ph")


@dataclass(frozen=True)
class FeatureMoment:
    """Shift-invariant statistical moment for a single process feature."""

    name: str
    mean_str: str
    std_str: str
    is_constant: bool
    valid_count: int

    @property
    def mean(self) -> float:
        return float(self.mean_str)

    @property
    def std(self) -> float:
        return float(self.std_str)


@dataclass(frozen=True)
class BrixScaleProfile:
    """Version-bound normalization profile fitted over valid tower samples."""

    version_id: str
    feature_moments: tuple[FeatureMoment, FeatureMoment, FeatureMoment, FeatureMoment]
    target_mean_str: str
    target_std_str: str
    valid_sample_count: int
    quarantined_fault_count: int

    @property
    def target_mean(self) -> float:
        return float(self.target_mean_str)

    @property
    def target_std(self) -> float:
        return float(self.target_std_str)

    def to_dict(self) -> dict[str, object]:
        return {
            "version_id": self.version_id,
            "valid_sample_count": self.valid_sample_count,
            "quarantined_fault_count": self.quarantined_fault_count,
            "target_mean": self.target_mean,
            "target_std": self.target_std,
            "features": [
                {
                    "name": m.name,
                    "mean": m.mean,
                    "std": m.std,
                    "is_constant": m.is_constant,
                }
                for m in self.feature_moments
            ],
        }


@dataclass(frozen=True)
class ScaledSyrupRow:
    """Standardized sample row carrying high-precision strings and strict contribution mask."""

    sample_id: str
    syrup_lot: str
    reactor_no: str
    bed_zone: str
    raney_age_h: float
    raw_sugar_ppm: float
    features: tuple[float, float, float, float]
    features_exact: tuple[str, str, str, str]
    target: float
    target_exact: str
    mask: float
    fault_reason: str = ""


@dataclass(frozen=True)
class ScaledShard:
    """Normalized microbatch shard bound to a specific hydrogenation rule version."""

    shard_id: str
    reactor_no: str
    bed_zone: str
    version_id: str
    rows: tuple[ScaledSyrupRow, ...]
    valid_count: int
    masked_count: int
    fault_count: int
