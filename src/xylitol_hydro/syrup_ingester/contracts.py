"""Public data contracts for hydrogenation reactor syrup sampling and sharding."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SyrupSample:
    """Single hydrogenation tower mother-liquor sample."""

    sample_id: str
    syrup_lot: str
    reactor_no: str
    bed_zone: str
    sampled_at_s: int
    h2_mpa: float
    brix_pct: float
    bed_temp_c: float
    feed_ph: float
    raney_age_h: float
    reducing_sugar_ppm: float
    valve_open: bool = True
    titrator_code: str = "OK"

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> SyrupSample:
        return cls(
            sample_id=str(payload["sample_id"]),
            syrup_lot=str(payload["syrup_lot"]),
            reactor_no=str(payload["reactor_no"]),
            bed_zone=str(payload.get("bed_zone", "TOP")),
            sampled_at_s=int(payload["sampled_at_s"]),
            h2_mpa=float(payload["h2_mpa"]),
            brix_pct=float(payload["brix_pct"]),
            bed_temp_c=float(payload["bed_temp_c"]),
            feed_ph=float(payload["feed_ph"]),
            raney_age_h=float(payload["raney_age_h"]),
            reducing_sugar_ppm=float(payload["reducing_sugar_ppm"]),
            valve_open=bool(payload.get("valve_open", True)),
            titrator_code=str(payload.get("titrator_code", "OK")),
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "sample_id": self.sample_id,
            "syrup_lot": self.syrup_lot,
            "reactor_no": self.reactor_no,
            "bed_zone": self.bed_zone,
            "sampled_at_s": self.sampled_at_s,
            "h2_mpa": self.h2_mpa,
            "brix_pct": self.brix_pct,
            "bed_temp_c": self.bed_temp_c,
            "feed_ph": self.feed_ph,
            "raney_age_h": self.raney_age_h,
            "reducing_sugar_ppm": self.reducing_sugar_ppm,
            "valve_open": self.valve_open,
            "titrator_code": self.titrator_code,
        }


@dataclass(frozen=True)
class ReactionWindow:
    """Strict half-open hydrogenation shift window [start_s, end_s)."""

    window_id: str
    start_s: int
    end_s: int

    def __post_init__(self) -> None:
        if self.end_s <= self.start_s:
            raise ValueError(f"ReactionWindow end_s ({self.end_s}) must exceed start_s ({self.start_s})")

    def contains(self, sampled_at_s: int) -> bool:
        return self.start_s <= sampled_at_s < self.end_s


@dataclass(frozen=True)
class MicroBatchShard:
    """Packed microbatch shard carrying explicit closed-valve padding masks."""

    shard_id: str
    reactor_no: str
    bed_zone: str
    window_id: str
    samples: tuple[SyrupSample, ...]
    valve_mask: tuple[float, ...]
    digest: str

    @property
    def active_slots(self) -> int:
        return sum(1 for m in self.valve_mask if m > 0.0)

    @property
    def padded_slots(self) -> int:
        return len(self.valve_mask) - self.active_slots


@dataclass(frozen=True)
class IntakeSummary:
    """Summary metrics produced after window filtering and microbatch packing."""

    window_id: str
    received_count: int
    in_window_count: int
    dropped_out_of_window: int
    deduplicated_count: int
    active_slot_count: int
    padded_slot_count: int
    shard_count: int
