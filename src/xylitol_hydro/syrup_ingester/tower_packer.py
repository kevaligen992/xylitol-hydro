"""Internal window slicing, canonical deduplication, and closed-valve packing kernel."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from typing import Sequence

from .contracts import IntakeSummary, MicroBatchShard, ReactionWindow, SyrupSample


def make_closed_valve_slot(
    reactor_no: str,
    bed_zone: str,
    slot_index: int,
    timestamp_s: int,
    sentinel_sugar_ppm: float = 0.0,
) -> SyrupSample:
    """Construct a closed-valve padding record whose mask is strictly zero."""
    return SyrupSample(
        sample_id=f"__PAD__:{reactor_no}:{bed_zone}:{slot_index:04d}",
        syrup_lot="CLOSED_VALVE",
        reactor_no=reactor_no,
        bed_zone=bed_zone,
        sampled_at_s=timestamp_s,
        h2_mpa=0.0,
        brix_pct=0.0,
        bed_temp_c=0.0,
        feed_ph=0.0,
        raney_age_h=0.0,
        reducing_sugar_ppm=sentinel_sugar_ppm,
        valve_open=False,
        titrator_code="CLOSED_VALVE",
    )


def filter_and_deduplicate(
    samples: Sequence[SyrupSample],
    window: ReactionWindow | None,
) -> tuple[list[SyrupSample], int, int]:
    """Apply strict half-open window filter [start_s, end_s) and deterministic sample_id dedup."""
    dropped_window = 0
    deduplicated = 0
    seen: dict[str, SyrupSample] = {}
    for sample in samples:
        if window is not None and not window.contains(sample.sampled_at_s):
            dropped_window += 1
            continue
        if sample.sample_id in seen:
            deduplicated += 1
            continue
        seen[sample.sample_id] = sample
    ordered = sorted(seen.values(), key=lambda item: (item.sample_id, item.sampled_at_s))
    return ordered, dropped_window, deduplicated


def compute_shard_digest(samples: Sequence[SyrupSample], masks: Sequence[float]) -> str:
    """Deterministic SHA-256 fingerprint over active sample keys and masks."""
    hasher = hashlib.sha256()
    for sample, mask in zip(samples, masks):
        if mask <= 0.0:
            continue
        hasher.update(
            f"{sample.sample_id}|{sample.reactor_no}|{sample.bed_zone}|{sample.sampled_at_s}|"
            f"{sample.reducing_sugar_ppm:.6f}\n".encode("utf-8")
        )
    return hasher.hexdigest()[:16]


def pack_shards(
    samples: Sequence[SyrupSample],
    microbatch_size: int,
    window_id: str,
    shard_by_bed: bool = False,
    pad_to_multiple: bool = False,
    pad_sentinel_sugar_ppm: float = 0.0,
) -> list[MicroBatchShard]:
    """Split samples into microbatches with optional bed-zone sharding and closed-valve padding."""
    if microbatch_size <= 0:
        raise ValueError("microbatch_size must be positive")
    if not samples:
        return []

    grouped: dict[tuple[str, str], list[SyrupSample]] = defaultdict(list)
    if shard_by_bed:
        for sample in samples:
            grouped[(sample.reactor_no, sample.bed_zone)].append(sample)
    else:
        primary_reactor = samples[0].reactor_no
        grouped[(primary_reactor, "ALL")].extend(samples)

    shards: list[MicroBatchShard] = []
    for (reactor_no, bed_zone) in sorted(grouped.keys()):
        bucket = grouped[(reactor_no, bed_zone)]
        chunk_idx = 0
        for offset in range(0, len(bucket), microbatch_size):
            chunk = list(bucket[offset : offset + microbatch_size])
            if pad_to_multiple and len(chunk) < microbatch_size:
                pad_needed = microbatch_size - len(chunk)
                ref_ts = chunk[-1].sampled_at_s
                for idx in range(pad_needed):
                    chunk.append(
                        make_closed_valve_slot(
                            reactor_no=reactor_no,
                            bed_zone=bed_zone,
                            slot_index=chunk_idx * microbatch_size + idx,
                            timestamp_s=ref_ts,
                            sentinel_sugar_ppm=pad_sentinel_sugar_ppm,
                        )
                    )
            masks = tuple(1.0 if s.valve_open else 0.0 for s in chunk)
            shard_id = f"{window_id}:{reactor_no}:{bed_zone}:mb{chunk_idx:03d}"
            digest = compute_shard_digest(chunk, masks)
            shards.append(
                MicroBatchShard(
                    shard_id=shard_id,
                    reactor_no=reactor_no,
                    bed_zone=bed_zone,
                    window_id=window_id,
                    samples=tuple(chunk),
                    valve_mask=masks,
                    digest=digest,
                )
            )
            chunk_idx += 1
    return shards


def summarize_intake(
    window_id: str,
    received_count: int,
    in_window_count: int,
    dropped_out_of_window: int,
    deduplicated_count: int,
    shards: Sequence[MicroBatchShard],
) -> IntakeSummary:
    return IntakeSummary(
        window_id=window_id,
        received_count=received_count,
        in_window_count=in_window_count,
        dropped_out_of_window=dropped_out_of_window,
        deduplicated_count=deduplicated_count,
        active_slot_count=sum(s.active_slots for s in shards),
        padded_slot_count=sum(s.padded_slots for s in shards),
        shard_count=len(shards),
    )
