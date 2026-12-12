"""Public facade for syrup intake, reaction window slicing, and microbatch packing."""

from __future__ import annotations

from typing import Sequence

from .contracts import IntakeSummary, MicroBatchShard, ReactionWindow, SyrupSample
from .tower_packer import (
    filter_and_deduplicate,
    make_closed_valve_slot,
    pack_shards,
    summarize_intake,
)


class SyrupIngesterService:
    """Ingests fixed-bed hydrogenation syrup samples into masked microbatch shards."""

    def ingest_window(
        self,
        samples: Sequence[SyrupSample],
        window: ReactionWindow | None = None,
        microbatch_size: int = 8,
        shard_by_bed: bool = False,
        pad_to_multiple: bool = False,
        pad_sentinel_sugar_ppm: float = 0.0,
    ) -> tuple[list[MicroBatchShard], IntakeSummary]:
        window_id = window.window_id if window is not None else "unbounded"
        filtered, dropped_window, deduplicated = filter_and_deduplicate(samples, window)
        shards = pack_shards(
            samples=filtered,
            microbatch_size=microbatch_size,
            window_id=window_id,
            shard_by_bed=shard_by_bed,
            pad_to_multiple=pad_to_multiple,
            pad_sentinel_sugar_ppm=pad_sentinel_sugar_ppm,
        )
        summary = summarize_intake(
            window_id=window_id,
            received_count=len(samples),
            in_window_count=len(filtered),
            dropped_out_of_window=dropped_window,
            deduplicated_count=deduplicated,
            shards=shards,
        )
        return shards, summary

    def slice_adjacent_windows(
        self,
        samples: Sequence[SyrupSample],
        windows: Sequence[ReactionWindow],
        microbatch_size: int = 8,
    ) -> dict[str, tuple[list[MicroBatchShard], IntakeSummary]]:
        """Partition samples cleanly across adjacent half-open shift windows."""
        partitioned: dict[str, tuple[list[MicroBatchShard], IntakeSummary]] = {}
        for window in windows:
            partitioned[window.window_id] = self.ingest_window(
                samples=samples,
                window=window,
                microbatch_size=microbatch_size,
                shard_by_bed=False,
                pad_to_multiple=False,
            )
        return partitioned

    def build_padded_shard(
        self,
        samples: Sequence[SyrupSample],
        extra_closed_slots: int,
        window_id: str = "padded",
        sentinel_sugar_ppm: float = 8500.0,
    ) -> MicroBatchShard:
        """Append explicit closed-valve slots carrying noisy readings to test mask isolation."""
        base_samples = list(samples)
        if not base_samples:
            raise ValueError("Cannot build padded shard from empty sample sequence")
        reactor_no = base_samples[0].reactor_no
        bed_zone = base_samples[0].bed_zone
        ref_ts = base_samples[-1].sampled_at_s
        for idx in range(extra_closed_slots):
            base_samples.append(
                make_closed_valve_slot(
                    reactor_no=reactor_no,
                    bed_zone=bed_zone,
                    slot_index=idx,
                    timestamp_s=ref_ts,
                    sentinel_sugar_ppm=sentinel_sugar_ppm,
                )
            )
        shards = pack_shards(
            samples=base_samples,
            microbatch_size=len(base_samples),
            window_id=window_id,
            shard_by_bed=False,
            pad_to_multiple=False,
        )
        return shards[0]
