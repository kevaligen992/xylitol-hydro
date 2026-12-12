"""Unit tests for syrup_ingester window boundaries, deduplication, and closed-valve packing."""

from __future__ import annotations

import unittest

from xylitol_hydro.syrup_ingester import ReactionWindow, SyrupIngesterService, SyrupSample


def _sample(
    sample_id: str,
    sampled_at_s: int,
    bed_zone: str = "TOP",
    reactor_no: str = "HT-01",
    sugar_ppm: float = 540.0,
    valve_open: bool = True,
) -> SyrupSample:
    return SyrupSample(
        sample_id=sample_id,
        syrup_lot="LOT-2026-01",
        reactor_no=reactor_no,
        bed_zone=bed_zone,
        sampled_at_s=sampled_at_s,
        h2_mpa=4.1,
        brix_pct=54.0,
        bed_temp_c=128.0,
        feed_ph=6.4,
        raney_age_h=120.0,
        reducing_sugar_ppm=sugar_ppm,
        valve_open=valve_open,
    )


class TestSyrupIngester(unittest.TestCase):
    def setUp(self) -> None:
        self.svc = SyrupIngesterService()

    def test_half_open_window_boundary_no_double_count(self) -> None:
        samples = [
            _sample("S-099", 999),
            _sample("S-100", 1000),
            _sample("S-150", 1500),
            _sample("S-200", 2000),
            _sample("S-250", 2500),
            _sample("S-300", 3000),
        ]
        w1 = ReactionWindow(window_id="shift-A", start_s=1000, end_s=2000)
        w2 = ReactionWindow(window_id="shift-B", start_s=2000, end_s=3000)
        res = self.svc.slice_adjacent_windows(samples, [w1, w2], microbatch_size=10)

        ids_w1 = [s.sample_id for sh in res["shift-A"][0] for s in sh.samples]
        ids_w2 = [s.sample_id for sh in res["shift-B"][0] for s in sh.samples]
        self.assertEqual(ids_w1, ["S-100", "S-150"])
        self.assertEqual(ids_w2, ["S-200", "S-250"])
        self.assertEqual(set(ids_w1) & set(ids_w2), set())

    def test_window_rejects_invalid_bounds(self) -> None:
        with self.assertRaises(ValueError):
            ReactionWindow(window_id="bad", start_s=2000, end_s=2000)
        with self.assertRaises(ValueError):
            ReactionWindow(window_id="bad2", start_s=2100, end_s=2000)

    def test_canonical_deduplication_and_sorting(self) -> None:
        samples = [
            _sample("S-03", 1030),
            _sample("S-01", 1010),
            _sample("S-01", 1010),
            _sample("S-02", 1020),
        ]
        shards, summary = self.svc.ingest_window(samples, microbatch_size=10)
        self.assertEqual(summary.deduplicated_count, 1)
        self.assertEqual(summary.in_window_count, 3)
        self.assertEqual([s.sample_id for s in shards[0].samples], ["S-01", "S-02", "S-03"])

    def test_closed_valve_padding_masks_zero(self) -> None:
        samples = [_sample(f"S-{i:02d}", 1000 + i * 10) for i in range(5)]
        shards, summary = self.svc.ingest_window(
            samples,
            microbatch_size=4,
            pad_to_multiple=True,
            pad_sentinel_sugar_ppm=7777.0,
        )
        self.assertEqual(len(shards), 2)
        self.assertEqual(shards[0].valve_mask, (1.0, 1.0, 1.0, 1.0))
        self.assertEqual(shards[1].valve_mask, (1.0, 0.0, 0.0, 0.0))
        self.assertEqual(summary.active_slot_count, 5)
        self.assertEqual(summary.padded_slot_count, 3)

    def test_bed_zone_sharding_separates_catalyst_zones(self) -> None:
        samples = [
            _sample("S-1", 1001, bed_zone="TOP"),
            _sample("S-2", 1002, bed_zone="MID"),
            _sample("S-3", 1003, bed_zone="BOT"),
            _sample("S-4", 1004, bed_zone="TOP"),
        ]
        shards, summary = self.svc.ingest_window(samples, microbatch_size=4, shard_by_bed=True)
        zones = [sh.bed_zone for sh in shards]
        self.assertEqual(zones, ["BOT", "MID", "TOP"])
        self.assertEqual(summary.shard_count, 3)

    def test_shard_digest_invariant_to_closed_valve_padding(self) -> None:
        samples = [_sample("S-A", 1010), _sample("S-B", 1020)]
        unpadded, _ = self.svc.ingest_window(samples, microbatch_size=4, pad_to_multiple=False)
        padded, _ = self.svc.ingest_window(samples, microbatch_size=4, pad_to_multiple=True, pad_sentinel_sugar_ppm=9500.0)
        self.assertEqual(unpadded[0].digest, padded[0].digest)

    def test_build_padded_shard_appends_zero_mask_slots(self) -> None:
        samples = [_sample("S-1", 1000), _sample("S-2", 1020)]
        shard = self.svc.build_padded_shard(samples, extra_closed_slots=3, sentinel_sugar_ppm=9999.0)
        self.assertEqual(shard.active_slots, 2)
        self.assertEqual(shard.padded_slots, 3)
        self.assertEqual(shard.valve_mask, (1.0, 1.0, 0.0, 0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
