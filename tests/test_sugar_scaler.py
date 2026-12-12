"""Unit tests for sugar_scaler cancellation-safe moments, zero-variance guard, and sentinel isolation."""

from __future__ import annotations

import math
import unittest

from xylitol_hydro.reactor_log import VersionMismatchError
from xylitol_hydro.sugar_scaler import SugarScalerService
from xylitol_hydro.syrup_ingester import SyrupIngesterService, SyrupSample


def _make_sample(
    sid: str,
    h2: float = 4.0,
    brix: float = 54.0,
    temp: float = 128.0,
    ph: float = 6.5,
    sugar: float = 580.0,
    valve_open: bool = True,
    titrator_code: str = "OK",
) -> SyrupSample:
    return SyrupSample(
        sample_id=sid,
        syrup_lot="LOT-SC-01",
        reactor_no="HT-01",
        bed_zone="TOP",
        sampled_at_s=1700000000,
        h2_mpa=h2,
        brix_pct=brix,
        bed_temp_c=temp,
        feed_ph=ph,
        raney_age_h=200.0,
        reducing_sugar_ppm=sugar,
        valve_open=valve_open,
        titrator_code=titrator_code,
    )


class TestSugarScaler(unittest.TestCase):
    def setUp(self) -> None:
        self.ingester = SyrupIngesterService()
        self.scaler = SugarScalerService()

    def test_large_offset_variance_avoids_catastrophic_cancellation(self) -> None:
        base = 10_000_000.0
        offsets = [0.001, 0.002, 0.003, 0.004, 0.005]
        samples = [
            _make_sample(f"S-{i}", h2=base + off, brix=54.0 + i * 0.2, sugar=500.0 + i * 10.0)
            for i, off in enumerate(offsets)
        ]
        profile = self.scaler.fit_profile(samples, "hydro-v1")
        h2_moment = profile.feature_moments[0]
        expected_std = math.sqrt(sum((o - 0.003) ** 2 for o in offsets) / len(offsets))
        self.assertFalse(h2_moment.is_constant)
        self.assertAlmostEqual(h2_moment.std, expected_std, places=12)

    def test_zero_variance_constant_feature_safe_guard(self) -> None:
        samples = [
            _make_sample(f"S-{i}", h2=4.2, brix=55.0, temp=125.0 + i, ph=6.5, sugar=500.0 + i * 12.0)
            for i in range(6)
        ]
        profile = self.scaler.fit_profile(samples, "hydro-v1")
        self.assertTrue(profile.feature_moments[0].is_constant)
        self.assertTrue(profile.feature_moments[1].is_constant)
        self.assertEqual(profile.feature_moments[0].std, 1.0)

        shards, _ = self.ingester.ingest_window(samples, microbatch_size=6)
        scaled = self.scaler.transform_shard(shards[0], profile)
        for row in scaled.rows:
            self.assertEqual(row.features[0], 0.0)
            self.assertEqual(row.features[1], 0.0)
            self.assertTrue(all(math.isfinite(v) for v in row.features))

    def test_titration_sentinels_nan_inf_isolated_from_moments_and_rows(self) -> None:
        clean = [
            _make_sample("C-1", h2=3.8, brix=52.0, temp=124.0, ph=6.2, sugar=510.0),
            _make_sample("C-2", h2=4.2, brix=56.0, temp=130.0, ph=6.8, sugar=610.0),
        ]
        dirty = clean + [
            _make_sample("F-1", sugar=-999.0),
            _make_sample("F-2", h2=float("nan")),
            _make_sample("F-3", brix=float("inf")),
            _make_sample("F-4", sugar=999999.0),
            _make_sample("F-5", titrator_code="FAULT_DRIFT", sugar=980.0),
        ]
        profile_clean = self.scaler.fit_profile(clean, "hydro-v1")
        profile_dirty = self.scaler.fit_profile(dirty, "hydro-v1")

        self.assertEqual(profile_dirty.valid_sample_count, 2)
        self.assertEqual(profile_dirty.quarantined_fault_count, 5)
        self.assertEqual(profile_dirty.target_mean_str, profile_clean.target_mean_str)
        self.assertEqual(profile_dirty.target_std_str, profile_clean.target_std_str)

        shards, _ = self.ingester.ingest_window(dirty, microbatch_size=10)
        scaled = self.scaler.transform_shard(shards[0], profile_dirty)
        self.assertEqual(scaled.valid_count, 2)
        self.assertEqual(scaled.fault_count, 5)
        for row in scaled.rows:
            if row.sample_id.startswith("F-"):
                self.assertEqual(row.mask, 0.0)
                self.assertEqual(row.features, (0.0, 0.0, 0.0, 0.0))
                self.assertEqual(row.target, 0.0)

    def test_closed_valve_slots_have_zero_contribution(self) -> None:
        samples = [
            _make_sample("S-1", h2=3.9, sugar=520.0),
            _make_sample("S-2", h2=4.3, sugar=600.0),
        ]
        profile = self.scaler.fit_profile(samples, "hydro-v1")
        padded = self.ingester.build_padded_shard(samples, extra_closed_slots=3, sentinel_sugar_ppm=8800.0)
        scaled = self.scaler.transform_shard(padded, profile)
        self.assertEqual(scaled.valid_count, 2)
        self.assertEqual(scaled.masked_count, 3)
        self.assertEqual(scaled.fault_count, 0)
        for row in scaled.rows[2:]:
            self.assertEqual(row.mask, 0.0)
            self.assertEqual(row.features, (0.0, 0.0, 0.0, 0.0))
            self.assertEqual(row.target, 0.0)

    def test_profile_invariant_to_input_sample_order(self) -> None:
        samples = [
            _make_sample(f"S-{i:02d}", h2=3.6 + 0.17 * i, brix=50.5 + 0.43 * i, temp=121.0 + i, ph=6.0 + 0.09 * i, sugar=490.0 + 23.0 * i)
            for i in range(12)
        ]
        p_fwd = self.scaler.fit_profile(samples, "hydro-v1")
        p_rev = self.scaler.fit_profile(list(reversed(samples)), "hydro-v1")
        self.assertEqual(p_fwd.feature_moments, p_rev.feature_moments)
        self.assertEqual(p_fwd.target_mean_str, p_rev.target_mean_str)
        self.assertEqual(p_fwd.target_std_str, p_rev.target_std_str)

    def test_version_mismatch_rejected_during_transform(self) -> None:
        samples = [_make_sample("S-1"), _make_sample("S-2", h2=4.5, sugar=640.0)]
        profile = self.scaler.fit_profile(samples, "hydro-v1")
        shards, _ = self.ingester.ingest_window(samples, microbatch_size=4)
        with self.assertRaises(VersionMismatchError):
            self.scaler.transform_shard(shards[0], profile, expected_version_id="hydro-v2")

    def test_negative_sugar_or_age_isolated_as_fault(self) -> None:
        samples = [
            _make_sample("S-1", sugar=520.0),
            _make_sample("S-2", sugar=620.0),
            _make_sample("BAD-NEG", sugar=-15.0),
        ]
        profile = self.scaler.fit_profile(samples, "hydro-v1")
        self.assertEqual(profile.valid_sample_count, 2)
        self.assertEqual(profile.quarantined_fault_count, 1)


if __name__ == "__main__":
    unittest.main()
