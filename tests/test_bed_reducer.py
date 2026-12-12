"""Unit tests for bed_reducer deterministic cross-shard associative gradient folding."""

from __future__ import annotations

import random
import unittest

from xylitol_hydro.bed_reducer import BedReducerService, BedWeightVector
from xylitol_hydro.sugar_scaler import SugarScalerService
from xylitol_hydro.syrup_ingester import SyrupIngesterService
from xylitol_hydro.xylitol_probe import build_refinery_samples


class TestBedReducer(unittest.TestCase):
    def setUp(self) -> None:
        self.ingester = SyrupIngesterService()
        self.scaler = SugarScalerService()
        self.reducer = BedReducerService(scaler=self.scaler)
        self.samples = build_refinery_samples(count=24, reactor_no="HT-01", include_faults=True)
        self.profile = self.scaler.fit_profile(self.samples, "hydro-v1")
        self.params = BedWeightVector(weights=(0.15, -0.09, 0.04, -0.06), bias=0.03)

    def _reduce_config(self, samples, mb_size: int, shard_by_bed: bool = False, pad: bool = False):
        shards, _ = self.ingester.ingest_window(
            samples=samples,
            microbatch_size=mb_size,
            shard_by_bed=shard_by_bed,
            pad_to_multiple=pad,
            pad_sentinel_sugar_ppm=9900.0,
        )
        scaled = self.scaler.transform_shards(shards, self.profile, expected_version_id="hydro-v1")
        reduced, packets = self.reducer.reduce_shards(scaled, self.params, version_id="hydro-v1")
        return reduced, packets

    def test_single_microbatch_fullbatch_exact_equivalence(self) -> None:
        full_r, _ = self._reduce_config(self.samples, mb_size=100)
        single_r, _ = self._reduce_config(self.samples, mb_size=1)
        mb_r, _ = self._reduce_config(self.samples, mb_size=5)

        self.assertEqual(full_r.valid_count, single_r.valid_count)
        self.assertEqual(full_r.valid_count, mb_r.valid_count)
        self.assertEqual(full_r.grad_w_sum, single_r.grad_w_sum)
        self.assertEqual(full_r.grad_w_sum, mb_r.grad_w_sum)
        self.assertEqual(full_r.grad_b_sum, single_r.grad_b_sum)
        self.assertEqual(full_r.grad_b_sum, mb_r.grad_b_sum)
        self.assertEqual(full_r.digest, single_r.digest)
        self.assertEqual(full_r.digest, mb_r.digest)

    def test_shuffled_sample_and_packet_order_invariance(self) -> None:
        ref_r, _ = self._reduce_config(self.samples, mb_size=6)
        shuffled = list(self.samples)
        random.Random(42).shuffle(shuffled)
        _, packets = self._reduce_config(shuffled, mb_size=3)
        reversed_packets = list(reversed(packets))
        folded = self.reducer.reduce_packets(reversed_packets, version_id="hydro-v1")

        self.assertEqual(folded.grad_w_sum, ref_r.grad_w_sum)
        self.assertEqual(folded.grad_b_sum, ref_r.grad_b_sum)
        self.assertEqual(folded.digest, ref_r.digest)

    def test_bed_sharded_with_closed_valve_padding_exact_match(self) -> None:
        ref_r, _ = self._reduce_config(self.samples, mb_size=100, shard_by_bed=False, pad=False)
        sharded_r, _ = self._reduce_config(self.samples, mb_size=5, shard_by_bed=True, pad=True)

        self.assertEqual(sharded_r.valid_count, ref_r.valid_count)
        self.assertGreater(sharded_r.masked_count, ref_r.masked_count)
        self.assertEqual(sharded_r.grad_w_sum, ref_r.grad_w_sum)
        self.assertEqual(sharded_r.grad_b_sum, ref_r.grad_b_sum)
        self.assertEqual(sharded_r.mean_grad_w, ref_r.mean_grad_w)
        self.assertEqual(sharded_r.digest, ref_r.digest)

    def test_zero_weight_factor_excludes_poisoned_shard(self) -> None:
        shards, _ = self.ingester.ingest_window(self.samples, microbatch_size=8, shard_by_bed=True)
        scaled = self.scaler.transform_shards(shards, self.profile, expected_version_id="hydro-v1")
        drop_id = scaled[0].shard_id
        reduced_excl, _ = self.reducer.reduce_shards(
            scaled,
            self.params,
            version_id="hydro-v1",
            shard_weights={drop_id: 0.0},
        )
        reduced_subset, _ = self.reducer.reduce_shards(scaled[1:], self.params, version_id="hydro-v1")
        self.assertEqual(reduced_excl.valid_count, reduced_subset.valid_count)
        self.assertEqual(reduced_excl.grad_w_sum, reduced_subset.grad_w_sum)
        self.assertEqual(reduced_excl.digest, reduced_subset.digest)

    def test_version_mismatch_in_packets_raises_error(self) -> None:
        _, packets = self._reduce_config(self.samples, mb_size=6)
        with self.assertRaises(ValueError):
            self.reducer.reduce_packets(packets, version_id="hydro-v2")

    def test_all_masked_shard_produces_zero_gradient_and_count(self) -> None:
        only_bad = [s for s in self.samples if (not s.valve_open) or s.titrator_code != "OK"]
        reduced, _ = self._reduce_config(only_bad, mb_size=4)
        self.assertEqual(reduced.valid_count, 0)
        self.assertEqual(reduced.mean_grad_w, (0.0, 0.0, 0.0, 0.0))
        self.assertEqual(reduced.mean_grad_b, 0.0)
        self.assertEqual(reduced.grad_l2_norm, 0.0)

    def test_single_row_delta_matches_sum_difference(self) -> None:
        shards, _ = self.ingester.ingest_window(self.samples[:6], microbatch_size=6)
        scaled = self.scaler.transform_shards(shards, self.profile, expected_version_id="hydro-v1")
        target_id = scaled[0].rows[0].sample_id
        gw, gb = self.reducer.single_row_delta(scaled[0], target_id, self.params)

        all_r, _ = self.reducer.reduce_shards(scaled, self.params, version_id="hydro-v1")
        sub_shards, _ = self.ingester.ingest_window(self.samples[1:6], microbatch_size=6)
        sub_scaled = self.scaler.transform_shards(sub_shards, self.profile, expected_version_id="hydro-v1")
        sub_r, _ = self.reducer.reduce_shards(sub_scaled, self.params, version_id="hydro-v1")

        for idx in range(4):
            diff = float(all_r.grad_w_sum[idx]) - float(sub_r.grad_w_sum[idx])
            self.assertAlmostEqual(gw[idx], diff, places=12)
        self.assertAlmostEqual(gb, float(all_r.grad_b_sum) - float(sub_r.grad_b_sum), places=12)


if __name__ == "__main__":
    unittest.main()
