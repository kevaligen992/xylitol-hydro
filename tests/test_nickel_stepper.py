"""Unit tests for nickel_stepper global clipping invariance, Raney aging schedule, and idempotency."""

from __future__ import annotations

import unittest

from xylitol_hydro.bed_reducer import BedReducerService, BedWeightVector
from xylitol_hydro.nickel_stepper import NickelStepperService, StepScheduleConfig
from xylitol_hydro.reactor_log import ReactorLogService, VersionMismatchError
from xylitol_hydro.sugar_scaler import SugarScalerService
from xylitol_hydro.syrup_ingester import SyrupIngesterService
from xylitol_hydro.xylitol_probe import build_refinery_samples


class TestNickelStepper(unittest.TestCase):
    def setUp(self) -> None:
        self.ingester = SyrupIngesterService()
        self.scaler = SugarScalerService()
        self.reducer = BedReducerService(scaler=self.scaler)
        self.samples = build_refinery_samples(count=20, reactor_no="HT-01")

    def _run_with_mb(self, mb_size: int, max_grad_norm: float):
        log = ReactorLogService(":memory:")
        try:
            ver = log.register_version("hydro-v1", max_grad_norm=max_grad_norm, base_lr=0.05)
            profile = self.scaler.fit_profile(self.samples, ver)
            shards, _ = self.ingester.ingest_window(self.samples, microbatch_size=mb_size)
            scaled = self.scaler.transform_shards(shards, profile, expected_version_id=ver.version_id)
            init_params = BedWeightVector(weights=(0.25, -0.18, 0.11, -0.07), bias=0.05)
            log.save_checkpoint("HT-01", ver.version_id, 0, init_params.weights, init_params.bias, 0, "init")
            packets = [self.reducer.evaluate_shard(s, init_params) for s in scaled]
            stepper = NickelStepperService(log_service=log, reducer=self.reducer)
            cfg = StepScheduleConfig(base_lr=0.05, max_grad_norm=max_grad_norm)
            return stepper.step_packets("HT-01", ver.version_id, f"b-{mb_size}", packets, config=cfg)
        finally:
            log.close()

    def test_global_gradient_clipping_invariant_across_microbatch_sizes(self) -> None:
        out_full = self._run_with_mb(mb_size=50, max_grad_norm=0.15)
        out_mb4 = self._run_with_mb(mb_size=4, max_grad_norm=0.15)
        out_single = self._run_with_mb(mb_size=1, max_grad_norm=0.15)

        self.assertTrue(out_full.was_clipped)
        self.assertTrue(out_mb4.was_clipped)
        self.assertTrue(out_single.was_clipped)
        self.assertAlmostEqual(out_full.clipped_grad_norm, 0.15, places=10)
        self.assertEqual(out_full.weights, out_mb4.weights)
        self.assertEqual(out_full.weights, out_single.weights)
        self.assertEqual(out_full.bias, out_mb4.bias)
        self.assertEqual(out_full.bias, out_single.bias)

    def test_raney_nickel_aging_monotonically_reduces_effective_lr(self) -> None:
        young = [
            type(s)(**{**s.to_dict(), "raney_age_h": 40.0})
            for s in self.samples[:8]
        ]
        aged = [
            type(s)(**{**s.to_dict(), "raney_age_h": 960.0})
            for s in self.samples[:8]
        ]
        lrs = []
        for ds in (young, aged):
            log = ReactorLogService(":memory:")
            try:
                ver = log.register_version("hydro-v1", max_grad_norm=2.0, base_lr=0.06)
                prof = self.scaler.fit_profile(ds, ver)
                shards, _ = self.ingester.ingest_window(ds, microbatch_size=4)
                scaled = self.scaler.transform_shards(shards, prof, expected_version_id=ver.version_id)
                packets = [self.reducer.evaluate_shard(s, BedWeightVector()) for s in scaled]
                stepper = NickelStepperService(log_service=log, reducer=self.reducer)
                out = stepper.step_packets("HT-01", ver.version_id, "age-step", packets)
                lrs.append(out.effective_lr)
            finally:
                log.close()
        self.assertGreater(lrs[0], lrs[1])
        self.assertGreaterEqual(lrs[1], 0.002)

    def test_idempotent_batch_key_replay_does_not_double_step(self) -> None:
        log = ReactorLogService(":memory:")
        try:
            ver = log.register_version("hydro-v1", max_grad_norm=1.5, base_lr=0.04)
            prof = self.scaler.fit_profile(self.samples, ver)
            shards, _ = self.ingester.ingest_window(self.samples, microbatch_size=5)
            scaled = self.scaler.transform_shards(shards, prof, expected_version_id=ver.version_id)
            packets = [self.reducer.evaluate_shard(s, BedWeightVector()) for s in scaled]
            stepper = NickelStepperService(log_service=log, reducer=self.reducer)

            first = stepper.step_packets("HT-01", ver.version_id, "same-key", packets)
            second = stepper.step_packets("HT-01", ver.version_id, "same-key", packets)

            self.assertFalse(first.replayed)
            self.assertTrue(second.replayed)
            self.assertEqual(first.checkpoint_revision, second.checkpoint_revision)
            self.assertEqual(first.weights, second.weights)
            self.assertEqual(first.bias, second.bias)
        finally:
            log.close()

    def test_stale_packet_version_rejected_by_accumulator(self) -> None:
        log = ReactorLogService(":memory:")
        try:
            v1 = log.register_version("hydro-v1")
            prof = self.scaler.fit_profile(self.samples, v1)
            shards, _ = self.ingester.ingest_window(self.samples[:4], microbatch_size=4)
            scaled_v1 = self.scaler.transform_shards(shards, prof, expected_version_id=v1.version_id)
            pkt_v1 = self.reducer.evaluate_shard(scaled_v1[0], BedWeightVector())

            v2 = log.register_version("hydro-v2")
            stepper = NickelStepperService(log_service=log, reducer=self.reducer)
            buf = stepper.open_buffer("HT-01", v2.version_id)
            with self.assertRaises(VersionMismatchError):
                stepper.accumulate_packet(buf, pkt_v1)
        finally:
            log.close()

    def test_invalidated_buffer_rejects_commit(self) -> None:
        log = ReactorLogService(":memory:")
        try:
            v1 = log.register_version("hydro-v1")
            prof = self.scaler.fit_profile(self.samples, v1)
            shards, _ = self.ingester.ingest_window(self.samples[:4], microbatch_size=4)
            scaled = self.scaler.transform_shards(shards, prof, expected_version_id=v1.version_id)
            pkt = self.reducer.evaluate_shard(scaled[0], BedWeightVector())

            stepper = NickelStepperService(log_service=log, reducer=self.reducer)
            buf = stepper.open_buffer("HT-01", v1.version_id)
            stepper.accumulate_packet(buf, pkt)
            cleared = stepper.invalidate_version_buffers(v1.version_id)
            self.assertEqual(cleared, 1)
            with self.assertRaises(VersionMismatchError):
                stepper.commit_buffer(buf, batch_key="after-invalidate")
        finally:
            log.close()

    def test_invalid_schedule_config_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            StepScheduleConfig(base_lr=0.0)
        with self.assertRaises(ValueError):
            StepScheduleConfig(max_grad_norm=-1.0)
        with self.assertRaises(ValueError):
            StepScheduleConfig(age_reference_h=0.0)

    def test_step_reduces_training_loss_on_linear_refinery_batch(self) -> None:
        log = ReactorLogService(":memory:")
        try:
            ver = log.register_version("hydro-v1", max_grad_norm=2.0, base_lr=0.1)
            prof = self.scaler.fit_profile(self.samples, ver)
            shards, _ = self.ingester.ingest_window(self.samples, microbatch_size=5)
            scaled = self.scaler.transform_shards(shards, prof, expected_version_id=ver.version_id)
            stepper = NickelStepperService(log_service=log, reducer=self.reducer)

            p0 = BedWeightVector()
            r0, pkts0 = self.reducer.reduce_shards(scaled, p0, version_id=ver.version_id)
            out = stepper.step_packets("HT-01", ver.version_id, "step-1", pkts0)
            r1, _ = self.reducer.reduce_shards(scaled, BedWeightVector(out.weights, out.bias), version_id=ver.version_id)
            self.assertLess(r1.mean_loss, r0.mean_loss)
        finally:
            log.close()


if __name__ == "__main__":
    unittest.main()
