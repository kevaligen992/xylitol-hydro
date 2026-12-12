"""Unit tests for residue_guard drift gate, poisoned bed quarantine, late retraction, and rollback."""

from __future__ import annotations

import unittest

from xylitol_hydro.bed_reducer import BedReducerService, BedWeightVector
from xylitol_hydro.nickel_stepper import NickelStepperService, StepScheduleConfig
from xylitol_hydro.reactor_log import ReactorLogService, VersionMismatchError
from xylitol_hydro.residue_guard import DriftPolicy, ResidueGuardService
from xylitol_hydro.sugar_scaler import SugarScalerService
from xylitol_hydro.syrup_ingester import SyrupIngesterService
from xylitol_hydro.xylitol_probe import build_refinery_samples


class TestResidueGuard(unittest.TestCase):
    def setUp(self) -> None:
        self.log = ReactorLogService(":memory:")
        self.v1 = self.log.register_version("hydro-v1", target_sugar_ppm=600.0, max_grad_norm=2.0, base_lr=0.05)
        self.ingester = SyrupIngesterService()
        self.scaler = SugarScalerService()
        self.reducer = BedReducerService(scaler=self.scaler)
        self.stepper = NickelStepperService(log_service=self.log, reducer=self.reducer)
        self.guard = ResidueGuardService(
            log_service=self.log,
            stepper=self.stepper,
            policy=DriftPolicy(alert_drift_ppm=150.0, block_drift_ppm=350.0, max_shard_sugar_ppm=1400.0),
        )

    def tearDown(self) -> None:
        self.log.close()

    def test_drift_gate_classifies_pass_alert_and_block(self) -> None:
        v_pass = self.guard.check_drift(600.0, 680.0)
        v_alert = self.guard.check_drift(600.0, 780.0)
        v_block = self.guard.check_drift(600.0, 1020.0)
        self.assertEqual(v_pass.status, "PASS")
        self.assertEqual(v_alert.status, "ALERT")
        self.assertEqual(v_block.status, "BLOCK")

    def test_poisoned_catalyst_bed_shard_quarantined_and_persisted(self) -> None:
        samples = build_refinery_samples(count=27, reactor_no="HT-01", include_poison_bed=True)
        prof = self.scaler.fit_profile(samples, self.v1)
        shards, _ = self.ingester.ingest_window(samples, microbatch_size=9, shard_by_bed=True)
        scaled = self.scaler.transform_shards(shards, prof, expected_version_id=self.v1.version_id)
        packets = [self.reducer.evaluate_shard(s, BedWeightVector()) for s in scaled]

        adjusted, decisions = self.guard.screen_packets(packets, version_id=self.v1.version_id)
        quarantined = [d for d in decisions if d.quarantined]
        self.assertGreaterEqual(len(quarantined), 1)
        for pkt, dec in zip(adjusted, decisions):
            if dec.quarantined:
                self.assertEqual(pkt.weight_factor, 0.0)
        stored = self.log.list_quarantines(version_id=self.v1.version_id)
        self.assertEqual(len(stored), len(quarantined))

    def test_late_hplc_retraction_is_exact_and_idempotent(self) -> None:
        samples = build_refinery_samples(count=12, reactor_no="HT-01")
        prof = self.scaler.fit_profile(samples, self.v1)
        shards, _ = self.ingester.ingest_window(samples, microbatch_size=12)
        scaled = self.scaler.transform_shards(shards, prof, expected_version_id=self.v1.version_id)

        p0 = BedWeightVector()
        packets = [self.reducer.evaluate_shard(s, p0) for s in scaled]
        cfg = StepScheduleConfig(base_lr=0.05, max_grad_norm=5.0, l2_weight_decay=0.0)
        outcome = self.stepper.step_packets("HT-01", self.v1.version_id, "lot-step-1", packets, config=cfg)

        retract_row = scaled[0].rows[0]
        gw, gb = self.reducer.single_row_delta(scaled[0], retract_row.sample_id, p0)
        res1 = self.guard.apply_late_retraction(
            retraction_id="hplc-ret-001",
            reactor_no="HT-01",
            sample_id=retract_row.sample_id,
            syrup_lot=retract_row.syrup_lot,
            version_id=self.v1.version_id,
            sample_grad_w=gw,
            sample_grad_b=gb,
            effective_lr=outcome.effective_lr,
            batch_valid_count=outcome.valid_samples,
        )
        self.assertTrue(res1.applied)
        self.assertFalse(res1.already_retracted)

        # Duplicate retraction must be strict no-op (no double subtraction!)
        res2 = self.guard.apply_late_retraction(
            retraction_id="hplc-ret-001",
            reactor_no="HT-01",
            sample_id=retract_row.sample_id,
            syrup_lot=retract_row.syrup_lot,
            version_id=self.v1.version_id,
            sample_grad_w=gw,
            sample_grad_b=gb,
            effective_lr=outcome.effective_lr,
            batch_valid_count=outcome.valid_samples,
        )
        self.assertFalse(res2.applied)
        self.assertTrue(res2.already_retracted)
        self.assertEqual(res1.weights, res2.weights)
        self.assertEqual(res1.bias, res2.bias)
        self.assertEqual(res1.checkpoint_revision, res2.checkpoint_revision)

    def test_version_rollback_invalidates_stale_accumulators(self) -> None:
        v2 = self.log.register_version("hydro-v2", target_sugar_ppm=570.0)
        samples = build_refinery_samples(count=6, reactor_no="HT-01")
        prof = self.scaler.fit_profile(samples, v2)
        shards, _ = self.ingester.ingest_window(samples, microbatch_size=6)
        scaled = self.scaler.transform_shards(shards, prof, expected_version_id=v2.version_id)
        pkt = self.reducer.evaluate_shard(scaled[0], BedWeightVector())

        buf = self.stepper.open_buffer("HT-01", v2.version_id)
        self.stepper.accumulate_packet(buf, pkt)

        report = self.guard.execute_rollback(self.v1.version_id, reason="bed_drift_incident")
        self.assertEqual(report.previous_version_id, v2.version_id)
        self.assertEqual(report.active_version_id, self.v1.version_id)
        self.assertEqual(report.invalidated_buffers, 1)

        with self.assertRaises(VersionMismatchError):
            self.stepper.commit_buffer(buf, batch_key="dirty-v2-commit")

    def test_screen_packets_rejects_inactive_version(self) -> None:
        v2 = self.log.register_version("hydro-v2")
        self.guard.execute_rollback(self.v1.version_id, reason="restore_v1")
        with self.assertRaises(VersionMismatchError):
            self.guard.screen_packets([], version_id=v2.version_id)

    def test_elevated_sugar_shard_is_downweighted_without_full_quarantine(self) -> None:
        samples = build_refinery_samples(count=6, reactor_no="HT-01")
        elevated = [
            type(s)(**{**s.to_dict(), "reducing_sugar_ppm": 1250.0})
            for s in samples
        ]
        prof = self.scaler.fit_profile(elevated, self.v1)
        shards, _ = self.ingester.ingest_window(elevated, microbatch_size=6)
        scaled = self.scaler.transform_shards(shards, prof, expected_version_id=self.v1.version_id)
        packets = [self.reducer.evaluate_shard(s, BedWeightVector()) for s in scaled]

        adjusted, decisions = self.guard.screen_packets(packets, version_id=self.v1.version_id)
        self.assertFalse(decisions[0].quarantined)
        self.assertAlmostEqual(adjusted[0].weight_factor, 0.25)
        self.assertEqual(len(self.log.list_quarantines(self.v1.version_id)), 0)

    def test_retraction_rejects_zero_batch_count(self) -> None:
        with self.assertRaises(ValueError):
            self.guard.apply_late_retraction(
                retraction_id="bad-ret",
                reactor_no="HT-01",
                sample_id="S-1",
                syrup_lot="LOT-1",
                version_id=self.v1.version_id,
                sample_grad_w=(0.1, 0.0, 0.0, 0.0),
                sample_grad_b=0.1,
                effective_lr=0.05,
                batch_valid_count=0,
            )


if __name__ == "__main__":
    unittest.main()
