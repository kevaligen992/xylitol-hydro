"""Unit tests for xylitol_probe end-to-end reconciliation, 5-mode audit, and O(N) benchmark."""

from __future__ import annotations

import unittest

from xylitol_hydro.reactor_log import ReactorLogService
from xylitol_hydro.xylitol_probe import XylitolProbeService, build_refinery_samples


class TestXylitolProbe(unittest.TestCase):
    def setUp(self) -> None:
        self.probe = XylitolProbeService()

    def test_five_mode_equivalence_and_version_swap_audit_pass(self) -> None:
        samples = build_refinery_samples(count=24, reactor_no="HT-01", include_faults=True)
        audit = self.probe.run_five_mode_audit(samples=samples, microbatch_size=5, tolerance=1e-12)
        self.assertTrue(audit.all_modes_equivalent)
        self.assertLessEqual(audit.max_abs_diff, 1e-12)
        self.assertTrue(audit.version_swap_isolated)
        self.assertEqual(len(audit.modes), 5)
        digests = {m.grad_digest for m in audit.modes}
        self.assertEqual(len(digests), 1)

    def test_reconcile_pipeline_quarantines_poisoned_bed_and_reduces_loss(self) -> None:
        log = ReactorLogService(":memory:")
        try:
            log.register_version("hydro-v1", target_sugar_ppm=600.0, max_grad_norm=1.5, base_lr=0.06)
            samples = build_refinery_samples(
                count=36,
                reactor_no="HT-01",
                include_faults=True,
                include_poison_bed=True,
            )
            report = self.probe.run_reconcile_pipeline(
                log_service=log,
                samples=samples,
                batch_key="probe-reconcile-01",
                reactor_no="HT-01",
                microbatch_size=6,
                shard_by_bed=True,
            )
            self.assertEqual(report.active_version, "hydro-v1")
            self.assertGreaterEqual(report.quarantined_shards, 1)
            self.assertGreaterEqual(report.fault_isolated_samples, 1)
            self.assertLess(report.loss_after, report.loss_before)
            self.assertEqual(len(report.reconcile_digest), 16)
        finally:
            log.close()

    def test_reconcile_pipeline_is_idempotent_for_repeated_batch_key(self) -> None:
        log = ReactorLogService(":memory:")
        try:
            log.register_version("hydro-v1")
            samples = build_refinery_samples(count=18, reactor_no="HT-01")
            r1 = self.probe.run_reconcile_pipeline(log, samples, batch_key="idem-k1", reactor_no="HT-01")
            r2 = self.probe.run_reconcile_pipeline(log, samples, batch_key="idem-k1", reactor_no="HT-01")
            self.assertEqual(r1.checkpoint_revision, r2.checkpoint_revision)
            self.assertEqual(r1.weights, r2.weights)
            self.assertEqual(r1.bias, r2.bias)
        finally:
            log.close()

    def test_scaling_benchmark_reports_positive_throughput_and_bounded_memory(self) -> None:
        metrics = self.probe.run_scaling_benchmark(items=256, batch_size=32)
        self.assertEqual(metrics.items, 256)
        self.assertEqual(metrics.batch_size, 32)
        self.assertGreater(metrics.throughput_items_per_sec, 100.0)
        self.assertGreater(metrics.p95_latency_ms, 0.0)
        self.assertGreater(metrics.peak_memory_kb, 0.0)
        self.assertLess(metrics.peak_memory_kb, 32_768.0)

    def test_scaling_benchmark_rejects_non_positive_arguments(self) -> None:
        with self.assertRaises(ValueError):
            self.probe.run_scaling_benchmark(items=0, batch_size=16)
        with self.assertRaises(ValueError):
            self.probe.run_scaling_benchmark(items=32, batch_size=0)

    def test_refinery_dataset_generator_is_deterministic(self) -> None:
        ds_a = build_refinery_samples(count=15, include_faults=True, include_poison_bed=True)
        ds_b = build_refinery_samples(count=15, include_faults=True, include_poison_bed=True)
        self.assertEqual(ds_a, ds_b)


if __name__ == "__main__":
    unittest.main()
