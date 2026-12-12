"""Unit tests for reactor_log SQLite WAL persistence, optimistic locking, and idempotency."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from xylitol_hydro.reactor_log import (
    OptimisticLockError,
    QuarantineEntry,
    ReactorLogService,
    RetractionEntry,
    VersionMismatchError,
)


class TestReactorLog(unittest.TestCase):
    def test_file_backed_sqlite_enables_wal_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            db_path = str(Path(tmpdir) / "tower.db")
            log = ReactorLogService(db_path=db_path)
            try:
                self.assertEqual(log.journal_mode(), "wal")
                v1 = log.register_version("hydro-v1", target_sugar_ppm=600.0)
                self.assertEqual(v1.status, "ACTIVE")
            finally:
                log.close()

    def test_optimistic_lock_rejects_stale_checkpoint_revision(self) -> None:
        log = ReactorLogService(":memory:")
        try:
            log.register_version("hydro-v1")
            ckpt1 = log.save_checkpoint(
                reactor_no="HT-01",
                version_id="hydro-v1",
                expected_revision=0,
                weights=(0.1, 0.2, 0.3, 0.4),
                bias=0.05,
                sample_count=10,
                grad_digest="dg-1",
            )
            self.assertEqual(ckpt1.revision, 1)

            ckpt2 = log.save_checkpoint(
                reactor_no="HT-01",
                version_id="hydro-v1",
                expected_revision=1,
                weights=(0.11, 0.21, 0.31, 0.41),
                bias=0.06,
                sample_count=20,
                grad_digest="dg-2",
            )
            self.assertEqual(ckpt2.revision, 2)

            with self.assertRaises(OptimisticLockError):
                log.save_checkpoint(
                    reactor_no="HT-01",
                    version_id="hydro-v1",
                    expected_revision=1,
                    weights=(0.9, 0.9, 0.9, 0.9),
                    bias=0.9,
                    sample_count=99,
                    grad_digest="stale",
                )
        finally:
            log.close()

    def test_idempotent_batch_commit_returns_replayed_receipt(self) -> None:
        log = ReactorLogService(":memory:")
        try:
            log.register_version("hydro-v1")
            r1 = log.record_batch_commit("batch-101", "HT-01", "hydro-v1", 1, 16, "dig-101")
            r2 = log.record_batch_commit("batch-101", "HT-01", "hydro-v1", 2, 32, "dig-changed")
            self.assertFalse(r1.replayed)
            self.assertTrue(r2.replayed)
            self.assertEqual(r2.checkpoint_revision, 1)
            self.assertEqual(r2.grad_digest, "dig-101")
        finally:
            log.close()

    def test_version_activation_and_rollback_transitions(self) -> None:
        log = ReactorLogService(":memory:")
        try:
            log.register_version("hydro-v1", activate=True)
            log.register_version("hydro-v2", activate=True)
            self.assertEqual(log.get_active_version().version_id, "hydro-v2")
            self.assertEqual(log.get_version("hydro-v1").status, "SUPERSEDED")

            prev, active = log.rollback_version("hydro-v1", reason="sugar_spike")
            self.assertEqual(prev, "hydro-v2")
            self.assertEqual(active.version_id, "hydro-v1")
            self.assertEqual(log.get_version("hydro-v2").status, "ROLLED_BACK")
        finally:
            log.close()

    def test_save_checkpoint_rejects_inactive_version(self) -> None:
        log = ReactorLogService(":memory:")
        try:
            log.register_version("hydro-v1", activate=True)
            log.register_version("hydro-v2", activate=True)
            with self.assertRaises(VersionMismatchError):
                log.save_checkpoint(
                    reactor_no="HT-01",
                    version_id="hydro-v1",
                    expected_revision=0,
                    weights=(0.0, 0.0, 0.0, 0.0),
                    bias=0.0,
                    sample_count=4,
                    grad_digest="bad",
                )
        finally:
            log.close()

    def test_quarantine_persistence_and_filtering(self) -> None:
        log = ReactorLogService(":memory:")
        try:
            log.register_version("hydro-v1")
            entry = QuarantineEntry(
                shard_id="w1:HT-01:BOT:mb000",
                reactor_no="HT-01",
                bed_zone="BOT",
                version_id="hydro-v1",
                mean_sugar_ppm=1920.5,
                reason="poisoned_bed_sugar",
                weight_factor=0.0,
            )
            log.record_quarantine(entry)
            rows = log.list_quarantines(version_id="hydro-v1")
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0].bed_zone, "BOT")
            self.assertEqual(log.list_quarantines(version_id="hydro-v2"), [])
        finally:
            log.close()

    def test_retraction_ledger_deduplicates_by_id(self) -> None:
        log = ReactorLogService(":memory:")
        try:
            log.register_version("hydro-v1")
            entry = RetractionEntry(
                retraction_id="ret-77",
                sample_id="HT-01-S00001",
                syrup_lot="LOT-01",
                version_id="hydro-v1",
                delta_weights=(0.01, -0.02, 0.0, 0.005),
                delta_bias=0.003,
                reason="hplc_lab_override",
            )
            saved1, dup1 = log.record_retraction(entry)
            saved2, dup2 = log.record_retraction(entry)
            self.assertFalse(dup1)
            self.assertTrue(dup2)
            self.assertEqual(saved1.delta_weights, saved2.delta_weights)
        finally:
            log.close()


if __name__ == "__main__":
    unittest.main()
