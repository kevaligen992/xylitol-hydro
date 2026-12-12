"""Public service facade for hydrogenation version, checkpoint, and audit storage."""

from __future__ import annotations

import json
import sqlite3
import threading
import time

from .contracts import (
    BatchCommitReceipt,
    CheckpointRecord,
    OptimisticLockError,
    ProcessVersion,
    QuarantineEntry,
    RetractionEntry,
    VersionMismatchError,
)
from .reactor_wal import ReactorWalEngine


class ReactorLogService:
    """Thread-safe SQLite WAL repository for nickel-bed hydrogenation state."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self._engine = ReactorWalEngine(db_path=db_path)
        self._lock = threading.RLock()

    @property
    def db_path(self) -> str:
        return self._engine.db_path

    def journal_mode(self) -> str:
        with self._lock:
            return self._engine.journal_mode()

    def close(self) -> None:
        with self._lock:
            self._engine.close()

    @staticmethod
    def _row_to_version(row: sqlite3.Row) -> ProcessVersion:
        return ProcessVersion(
            version_id=str(row["version_id"]), status=str(row["status"]),
            target_sugar_ppm=float(row["target_sugar_ppm"]), max_grad_norm=float(row["max_grad_norm"]),
            base_lr=float(row["base_lr"]), notes=str(row["notes"]), created_at_s=int(row["created_at_s"]),
        )

    def register_version(
        self,
        version_id: str,
        target_sugar_ppm: float = 600.0,
        max_grad_norm: float = 1.5,
        base_lr: float = 0.04,
        notes: str = "",
        activate: bool = True,
        now_s: int | None = None,
    ) -> ProcessVersion:
        ts = int(time.time()) if now_s is None else int(now_s)
        status = "ACTIVE" if activate else "STAGED"
        with self._lock, self._engine.connection:
            if activate:
                self._engine.connection.execute(
                    "UPDATE process_versions SET status = 'SUPERSEDED' WHERE status = 'ACTIVE'"
                )
            self._engine.connection.execute(
                "INSERT INTO process_versions (version_id, status, target_sugar_ppm, max_grad_norm, base_lr, notes, created_at_s) "
                "VALUES (?, ?, ?, ?, ?, ?, ?) ON CONFLICT(version_id) DO UPDATE SET status=excluded.status, "
                "target_sugar_ppm=excluded.target_sugar_ppm, max_grad_norm=excluded.max_grad_norm, "
                "base_lr=excluded.base_lr, notes=excluded.notes",
                (version_id, status, float(target_sugar_ppm), float(max_grad_norm), float(base_lr), notes, ts),
            )
        return self.get_version(version_id)

    def get_version(self, version_id: str) -> ProcessVersion:
        with self._lock:
            row = self._engine.connection.execute(
                "SELECT * FROM process_versions WHERE version_id = ?", (version_id,)
            ).fetchone()
        if row is None:
            raise VersionMismatchError(f"Unknown process version: {version_id}")
        return self._row_to_version(row)

    def get_active_version(self) -> ProcessVersion:
        with self._lock:
            row = self._engine.connection.execute(
                "SELECT * FROM process_versions WHERE status = 'ACTIVE' ORDER BY created_at_s DESC LIMIT 1"
            ).fetchone()
        if row is None:
            raise VersionMismatchError("No ACTIVE hydrogenation process version configured")
        return self._row_to_version(row)

    def assert_active_version(self, version_id: str) -> ProcessVersion:
        active = self.get_active_version()
        if active.version_id != version_id:
            raise VersionMismatchError(f"Version mismatch: expected active '{active.version_id}', received '{version_id}'")
        return active

    def rollback_version(self, target_version_id: str, reason: str = "") -> tuple[str, ProcessVersion]:
        with self._lock, self._engine.connection:
            active_row = self._engine.connection.execute(
                "SELECT version_id FROM process_versions WHERE status = 'ACTIVE' LIMIT 1"
            ).fetchone()
            target_row = self._engine.connection.execute(
                "SELECT version_id FROM process_versions WHERE version_id = ?", (target_version_id,)
            ).fetchone()
            if target_row is None:
                raise VersionMismatchError(f"Cannot rollback to unknown version: {target_version_id}")
            previous_id = str(active_row["version_id"]) if active_row else ""
            if previous_id and previous_id != target_version_id:
                self._engine.connection.execute(
                    "UPDATE process_versions SET status = 'ROLLED_BACK', notes = ? WHERE version_id = ?",
                    (f"rolled_back:{reason}".strip(":"), previous_id),
                )
            self._engine.connection.execute(
                "UPDATE process_versions SET status = 'ACTIVE' WHERE version_id = ?", (target_version_id,)
            )
        return previous_id, self.get_version(target_version_id)

    def load_checkpoint(self, reactor_no: str, version_id: str) -> CheckpointRecord:
        with self._lock:
            row = self._engine.connection.execute(
                "SELECT * FROM tower_checkpoints WHERE reactor_no = ? AND version_id = ?",
                (reactor_no, version_id),
            ).fetchone()
        if row is None:
            return CheckpointRecord(reactor_no, version_id, 0, (0.0, 0.0, 0.0, 0.0), 0.0, 0, "genesis", 0)
        return CheckpointRecord(
            reactor_no=str(row["reactor_no"]), version_id=str(row["version_id"]), revision=int(row["revision"]),
            weights=self._engine.decode_weights(str(row["weights_json"])), bias=float(row["bias"]),
            sample_count=int(row["sample_count"]), grad_digest=str(row["grad_digest"]), updated_at_s=int(row["updated_at_s"]),
        )

    def save_checkpoint(
        self,
        reactor_no: str,
        version_id: str,
        expected_revision: int,
        weights: tuple[float, float, float, float],
        bias: float,
        sample_count: int,
        grad_digest: str,
        now_s: int | None = None,
    ) -> CheckpointRecord:
        self.assert_active_version(version_id)
        ts = int(time.time()) if now_s is None else int(now_s)
        encoded = self._engine.encode_weights(weights)
        new_rev = expected_revision + 1
        with self._lock, self._engine.connection:
            existing = self._engine.connection.execute(
                "SELECT revision FROM tower_checkpoints WHERE reactor_no = ? AND version_id = ?",
                (reactor_no, version_id),
            ).fetchone()
            if existing is None:
                if expected_revision != 0:
                    raise OptimisticLockError(f"Expected revision {expected_revision} for {reactor_no}@{version_id}, found 0")
                self._engine.connection.execute(
                    "INSERT INTO tower_checkpoints (reactor_no, version_id, revision, weights_json, bias, sample_count, grad_digest, updated_at_s) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                    (reactor_no, version_id, new_rev, encoded, float(bias), int(sample_count), grad_digest, ts),
                )
            else:
                cur = self._engine.connection.execute(
                    "UPDATE tower_checkpoints SET revision=?, weights_json=?, bias=?, sample_count=?, grad_digest=?, updated_at_s=? "
                    "WHERE reactor_no=? AND version_id=? AND revision=?",
                    (new_rev, encoded, float(bias), int(sample_count), grad_digest, ts, reactor_no, version_id, expected_revision),
                )
                if cur.rowcount != 1:
                    raise OptimisticLockError(f"Concurrent write conflict on {reactor_no}@{version_id}: expected rev {expected_revision}")
        return self.load_checkpoint(reactor_no, version_id)

    def get_batch_receipt(self, batch_key: str) -> BatchCommitReceipt | None:
        with self._lock:
            row = self._engine.connection.execute(
                "SELECT * FROM batch_commits WHERE batch_key = ?", (batch_key,)
            ).fetchone()
        if row is None:
            return None
        return BatchCommitReceipt(
            batch_key=str(row["batch_key"]), reactor_no=str(row["reactor_no"]), version_id=str(row["version_id"]),
            checkpoint_revision=int(row["checkpoint_revision"]), valid_samples=int(row["valid_samples"]),
            grad_digest=str(row["grad_digest"]), replayed=True, committed_at_s=int(row["committed_at_s"]),
        )

    def record_batch_commit(
        self, batch_key: str, reactor_no: str, version_id: str,
        checkpoint_revision: int, valid_samples: int, grad_digest: str, now_s: int | None = None,
    ) -> BatchCommitReceipt:
        ts = int(time.time()) if now_s is None else int(now_s)
        with self._lock, self._engine.connection:
            existing = self.get_batch_receipt(batch_key)
            if existing is not None:
                return existing
            self._engine.connection.execute(
                "INSERT INTO batch_commits (batch_key, reactor_no, version_id, checkpoint_revision, valid_samples, grad_digest, committed_at_s) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (batch_key, reactor_no, version_id, int(checkpoint_revision), int(valid_samples), grad_digest, ts),
            )
        return BatchCommitReceipt(batch_key, reactor_no, version_id, checkpoint_revision, valid_samples, grad_digest, False, ts)

    def record_quarantine(self, entry: QuarantineEntry, now_s: int | None = None) -> QuarantineEntry:
        ts = int(time.time()) if now_s is None else int(now_s)
        with self._lock, self._engine.connection:
            self._engine.connection.execute(
                "INSERT INTO poisoned_shards (shard_id, reactor_no, bed_zone, version_id, mean_sugar_ppm, reason, weight_factor, recorded_at_s) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?) ON CONFLICT(shard_id) DO UPDATE SET mean_sugar_ppm=excluded.mean_sugar_ppm, "
                "reason=excluded.reason, weight_factor=excluded.weight_factor, recorded_at_s=excluded.recorded_at_s",
                (entry.shard_id, entry.reactor_no, entry.bed_zone, entry.version_id, float(entry.mean_sugar_ppm), entry.reason, float(entry.weight_factor), ts),
            )
        return QuarantineEntry(entry.shard_id, entry.reactor_no, entry.bed_zone, entry.version_id, entry.mean_sugar_ppm, entry.reason, entry.weight_factor, ts)

    def list_quarantines(self, version_id: str | None = None) -> list[QuarantineEntry]:
        with self._lock:
            sql = "SELECT * FROM poisoned_shards ORDER BY shard_id ASC" if version_id is None else "SELECT * FROM poisoned_shards WHERE version_id = ? ORDER BY shard_id ASC"
            rows = self._engine.connection.execute(sql, () if version_id is None else (version_id,)).fetchall()
        return [
            QuarantineEntry(
                str(r["shard_id"]), str(r["reactor_no"]), str(r["bed_zone"]), str(r["version_id"]),
                float(r["mean_sugar_ppm"]), str(r["reason"]), float(r["weight_factor"]), int(r["recorded_at_s"]),
            )
            for r in rows
        ]

    def get_retraction(self, retraction_id: str) -> RetractionEntry | None:
        with self._lock:
            row = self._engine.connection.execute(
                "SELECT * FROM retracted_lots WHERE retraction_id = ?", (retraction_id,)
            ).fetchone()
        if row is None:
            return None
        return RetractionEntry(
            str(row["retraction_id"]), str(row["sample_id"]), str(row["syrup_lot"]), str(row["version_id"]),
            self._engine.decode_weights(str(row["delta_weights_json"])), float(row["delta_bias"]),
            str(row["reason"]), int(row["applied_at_s"]), json.loads(str(row["metadata_json"])),
        )

    def record_retraction(self, entry: RetractionEntry, now_s: int | None = None) -> tuple[RetractionEntry, bool]:
        ts = int(time.time()) if now_s is None else int(now_s)
        with self._lock, self._engine.connection:
            existing = self.get_retraction(entry.retraction_id)
            if existing is not None:
                return existing, True
            self._engine.connection.execute(
                "INSERT INTO retracted_lots (retraction_id, sample_id, syrup_lot, version_id, delta_weights_json, delta_bias, reason, metadata_json, applied_at_s) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    entry.retraction_id, entry.sample_id, entry.syrup_lot, entry.version_id,
                    self._engine.encode_weights(entry.delta_weights), float(entry.delta_bias),
                    entry.reason, json.dumps(entry.metadata, sort_keys=True, separators=(",", ":")), ts,
                ),
            )
        return RetractionEntry(
            entry.retraction_id, entry.sample_id, entry.syrup_lot, entry.version_id,
            entry.delta_weights, entry.delta_bias, entry.reason, ts, dict(entry.metadata),
        ), False
