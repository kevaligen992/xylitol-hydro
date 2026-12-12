"""Internal SQLite WAL storage engine for hydrogenation process state."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

SCHEMA_DDL = """
CREATE TABLE IF NOT EXISTS process_versions (
    version_id TEXT PRIMARY KEY, status TEXT NOT NULL, target_sugar_ppm REAL NOT NULL,
    max_grad_norm REAL NOT NULL, base_lr REAL NOT NULL, notes TEXT NOT NULL DEFAULT '', created_at_s INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS tower_checkpoints (
    reactor_no TEXT NOT NULL, version_id TEXT NOT NULL, revision INTEGER NOT NULL,
    weights_json TEXT NOT NULL, bias REAL NOT NULL, sample_count INTEGER NOT NULL,
    grad_digest TEXT NOT NULL, updated_at_s INTEGER NOT NULL, PRIMARY KEY (reactor_no, version_id)
);
CREATE TABLE IF NOT EXISTS batch_commits (
    batch_key TEXT PRIMARY KEY, reactor_no TEXT NOT NULL, version_id TEXT NOT NULL,
    checkpoint_revision INTEGER NOT NULL, valid_samples INTEGER NOT NULL, grad_digest TEXT NOT NULL, committed_at_s INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS poisoned_shards (
    shard_id TEXT PRIMARY KEY, reactor_no TEXT NOT NULL, bed_zone TEXT NOT NULL, version_id TEXT NOT NULL,
    mean_sugar_ppm REAL NOT NULL, reason TEXT NOT NULL, weight_factor REAL NOT NULL, recorded_at_s INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS retracted_lots (
    retraction_id TEXT PRIMARY KEY, sample_id TEXT NOT NULL, syrup_lot TEXT NOT NULL, version_id TEXT NOT NULL,
    delta_weights_json TEXT NOT NULL, delta_bias REAL NOT NULL, reason TEXT NOT NULL, metadata_json TEXT NOT NULL, applied_at_s INTEGER NOT NULL
);
"""


class ReactorWalEngine:
    """Thin WAL-configured SQLite connection and transaction manager."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self.db_path = db_path
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.execute("PRAGMA busy_timeout = 5000")
        if self.db_path != ":memory:":
            self._conn.execute("PRAGMA journal_mode = WAL")
            self._conn.execute("PRAGMA synchronous = NORMAL")
        with self._conn:
            self._conn.executescript(SCHEMA_DDL)

    @property
    def connection(self) -> sqlite3.Connection:
        return self._conn

    def journal_mode(self) -> str:
        row = self._conn.execute("PRAGMA journal_mode").fetchone()
        return str(row[0]).lower() if row else "unknown"

    def close(self) -> None:
        self._conn.close()

    @staticmethod
    def encode_weights(weights: tuple[float, float, float, float]) -> str:
        return json.dumps([float(v) for v in weights], separators=(",", ":"))

    @staticmethod
    def decode_weights(raw: str) -> tuple[float, float, float, float]:
        parsed = json.loads(raw)
        return (float(parsed[0]), float(parsed[1]), float(parsed[2]), float(parsed[3]))
