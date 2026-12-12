"""Command-line entrypoint for xylitol nickel-bed hydrogenation diagnostics and API."""

from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Sequence

from .http_api import create_http_server
from .reactor_log.service import ReactorLogService
from .xylitol_probe.service import XylitolProbeService, build_refinery_samples


def run_demo(db_path: str = ":memory:") -> dict[str, object]:
    """Execute end-to-end hydrogenation tower reconciliation demo with poisoned bed detection."""
    log = ReactorLogService(db_path=db_path)
    try:
        log.register_version(
            version_id="hydro-v1",
            target_sugar_ppm=600.0,
            max_grad_norm=1.4,
            base_lr=0.04,
            notes="initial Raney nickel curve",
            activate=False,
        )
        log.register_version(
            version_id="hydro-v2",
            target_sugar_ppm=600.0,
            max_grad_norm=1.4,
            base_lr=0.04,
            notes="production low-residue curve",
            activate=True,
        )
        probe = XylitolProbeService()
        samples = build_refinery_samples(
            count=36,
            reactor_no="HT-01",
            include_faults=True,
            include_poison_bed=True,
        )
        report = probe.run_reconcile_pipeline(
            log_service=log,
            samples=samples,
            batch_key="demo-shift-01",
            reactor_no="HT-01",
            microbatch_size=6,
            shard_by_bed=True,
        )
        return {
            "command": "demo",
            "active_version": report.active_version,
            "batch_drift_ppm": report.batch_drift_ppm,
            "drift_status": report.drift_status,
            "quarantined_shards": report.quarantined_shards,
            "fault_isolated_samples": report.fault_isolated_samples,
            "valid_samples": report.valid_samples,
            "loss_before": report.loss_before,
            "loss_after": report.loss_after,
            "reconcile_digest": report.reconcile_digest,
            "checkpoint_revision": report.checkpoint_revision,
        }
    finally:
        log.close()


def run_bench(items: int, batch_size: int) -> dict[str, object]:
    """Execute streaming O(N) throughput, P95 latency, and tracemalloc peak memory benchmark."""
    probe = XylitolProbeService()
    metrics = probe.run_scaling_benchmark(items=items, batch_size=batch_size)
    return {
        "command": "bench",
        **metrics.to_dict(),
    }


def run_fault_replay(sample_count: int = 30, microbatch_size: int = 5) -> dict[str, object]:
    """Replay 5 execution modes plus version-rollback stale-batch isolation audit."""
    probe = XylitolProbeService()
    samples = build_refinery_samples(count=sample_count, include_faults=True)
    report = probe.run_five_mode_audit(samples=samples, microbatch_size=microbatch_size)
    return {
        "command": "fault-replay",
        **report.to_dict(),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="xylitol_hydro.cli",
        description="Xylitol Raney-nickel hydrogenation reducing sugar batch-invariant CLI.",
    )
    sub = parser.add_subparsers(dest="subcommand", required=True)

    demo_p = sub.add_parser("demo", help="Run full tower batch reconciliation demo.")
    demo_p.add_argument("--db-path", default=":memory:", help="Optional SQLite DB path.")

    bench_p = sub.add_parser("bench", help="Run O(N) streaming throughput and memory benchmark.")
    bench_p.add_argument("--items", type=int, default=1000, help="Number of syrup samples.")
    bench_p.add_argument("--batch-size", type=int, default=32, help="Microbatch size.")

    replay_p = sub.add_parser("fault-replay", help="Replay 5-mode equivalence and version rollback.")
    replay_p.add_argument("--samples", type=int, default=30, help="Sample count for replay.")
    replay_p.add_argument("--batch-size", type=int, default=5, help="Microbatch size for replay.")

    serve_p = sub.add_parser("serve", help="Start standard-library HTTP API server.")
    serve_p.add_argument("--host", default="0.0.0.0", help="Bind host.")
    serve_p.add_argument("--port", type=int, default=18613, help="Bind port.")
    serve_p.add_argument(
        "--db-path",
        default=os.environ.get("XYLITOL_DB_PATH", ":memory:"),
        help="SQLite WAL path or :memory:.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.subcommand == "demo":
        payload = run_demo(db_path=args.db_path)
        print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
        return 0

    if args.subcommand == "bench":
        payload = run_bench(items=args.items, batch_size=args.batch_size)
        print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
        return 0

    if args.subcommand == "fault-replay":
        payload = run_fault_replay(sample_count=args.samples, microbatch_size=args.batch_size)
        print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))
        return 0 if payload["all_modes_equivalent"] and payload["version_swap_isolated"] else 2

    if args.subcommand == "serve":
        server, app = create_http_server(host=args.host, port=args.port, db_path=args.db_path)
        try:
            print(
                json.dumps(
                    {"status": "listening", "host": args.host, "port": args.port, "db_path": args.db_path},
                    sort_keys=True,
                ),
                flush=True,
            )
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
            app.close()
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
