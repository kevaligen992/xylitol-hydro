"""Standard-library HTTP API server and testable request dispatcher."""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qs, urlparse

from .bed_reducer.service import BedReducerService
from .nickel_stepper.service import NickelStepperService
from .reactor_log.contracts import OptimisticLockError, VersionMismatchError
from .reactor_log.service import ReactorLogService
from .residue_guard.service import ResidueGuardService
from .syrup_ingester.contracts import SyrupSample
from .xylitol_probe.service import XylitolProbeService, build_refinery_samples

ROUTES_SPEC: tuple[dict[str, str], ...] = (
    {"method": "GET", "path": "/healthz", "summary": "Service health and active hydrogenation rule version"},
    {"method": "GET", "path": "/routes", "summary": "List registered HTTP API routes"},
    {"method": "POST", "path": "/api/reactors/batches", "summary": "Submit syrup microbatch for gradient update"},
    {"method": "GET", "path": "/api/reactors/checkpoints", "summary": "Read active reactor weight checkpoint"},
    {"method": "POST", "path": "/api/reactors/versions/rollback", "summary": "Rollback active rule version"},
    {"method": "POST", "path": "/api/reactors/reconcile", "summary": "Run 5-mode equivalence and batch reconcile"},
)


class ReactorHttpApp:
    """Pure-Python request dispatcher backed by SQLite WAL ReactorLogService."""

    def __init__(self, db_path: str = ":memory:") -> None:
        self.log = ReactorLogService(db_path=db_path)
        self.reducer = BedReducerService()
        self.stepper = NickelStepperService(log_service=self.log, reducer=self.reducer)
        self.guard = ResidueGuardService(log_service=self.log, stepper=self.stepper)
        self.probe = XylitolProbeService()
        self._bootstrap_default_versions()

    def _bootstrap_default_versions(self) -> None:
        try:
            self.log.get_active_version()
        except VersionMismatchError:
            self.log.register_version(
                version_id="hydro-v1",
                target_sugar_ppm=600.0,
                max_grad_norm=1.5,
                base_lr=0.04,
                notes="baseline nickel bed schedule",
                activate=False,
            )
            self.log.register_version(
                version_id="hydro-v2",
                target_sugar_ppm=580.0,
                max_grad_norm=1.2,
                base_lr=0.035,
                notes="refined low-sugar hydrogenation schedule",
                activate=True,
            )

    def close(self) -> None:
        self.log.close()

    def dispatch(
        self,
        method: str,
        raw_path: str,
        body: dict[str, Any] | None = None,
    ) -> tuple[int, dict[str, Any]]:
        parsed = urlparse(raw_path)
        path = parsed.path
        query = parse_qs(parsed.query)
        payload = body or {}

        try:
            if method == "GET" and path == "/healthz":
                active = self.log.get_active_version()
                return 200, {
                    "status": "ok",
                    "active_version": active.version_id,
                    "journal_mode": self.log.journal_mode(),
                    "db_path": self.log.db_path,
                }

            if method == "GET" and path == "/routes":
                return 200, {"routes": list(ROUTES_SPEC)}

            if method == "GET" and path == "/api/reactors/checkpoints":
                reactor_no = (query.get("reactor_no") or ["HT-01"])[0]
                version_id = (query.get("version_id") or [self.log.get_active_version().version_id])[0]
                ckpt = self.log.load_checkpoint(reactor_no=reactor_no, version_id=version_id)
                return 200, {
                    "checkpoint": ckpt.to_dict(),
                    "quarantines": [q.to_dict() for q in self.log.list_quarantines(version_id=version_id)],
                }

            if method == "POST" and path == "/api/reactors/batches":
                return self._handle_batch_submit(payload)

            if method == "POST" and path == "/api/reactors/versions/rollback":
                target = str(payload.get("target_version_id") or "")
                reason = str(payload.get("reason") or "api_rollback")
                if not target:
                    return 400, {"error": "target_version_id is required"}
                report = self.guard.execute_rollback(target_version_id=target, reason=reason)
                return 200, {"rollback": report.to_dict()}

            if method == "POST" and path == "/api/reactors/reconcile":
                count = int(payload.get("sample_count", 24))
                mb_size = int(payload.get("microbatch_size", 6))
                samples = build_refinery_samples(count=max(6, count), include_faults=True)
                audit = self.probe.run_five_mode_audit(samples=samples, microbatch_size=max(1, mb_size))
                return 200, {"audit": audit.to_dict()}

            return 404, {"error": f"Route not found: {method} {path}"}
        except (VersionMismatchError, OptimisticLockError) as exc:
            return 409, {"error": str(exc)}
        except (KeyError, ValueError, TypeError) as exc:
            return 400, {"error": str(exc)}

    def _handle_batch_submit(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        active = self.log.get_active_version()
        requested_version = str(payload.get("version_id") or active.version_id)
        self.log.assert_active_version(requested_version)

        batch_key = str(payload.get("batch_key") or "")
        if not batch_key:
            return 400, {"error": "batch_key is required"}
        reactor_no = str(payload.get("reactor_no") or "HT-01")
        microbatch_size = int(payload.get("microbatch_size", 6))
        raw_samples = payload.get("samples")
        if raw_samples:
            samples = [SyrupSample.from_dict(item) for item in raw_samples]
        else:
            samples = build_refinery_samples(count=18, reactor_no=reactor_no, include_faults=True)

        report = self.probe.run_reconcile_pipeline(
            log_service=self.log,
            samples=samples,
            batch_key=batch_key,
            reactor_no=reactor_no,
            microbatch_size=max(1, microbatch_size),
        )
        return 200, {"reconcile": report.to_dict()}


def create_http_server(
    host: str = "127.0.0.1",
    port: int = 18613,
    db_path: str = ":memory:",
) -> tuple[ThreadingHTTPServer, ReactorHttpApp]:
    """Build a ThreadingHTTPServer bound to host:port using stdlib http.server."""
    app = ReactorHttpApp(db_path=db_path)

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: object) -> None:  # noqa: A002
            return

        def _send_json(self, status: int, data: dict[str, Any]) -> None:
            encoded = json.dumps(data, ensure_ascii=False, sort_keys=True).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:  # noqa: N802
            status, data = app.dispatch("GET", self.path)
            self._send_json(status, data)

        def do_POST(self) -> None:  # noqa: N802
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8")) if raw else {}
            except json.JSONDecodeError as exc:
                self._send_json(400, {"error": f"Invalid JSON payload: {exc}"})
                return
            status, data = app.dispatch("POST", self.path, body=body)
            self._send_json(status, data)

    server = ThreadingHTTPServer((host, port), _Handler)
    return server, app
