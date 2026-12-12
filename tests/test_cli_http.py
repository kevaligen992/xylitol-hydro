"""Tests for CLI subcommands and standard-library HTTP API dispatch & live server."""

from __future__ import annotations

import io
import json
import threading
import unittest
import urllib.request
from contextlib import redirect_stdout

from xylitol_hydro.cli import main as cli_main
from xylitol_hydro.http_api import ReactorHttpApp, create_http_server


class TestCliAndHttp(unittest.TestCase):
    def test_cli_demo_outputs_structured_json(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["demo"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["command"], "demo")
        self.assertEqual(payload["active_version"], "hydro-v2")
        self.assertGreaterEqual(payload["quarantined_shards"], 1)
        self.assertIn("reconcile_digest", payload)

    def test_cli_bench_outputs_throughput_and_memory(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["bench", "--items", "128", "--batch-size", "32"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertEqual(payload["command"], "bench")
        self.assertEqual(payload["items"], 128)
        self.assertGreater(payload["throughput_items_per_sec"], 0.0)
        self.assertGreater(payload["peak_memory_kb"], 0.0)

    def test_cli_fault_replay_verifies_five_modes_and_rollback(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["fault-replay", "--samples", "24", "--batch-size", "4"])
        self.assertEqual(rc, 0)
        payload = json.loads(buf.getvalue())
        self.assertTrue(payload["all_modes_equivalent"])
        self.assertTrue(payload["version_swap_isolated"])
        self.assertLessEqual(payload["max_abs_diff"], 1e-12)

    def test_http_dispatch_batch_checkpoint_reconcile_and_rollback(self) -> None:
        app = ReactorHttpApp(db_path=":memory:")
        try:
            code, health = app.dispatch("GET", "/healthz")
            self.assertEqual(code, 200)
            self.assertEqual(health["active_version"], "hydro-v2")

            code, routes = app.dispatch("GET", "/routes")
            self.assertEqual(code, 200)
            self.assertGreaterEqual(len(routes["routes"]), 5)

            code, submitted = app.dispatch(
                "POST",
                "/api/reactors/batches",
                body={"batch_key": "http-b1", "reactor_no": "HT-01", "microbatch_size": 6},
            )
            self.assertEqual(code, 200)
            self.assertEqual(submitted["reconcile"]["checkpoint_revision"], 1)

            code, ckpt = app.dispatch("GET", "/api/reactors/checkpoints?reactor_no=HT-01")
            self.assertEqual(code, 200)
            self.assertEqual(ckpt["checkpoint"]["revision"], 1)

            code, rolled = app.dispatch(
                "POST",
                "/api/reactors/versions/rollback",
                body={"target_version_id": "hydro-v1", "reason": "test_rollback"},
            )
            self.assertEqual(code, 200)
            self.assertEqual(rolled["rollback"]["active_version_id"], "hydro-v1")

            # Stale version batch rejected with 409 Conflict
            code, err = app.dispatch(
                "POST",
                "/api/reactors/batches",
                body={"batch_key": "stale-b2", "version_id": "hydro-v2", "reactor_no": "HT-01"},
            )
            self.assertEqual(code, 409)
            self.assertIn("error", err)

            code, rec = app.dispatch("POST", "/api/reactors/reconcile", body={"sample_count": 18})
            self.assertEqual(code, 200)
            self.assertTrue(rec["audit"]["all_modes_equivalent"])
        finally:
            app.close()

    def test_http_dispatch_validation_errors(self) -> None:
        app = ReactorHttpApp(db_path=":memory:")
        try:
            code, _ = app.dispatch("POST", "/api/reactors/batches", body={})
            self.assertEqual(code, 400)
            code, _ = app.dispatch("POST", "/api/reactors/versions/rollback", body={})
            self.assertEqual(code, 400)
            code, _ = app.dispatch("GET", "/api/unknown")
            self.assertEqual(code, 404)
        finally:
            app.close()

    def test_live_threading_http_server_smoke_on_ephemeral_port(self) -> None:
        server, app = create_http_server(host="127.0.0.1", port=0, db_path=":memory:")
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                data = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(data["status"], "ok")

            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/api/reactors/batches",
                data=json.dumps({"batch_key": "live-01", "reactor_no": "HT-02"}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=3) as resp:
                self.assertEqual(resp.status, 200)
                body = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(body["reconcile"]["reactor_no"], "HT-02")
                self.assertEqual(body["reconcile"]["checkpoint_revision"], 1)
        finally:
            server.shutdown()
            server.server_close()
            app.close()
            thread.join(timeout=2)


if __name__ == "__main__":
    unittest.main()
