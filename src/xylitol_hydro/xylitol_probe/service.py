"""End-to-end reconciliation, 5-mode equivalence replay, and streaming benchmark facade."""

from __future__ import annotations

import hashlib
import math
import random
import time
import tracemalloc
from typing import Sequence

from ..bed_reducer.contracts import BedWeightVector
from ..bed_reducer.service import BedReducerService
from ..nickel_stepper.contracts import StepScheduleConfig
from ..nickel_stepper.service import NickelStepperService
from ..reactor_log.contracts import VersionMismatchError
from ..reactor_log.service import ReactorLogService
from ..residue_guard.contracts import DriftPolicy
from ..residue_guard.service import ResidueGuardService
from ..sugar_scaler.service import SugarScalerService
from ..syrup_ingester.contracts import ReactionWindow, SyrupSample
from ..syrup_ingester.service import SyrupIngesterService
from .contracts import (
    BenchMetrics,
    EquivalenceAuditReport,
    EquivalenceModeResult,
    ReconcileReport,
)

BED_ZONES = ("TOP", "MID", "BOT")


def build_refinery_samples(
    count: int = 36,
    reactor_no: str = "HT-01",
    base_ts: int = 1_760_000_000,
    include_faults: bool = False,
    include_poison_bed: bool = False,
) -> list[SyrupSample]:
    """Generate deterministic fixed-bed xylitol hydrogenation syrup samples."""
    samples: list[SyrupSample] = []
    for idx in range(count):
        bed_zone = BED_ZONES[idx % 3]
        h2_mpa = round(3.8 + 0.14 * math.sin(idx * 0.45) + 0.03 * (idx % 5), 4)
        brix_pct = round(53.0 + 1.4 * math.cos(idx * 0.31) + 0.2 * (idx % 4), 4)
        bed_temp_c = round(126.5 + 2.3 * math.sin(idx * 0.27) + 0.4 * (idx % 3), 4)
        feed_ph = round(6.35 + 0.18 * math.cos(idx * 0.52), 4)
        raney_age_h = round(180.0 + idx * 4.5, 2)
        sugar_ppm = round(
            max(
                95.0,
                620.0 - 52.0 * (h2_mpa - 3.8) + 18.5 * (brix_pct - 53.0)
                - 14.2 * (bed_temp_c - 126.5) + 31.0 * (feed_ph - 6.35) + 0.18 * (raney_age_h - 180.0),
            ),
            3,
        )
        valve_open, titrator_code = True, "OK"
        if include_faults and idx == count - 2:
            titrator_code, sugar_ppm = "FAULT_DRIFT", -999.0
        elif include_faults and idx == count - 1:
            valve_open, sugar_ppm = False, 999999.0
        elif include_poison_bed and bed_zone == "BOT":
            sugar_ppm = round(1790.0 + 18.0 * (idx % 4), 3)

        samples.append(
            SyrupSample(
                f"{reactor_no}-S{idx:05d}", f"LOT-{2026 + (idx // 12):04d}-{(idx % 12) + 1:02d}",
                reactor_no, bed_zone, base_ts + idx * 30,
                h2_mpa, brix_pct, bed_temp_c, feed_ph, raney_age_h, sugar_ppm, valve_open, titrator_code,
            )
        )
    return samples


class XylitolProbeService:
    """Coordinates full-pipeline reconciliation, 5-mode equivalence audit, and O(N) bench."""

    def __init__(self, policy: DriftPolicy | None = None) -> None:
        self._ingester = SyrupIngesterService()
        self._scaler = SugarScalerService()
        self._reducer = BedReducerService(scaler=self._scaler)
        self._policy = policy or DriftPolicy()

    def run_reconcile_pipeline(
        self,
        log_service: ReactorLogService,
        samples: Sequence[SyrupSample],
        batch_key: str,
        reactor_no: str = "HT-01",
        microbatch_size: int = 6,
        window: ReactionWindow | None = None,
        shard_by_bed: bool = True,
    ) -> ReconcileReport:
        active = log_service.get_active_version()
        stepper = NickelStepperService(log_service=log_service, reducer=self._reducer)
        guard = ResidueGuardService(log_service=log_service, stepper=stepper, policy=self._policy)

        shards, intake = self._ingester.ingest_window(
            samples=samples, window=window, microbatch_size=microbatch_size,
            shard_by_bed=shard_by_bed, pad_to_multiple=True,
        )
        profile = self._scaler.fit_profile(samples=samples, version=active)
        scaled_shards = self._scaler.transform_shards(shards, profile, expected_version_id=active.version_id)
        fault_isolated = sum(s.fault_count for s in scaled_shards)

        ckpt_before = log_service.load_checkpoint(reactor_no=reactor_no, version_id=active.version_id)
        params_before = BedWeightVector(weights=ckpt_before.weights, bias=ckpt_before.bias)
        raw_packets = [self._reducer.evaluate_shard(s, params_before) for s in scaled_shards]

        screened, decisions = guard.screen_packets(raw_packets, version_id=active.version_id)
        quarantined_count = sum(1 for d in decisions if d.quarantined)
        reduced_before = self._reducer.reduce_packets(screened, version_id=active.version_id)
        drift = guard.check_drift(active.target_sugar_ppm, reduced_before.mean_sugar_ppm)

        outcome = stepper.step_packets(reactor_no, active.version_id, batch_key, screened)
        params_after = BedWeightVector(weights=outcome.weights, bias=outcome.bias)
        post_packets = [
            self._reducer.evaluate_shard(s, params_after, weight_factor=p.weight_factor)
            for s, p in zip(scaled_shards, screened)
        ]
        reduced_after = self._reducer.reduce_packets(post_packets, version_id=active.version_id)

        digest_src = f"{batch_key}|{active.version_id}|{outcome.checkpoint_revision}|{reduced_before.digest}|{reduced_after.digest}"
        reconcile_digest = hashlib.sha256(digest_src.encode("utf-8")).hexdigest()[:16]
        return ReconcileReport(
            batch_key, reactor_no, active.version_id, outcome.checkpoint_revision,
            intake.received_count, outcome.valid_samples, fault_isolated, quarantined_count,
            drift.drift_ppm, drift.status, reduced_before.mean_loss, reduced_after.mean_loss,
            reconcile_digest, outcome.weights, outcome.bias,
        )

    def _run_mode(
        self, mode_name: str, samples: Sequence[SyrupSample], microbatch_size: int,
        shard_by_bed: bool, pad_to_multiple: bool, shuffle_seed: int | None = None,
    ) -> tuple[str, int, int, tuple[float, float, float, float], float]:
        log = ReactorLogService(":memory:")
        try:
            ver = log.register_version("hydro-v1", target_sugar_ppm=620.0, max_grad_norm=0.45, base_lr=0.05)
            ordered_input = list(samples)
            if shuffle_seed is not None:
                random.Random(shuffle_seed).shuffle(ordered_input)
            profile = self._scaler.fit_profile(ordered_input, ver)
            shards, _ = self._ingester.ingest_window(
                ordered_input, microbatch_size=microbatch_size, shard_by_bed=shard_by_bed,
                pad_to_multiple=pad_to_multiple, pad_sentinel_sugar_ppm=9100.0,
            )
            scaled = self._scaler.transform_shards(shards, profile, expected_version_id=ver.version_id)
            params = BedWeightVector(weights=(0.12, -0.08, 0.05, -0.03), bias=0.02)
            log.save_checkpoint("HT-01", ver.version_id, 0, params.weights, params.bias, 0, "init")
            packets = [self._reducer.evaluate_shard(s, params) for s in scaled]
            stepper = NickelStepperService(log_service=log, reducer=self._reducer)
            cfg = StepScheduleConfig(base_lr=ver.base_lr, max_grad_norm=ver.max_grad_norm)
            outcome = stepper.step_packets("HT-01", ver.version_id, f"audit-{mode_name}", packets, config=cfg)
            return outcome.grad_digest, outcome.valid_samples, len(shards), outcome.weights, outcome.bias
        finally:
            log.close()

    def _verify_version_swap_isolation(self, samples: Sequence[SyrupSample]) -> bool:
        log = ReactorLogService(":memory:")
        try:
            v1 = log.register_version("hydro-v1", target_sugar_ppm=620.0, max_grad_norm=1.2, base_lr=0.04)
            v2 = log.register_version("hydro-v2", target_sugar_ppm=590.0, max_grad_norm=1.2, base_lr=0.04)
            stepper = NickelStepperService(log_service=log, reducer=self._reducer)
            guard = ResidueGuardService(log_service=log, stepper=stepper, policy=self._policy)

            profile_v2 = self._scaler.fit_profile(samples, v2)
            shards, _ = self._ingester.ingest_window(samples, microbatch_size=8)
            scaled_v2 = self._scaler.transform_shards(shards, profile_v2, expected_version_id=v2.version_id)
            pkt_v2 = self._reducer.evaluate_shard(scaled_v2[0], BedWeightVector())
            buf_v2 = stepper.open_buffer("HT-01", v2.version_id)
            stepper.accumulate_packet(buf_v2, pkt_v2)

            report = guard.execute_rollback(v1.version_id, reason="fault_replay_rollback")
            if report.active_version_id != v1.version_id or report.invalidated_buffers < 1:
                return False
            try:
                stepper.commit_buffer(buf_v2, batch_key="stale-v2-dirty-batch")
                return False
            except VersionMismatchError:
                pass
            try:
                stepper.step_packets("HT-01", v2.version_id, "stale-v2-direct", [pkt_v2])
                return False
            except VersionMismatchError:
                return True
        finally:
            log.close()

    def run_five_mode_audit(
        self,
        samples: Sequence[SyrupSample] | None = None,
        microbatch_size: int = 5,
        tolerance: float = 1e-12,
    ) -> EquivalenceAuditReport:
        dataset = list(samples) if samples is not None else build_refinery_samples(count=30, include_faults=True)
        configs = [
            ("full_batch", len(dataset) + 1, False, False, None),
            ("single_item", 1, False, False, None),
            ("microbatch", microbatch_size, False, False, None),
            ("shuffled", microbatch_size, False, False, 202611),
            ("padded_multi_shard", max(2, microbatch_size - 1), True, True, 9917),
        ]
        raw_results = [(name, *self._run_mode(name, dataset, mb, sbed, pad, seed)) for name, mb, sbed, pad, seed in configs]
        _, ref_digest, _, _, ref_w, ref_b = raw_results[0]
        mode_entries: list[EquivalenceModeResult] = []
        worst_diff = 0.0
        for name, digest, valid_n, shard_n, w, b in raw_results:
            max_diff = max([abs(a - c) for a, c in zip(w, ref_w)] + [abs(b - ref_b)])
            worst_diff = max(worst_diff, max_diff)
            mode_entries.append(EquivalenceModeResult(name, valid_n, shard_n, digest, w, b, max_diff))
        all_equiv = all(m.grad_digest == ref_digest for m in mode_entries) and worst_diff <= tolerance
        return EquivalenceAuditReport(
            "full_batch", tolerance, all_equiv, worst_diff, self._verify_version_swap_isolation(dataset), tuple(mode_entries)
        )

    def run_scaling_benchmark(self, items: int = 1000, batch_size: int = 32) -> BenchMetrics:
        if items <= 0 or batch_size <= 0:
            raise ValueError("items and batch_size must be positive")
        samples = build_refinery_samples(count=items, reactor_no="HT-BENCH")
        log = ReactorLogService(":memory:")
        tracemalloc.start()
        try:
            ver = log.register_version("bench-v1", target_sugar_ppm=620.0, max_grad_norm=1.5, base_lr=0.04)
            profile = self._scaler.fit_profile(samples, ver)
            stepper = NickelStepperService(log_service=log, reducer=self._reducer)
            latencies_ms: list[float] = []
            last_digest = "empty"

            t_start = time.perf_counter()
            for offset in range(0, len(samples), batch_size):
                t0 = time.perf_counter()
                shards, _ = self._ingester.ingest_window(samples[offset : offset + batch_size], microbatch_size=batch_size)
                scaled = self._scaler.transform_shards(shards, profile, expected_version_id=ver.version_id)
                ckpt = log.load_checkpoint("HT-BENCH", ver.version_id)
                packets = [self._reducer.evaluate_shard(s, BedWeightVector(ckpt.weights, ckpt.bias)) for s in scaled]
                last_digest = stepper.step_packets("HT-BENCH", ver.version_id, f"bench-{offset}", packets).grad_digest
                latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            total_s = max(time.perf_counter() - t_start, 1e-9)
            _, peak_bytes = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
            log.close()

        latencies_ms.sort()
        p95_idx = min(len(latencies_ms) - 1, int(math.ceil(0.95 * len(latencies_ms))) - 1)
        return BenchMetrics(
            items, batch_size, round(total_s * 1000.0, 3), round(items / total_s, 2),
            round(latencies_ms[p95_idx], 3) if latencies_ms else 0.0, round(peak_bytes / 1024.0, 2), last_digest,
        )
