"""Public service facade for drift gating, poisoned bed quarantine, retraction, and rollback."""

from __future__ import annotations

from typing import Sequence

from ..bed_reducer.contracts import ShardGradientPacket
from ..nickel_stepper.service import NickelStepperService
from ..reactor_log.contracts import QuarantineEntry, RetractionEntry
from ..reactor_log.service import ReactorLogService
from .contracts import (
    DriftPolicy,
    DriftVerdict,
    RetractionResult,
    RollbackReport,
    ShardHealthDecision,
)
from .poison_arbiter import (
    compute_retraction_compensation,
    evaluate_batch_drift,
    inspect_shard_health,
)


class ResidueGuardService:
    """Enforces drift limits, isolates poisoned beds, and coordinates retractions/rollbacks."""

    def __init__(
        self,
        log_service: ReactorLogService,
        stepper: NickelStepperService,
        policy: DriftPolicy | None = None,
    ) -> None:
        self._log = log_service
        self._stepper = stepper
        self._policy = policy or DriftPolicy()

    def screen_packets(
        self,
        packets: Sequence[ShardGradientPacket],
        version_id: str,
        now_s: int | None = None,
    ) -> tuple[list[ShardGradientPacket], list[ShardHealthDecision]]:
        self._log.assert_active_version(version_id)
        adjusted, decisions = inspect_shard_health(packets=packets, policy=self._policy)
        for dec in decisions:
            if dec.quarantined:
                self._log.record_quarantine(
                    QuarantineEntry(
                        shard_id=dec.shard_id,
                        reactor_no=dec.reactor_no,
                        bed_zone=dec.bed_zone,
                        version_id=version_id,
                        mean_sugar_ppm=dec.mean_sugar_ppm,
                        reason=dec.reason,
                        weight_factor=dec.weight_factor,
                    ),
                    now_s=now_s,
                )
        return adjusted, decisions

    def check_drift(
        self,
        baseline_sugar_ppm: float,
        current_sugar_ppm: float,
    ) -> DriftVerdict:
        return evaluate_batch_drift(
            baseline_sugar_ppm=baseline_sugar_ppm,
            current_sugar_ppm=current_sugar_ppm,
            policy=self._policy,
        )

    def apply_late_retraction(
        self,
        retraction_id: str,
        reactor_no: str,
        sample_id: str,
        syrup_lot: str,
        version_id: str,
        sample_grad_w: tuple[float, float, float, float],
        sample_grad_b: float,
        effective_lr: float,
        batch_valid_count: int,
        reason: str = "late_hplc_assay_retraction",
        now_s: int | None = None,
    ) -> RetractionResult:
        """Idempotently subtract a late-retracted HPLC assay sample from the active checkpoint."""
        self._log.assert_active_version(version_id)
        ckpt = self._log.load_checkpoint(reactor_no=reactor_no, version_id=version_id)

        existing = self._log.get_retraction(retraction_id)
        if existing is not None:
            return RetractionResult(
                retraction_id=retraction_id,
                sample_id=existing.sample_id,
                syrup_lot=existing.syrup_lot,
                version_id=existing.version_id,
                applied=False,
                already_retracted=True,
                checkpoint_revision=ckpt.revision,
                weights=ckpt.weights,
                bias=ckpt.bias,
            )

        new_w, new_b, delta_w, delta_b = compute_retraction_compensation(
            current_weights=ckpt.weights,
            current_bias=ckpt.bias,
            sample_grad_w=sample_grad_w,
            sample_grad_b=sample_grad_b,
            effective_lr=effective_lr,
            batch_valid_count=batch_valid_count,
        )
        saved_entry, already = self._log.record_retraction(
            RetractionEntry(
                retraction_id=retraction_id,
                sample_id=sample_id,
                syrup_lot=syrup_lot,
                version_id=version_id,
                delta_weights=delta_w,
                delta_bias=delta_b,
                reason=reason,
                metadata={"reactor_no": reactor_no},
            ),
            now_s=now_s,
        )
        if already:
            return RetractionResult(
                retraction_id=retraction_id,
                sample_id=saved_entry.sample_id,
                syrup_lot=saved_entry.syrup_lot,
                version_id=saved_entry.version_id,
                applied=False,
                already_retracted=True,
                checkpoint_revision=ckpt.revision,
                weights=ckpt.weights,
                bias=ckpt.bias,
            )

        updated = self._log.save_checkpoint(
            reactor_no=reactor_no,
            version_id=version_id,
            expected_revision=ckpt.revision,
            weights=new_w,
            bias=new_b,
            sample_count=max(0, ckpt.sample_count - 1),
            grad_digest=f"retract:{retraction_id[:12]}",
            now_s=now_s,
        )
        return RetractionResult(
            retraction_id=retraction_id,
            sample_id=sample_id,
            syrup_lot=syrup_lot,
            version_id=version_id,
            applied=True,
            already_retracted=False,
            checkpoint_revision=updated.revision,
            weights=updated.weights,
            bias=updated.bias,
        )

    def execute_rollback(self, target_version_id: str, reason: str = "operator_rollback") -> RollbackReport:
        """Atomically roll back active process version and invalidate stale accumulators."""
        prev_id, active_ver = self._log.rollback_version(target_version_id=target_version_id, reason=reason)
        invalidated = self._stepper.invalidate_version_buffers(prev_id) if prev_id else 0
        return RollbackReport(
            previous_version_id=prev_id,
            active_version_id=active_ver.version_id,
            invalidated_buffers=invalidated,
            reason=reason,
        )
