"""Public service facade for version-safe microbatch accumulation and checkpoint stepping."""

from __future__ import annotations

from typing import Sequence

from ..bed_reducer.contracts import BedWeightVector, ShardGradientPacket
from ..bed_reducer.service import BedReducerService
from ..reactor_log.contracts import VersionMismatchError
from ..reactor_log.service import ReactorLogService
from .contracts import AccumulationBuffer, StepOutcome, StepScheduleConfig
from .hydro_accum import apply_gradient_step


class NickelStepperService:
    """Accumulates microbatch packets and commits globally clipped updates to SQLite WAL."""

    def __init__(
        self,
        log_service: ReactorLogService,
        reducer: BedReducerService | None = None,
    ) -> None:
        self._log = log_service
        self._reducer = reducer or BedReducerService()
        self._buffers: dict[tuple[str, str], AccumulationBuffer] = {}

    def open_buffer(self, reactor_no: str, version_id: str) -> AccumulationBuffer:
        self._log.assert_active_version(version_id)
        key = (reactor_no, version_id)
        buf = AccumulationBuffer(reactor_no=reactor_no, version_id=version_id)
        self._buffers[key] = buf
        return buf

    def accumulate_packet(
        self,
        buffer: AccumulationBuffer,
        packet: ShardGradientPacket,
    ) -> AccumulationBuffer:
        if buffer.invalidated:
            raise VersionMismatchError(
                f"AccumulationBuffer for {buffer.reactor_no}@{buffer.version_id} has been invalidated"
            )
        self._log.assert_active_version(buffer.version_id)
        if packet.version_id != buffer.version_id:
            raise VersionMismatchError(
                f"Stale packet version '{packet.version_id}' rejected by buffer '{buffer.version_id}'"
            )
        buffer.packets.append(packet)
        return buffer

    def invalidate_version_buffers(self, version_id: str) -> int:
        """Invalidate and clear all open accumulators bound to a rolled-back version."""
        cleared = 0
        for (reactor_no, buf_ver), buf in list(self._buffers.items()):
            if buf_ver == version_id:
                buf.packets.clear()
                buf.invalidated = True
                del self._buffers[(reactor_no, buf_ver)]
                cleared += 1
        return cleared

    def commit_buffer(
        self,
        buffer: AccumulationBuffer,
        batch_key: str,
        config: StepScheduleConfig | None = None,
        now_s: int | None = None,
    ) -> StepOutcome:
        if buffer.invalidated:
            raise VersionMismatchError(
                f"Cannot commit invalidated buffer for {buffer.reactor_no}@{buffer.version_id}"
            )
        active = self._log.assert_active_version(buffer.version_id)

        existing = self._log.get_batch_receipt(batch_key)
        if existing is not None:
            ckpt = self._log.load_checkpoint(existing.reactor_no, existing.version_id)
            return StepOutcome(
                batch_key=existing.batch_key,
                reactor_no=existing.reactor_no,
                version_id=existing.version_id,
                checkpoint_revision=existing.checkpoint_revision,
                valid_samples=existing.valid_samples,
                effective_lr=0.0,
                raw_grad_norm=0.0,
                clipped_grad_norm=0.0,
                was_clipped=False,
                weights=ckpt.weights,
                bias=ckpt.bias,
                mean_loss=0.0,
                grad_digest=existing.grad_digest,
                replayed=True,
            )

        effective_cfg = config or StepScheduleConfig(
            base_lr=active.base_lr,
            max_grad_norm=active.max_grad_norm,
        )
        reduced = self._reducer.reduce_packets(buffer.packets, version_id=buffer.version_id)
        ckpt = self._log.load_checkpoint(buffer.reactor_no, buffer.version_id)
        current_params = BedWeightVector(weights=ckpt.weights, bias=ckpt.bias)

        next_params, eff_lr, raw_norm, clipped_norm, was_clipped = apply_gradient_step(
            params=current_params,
            reduced=reduced,
            config=effective_cfg,
        )
        saved = self._log.save_checkpoint(
            reactor_no=buffer.reactor_no,
            version_id=buffer.version_id,
            expected_revision=ckpt.revision,
            weights=next_params.weights,
            bias=next_params.bias,
            sample_count=ckpt.sample_count + reduced.valid_count,
            grad_digest=reduced.digest,
            now_s=now_s,
        )
        self._log.record_batch_commit(
            batch_key=batch_key,
            reactor_no=buffer.reactor_no,
            version_id=buffer.version_id,
            checkpoint_revision=saved.revision,
            valid_samples=reduced.valid_count,
            grad_digest=reduced.digest,
            now_s=now_s,
        )
        buffer.packets.clear()
        return StepOutcome(
            batch_key=batch_key,
            reactor_no=buffer.reactor_no,
            version_id=buffer.version_id,
            checkpoint_revision=saved.revision,
            valid_samples=reduced.valid_count,
            effective_lr=eff_lr,
            raw_grad_norm=raw_norm,
            clipped_grad_norm=clipped_norm,
            was_clipped=was_clipped,
            weights=saved.weights,
            bias=saved.bias,
            mean_loss=reduced.mean_loss,
            grad_digest=reduced.digest,
            replayed=False,
        )

    def step_packets(
        self,
        reactor_no: str,
        version_id: str,
        batch_key: str,
        packets: Sequence[ShardGradientPacket],
        config: StepScheduleConfig | None = None,
        now_s: int | None = None,
    ) -> StepOutcome:
        buf = self.open_buffer(reactor_no=reactor_no, version_id=version_id)
        for pkt in packets:
            self.accumulate_packet(buf, pkt)
        return self.commit_buffer(buffer=buf, batch_key=batch_key, config=config, now_s=now_s)
