"""Internal arbiter for reducing-sugar drift, poisoned bed quarantine, and late retraction."""

from __future__ import annotations

import math
from dataclasses import replace
from decimal import ROUND_HALF_EVEN, Decimal, localcontext
from typing import Sequence

from ..bed_reducer.contracts import ShardGradientPacket
from .contracts import DriftPolicy, DriftVerdict, ShardHealthDecision

GUARD_PREC = 34
QUANT = Decimal("0.000000000000000001")


def _dec(val: float | str) -> Decimal:
    return Decimal(val) if isinstance(val, str) else Decimal(repr(float(val)))


def _q(val: Decimal) -> Decimal:
    return val.quantize(QUANT, rounding=ROUND_HALF_EVEN)


def packet_mean_grad_norm(packet: ShardGradientPacket) -> float:
    if packet.valid_count <= 0:
        return 0.0
    with localcontext() as ctx:
        ctx.prec = GUARD_PREC
        denom = Decimal(packet.valid_count)
        gw = [_dec(v) / denom for v in packet.grad_w_sum]
        gb = _dec(packet.grad_b_sum) / denom
        sq = sum((v * v for v in gw), Decimal("0")) + gb * gb
        return math.sqrt(float(sq)) if sq > 0 else 0.0


def evaluate_batch_drift(
    baseline_sugar_ppm: float,
    current_sugar_ppm: float,
    policy: DriftPolicy,
) -> DriftVerdict:
    """Compare batch reducing sugar residual against target baseline."""
    drift = round(float(current_sugar_ppm) - float(baseline_sugar_ppm), 6)
    abs_drift = abs(drift)
    if abs_drift >= policy.block_drift_ppm:
        return DriftVerdict(
            "BLOCK", float(baseline_sugar_ppm), float(current_sugar_ppm), drift,
            f"reducing_sugar_drift_exceeds_block_limit:{abs_drift:.1f}>={policy.block_drift_ppm:.1f}",
        )
    if abs_drift >= policy.alert_drift_ppm:
        return DriftVerdict(
            "ALERT", float(baseline_sugar_ppm), float(current_sugar_ppm), drift,
            f"reducing_sugar_drift_alert:{abs_drift:.1f}>={policy.alert_drift_ppm:.1f}",
        )
    return DriftVerdict("PASS", float(baseline_sugar_ppm), float(current_sugar_ppm), drift, "within_control_band")


def inspect_shard_health(
    packets: Sequence[ShardGradientPacket],
    policy: DriftPolicy,
) -> tuple[list[ShardGradientPacket], list[ShardHealthDecision]]:
    """Quarantine poisoned catalyst bed shards and down-weight borderline shards."""
    adjusted: list[ShardGradientPacket] = []
    decisions: list[ShardHealthDecision] = []

    for pkt in packets:
        gnorm = packet_mean_grad_norm(pkt)
        if pkt.valid_count == 0:
            decisions.append(ShardHealthDecision(pkt.shard_id, pkt.reactor_no, pkt.bed_zone, False, 0.0, 0.0, 0.0, "empty_or_all_masked"))
            adjusted.append(pkt)
        elif pkt.mean_sugar_ppm > policy.max_shard_sugar_ppm or gnorm > policy.max_shard_grad_norm:
            reason = (
                f"poisoned_bed_sugar:{pkt.mean_sugar_ppm:.1f}ppm"
                if pkt.mean_sugar_ppm > policy.max_shard_sugar_ppm
                else f"poisoned_bed_grad_spike:{gnorm:.3f}"
            )
            decisions.append(ShardHealthDecision(pkt.shard_id, pkt.reactor_no, pkt.bed_zone, True, 0.0, pkt.mean_sugar_ppm, gnorm, reason))
            adjusted.append(replace(pkt, weight_factor=0.0))
        elif pkt.mean_sugar_ppm > policy.max_shard_sugar_ppm * 0.85:
            factor = policy.degraded_weight_factor
            decisions.append(ShardHealthDecision(pkt.shard_id, pkt.reactor_no, pkt.bed_zone, False, factor, pkt.mean_sugar_ppm, gnorm, "elevated_sugar_downweighted"))
            adjusted.append(replace(pkt, weight_factor=factor))
        else:
            decisions.append(ShardHealthDecision(pkt.shard_id, pkt.reactor_no, pkt.bed_zone, False, pkt.weight_factor, pkt.mean_sugar_ppm, gnorm, "healthy_bed"))
            adjusted.append(pkt)

    return adjusted, decisions


def compute_retraction_compensation(
    current_weights: tuple[float, float, float, float],
    current_bias: float,
    sample_grad_w: tuple[float, float, float, float],
    sample_grad_b: float,
    effective_lr: float,
    batch_valid_count: int,
) -> tuple[tuple[float, float, float, float], float, tuple[float, float, float, float], float]:
    """Compute exact additive weight compensation that removes a retracted sample's step."""
    if batch_valid_count <= 0:
        raise ValueError("batch_valid_count must be positive for retraction")
    with localcontext() as ctx:
        ctx.prec = GUARD_PREC
        scale = _dec(effective_lr) / Decimal(batch_valid_count)
        delta_w = [_q(_dec(g) * scale) for g in sample_grad_w]
        delta_b = _q(_dec(sample_grad_b) * scale)
        new_w = [float(_q(_dec(w) + dw)) for w, dw in zip(current_weights, delta_w)]
        new_b = float(_q(_dec(current_bias) + delta_b))
    return (
        (new_w[0], new_w[1], new_w[2], new_w[3]),
        new_b,
        (float(delta_w[0]), float(delta_w[1]), float(delta_w[2]), float(delta_w[3])),
        float(delta_b),
    )
