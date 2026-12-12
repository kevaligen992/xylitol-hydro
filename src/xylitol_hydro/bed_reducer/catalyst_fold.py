"""Internal canonical-key and exact-decimal associative gradient folding kernel."""

from __future__ import annotations

import hashlib
import math
from decimal import ROUND_HALF_EVEN, Decimal, localcontext
from typing import Sequence

from ..sugar_scaler.contracts import ScaledShard, ScaledSyrupRow
from .contracts import BedWeightVector, ReducedGradient, ShardGradientPacket

FOLD_PREC = 34
QUANT = Decimal("0.000000000000000001")
HALF = Decimal("0.5")


def _q(val: Decimal) -> Decimal:
    return val.quantize(QUANT, rounding=ROUND_HALF_EVEN)


def _dec(val: float | str) -> Decimal:
    return Decimal(val) if isinstance(val, str) else Decimal(repr(float(val)))


def compute_row_gradient_exact(
    row: ScaledSyrupRow,
    params: BedWeightVector,
) -> tuple[tuple[Decimal, Decimal, Decimal, Decimal], Decimal, Decimal]:
    """Compute exact per-sample linear residual gradient; masked rows yield strict zero."""
    if row.mask <= 0.0:
        zero = Decimal("0")
        return (zero, zero, zero, zero), zero, zero

    with localcontext() as ctx:
        ctx.prec = FOLD_PREC
        w = [_dec(v) for v in params.weights]
        b = _dec(params.bias)
        x = [_dec(v) for v in row.features_exact]
        y = _dec(row.target_exact)
        pred = b + w[0] * x[0] + w[1] * x[1] + w[2] * x[2] + w[3] * x[3]
        err = pred - y
        gw = tuple(_q(err * xj) for xj in x)
        gb = _q(err)
        loss = _q(HALF * err * err)
        return (gw[0], gw[1], gw[2], gw[3]), gb, loss


def compute_shard_packet(
    shard: ScaledShard,
    params: BedWeightVector,
    weight_factor: float = 1.0,
) -> ShardGradientPacket:
    """Fold a single scaled microbatch shard in canonical sample_id order."""
    ordered_rows = sorted(shard.rows, key=lambda item: item.sample_id)
    with localcontext() as ctx:
        ctx.prec = FOLD_PREC
        acc_w = [Decimal("0"), Decimal("0"), Decimal("0"), Decimal("0")]
        acc_b = Decimal("0")
        acc_loss = Decimal("0")
        acc_sugar = Decimal("0")
        acc_age = Decimal("0")
        valid_ids: list[str] = []
        masked = 0

        for row in ordered_rows:
            if row.mask <= 0.0:
                masked += 1
                continue
            gw, gb, loss = compute_row_gradient_exact(row, params)
            for idx in range(4):
                acc_w[idx] += gw[idx]
            acc_b += gb
            acc_loss += loss
            acc_sugar += _q(_dec(row.raw_sugar_ppm))
            acc_age += _q(_dec(row.raney_age_h))
            valid_ids.append(row.sample_id)

        valid_n = len(valid_ids)
        mean_sugar = float(acc_sugar / Decimal(valid_n)) if valid_n > 0 else 0.0
        mean_age = float(acc_age / Decimal(valid_n)) if valid_n > 0 else 0.0

    return ShardGradientPacket(
        shard_id=shard.shard_id,
        reactor_no=shard.reactor_no,
        bed_zone=shard.bed_zone,
        version_id=shard.version_id,
        valid_count=valid_n,
        masked_count=masked,
        grad_w_sum=(
            format(acc_w[0], "f"),
            format(acc_w[1], "f"),
            format(acc_w[2], "f"),
            format(acc_w[3], "f"),
        ),
        grad_b_sum=format(acc_b, "f"),
        loss_sum=format(acc_loss, "f"),
        mean_sugar_ppm=mean_sugar,
        mean_raney_age_h=mean_age,
        sample_ids=tuple(valid_ids),
        weight_factor=float(weight_factor),
    )


def fold_gradient_packets(
    packets: Sequence[ShardGradientPacket],
    version_id: str,
) -> ReducedGradient:
    """Associatively combine shard gradient packets into a batch-invariant summary."""
    ordered = sorted(packets, key=lambda pkt: (pkt.sample_ids, pkt.shard_id))
    with localcontext() as ctx:
        ctx.prec = FOLD_PREC
        sum_w = [Decimal("0"), Decimal("0"), Decimal("0"), Decimal("0")]
        sum_b = Decimal("0")
        sum_loss = Decimal("0")
        weighted_sugar = Decimal("0")
        weighted_age = Decimal("0")
        total_valid = 0
        total_masked = 0
        active_shards = 0

        for pkt in ordered:
            if pkt.version_id != version_id:
                raise ValueError(
                    f"Packet version '{pkt.version_id}' mismatches reduction target '{version_id}'"
                )
            total_masked += pkt.masked_count
            if pkt.weight_factor <= 0.0 or pkt.valid_count <= 0:
                continue
            factor = _dec(pkt.weight_factor)
            active_shards += 1
            total_valid += pkt.valid_count
            for idx in range(4):
                sum_w[idx] += _dec(pkt.grad_w_sum[idx]) * factor
            sum_b += _dec(pkt.grad_b_sum) * factor
            sum_loss += _dec(pkt.loss_sum) * factor
            weighted_sugar += _dec(pkt.mean_sugar_ppm) * Decimal(pkt.valid_count)
            weighted_age += _dec(pkt.mean_raney_age_h) * Decimal(pkt.valid_count)

        if total_valid > 0:
            denom = Decimal(total_valid)
            mean_w_dec = [_q(v / denom) for v in sum_w]
            mean_b_dec = _q(sum_b / denom)
            mean_loss_dec = _q(sum_loss / denom)
            mean_sugar = float(_q(weighted_sugar / denom))
            mean_age = float(_q(weighted_age / denom))
        else:
            mean_w_dec = [Decimal("0")] * 4
            mean_b_dec = Decimal("0")
            mean_loss_dec = Decimal("0")
            mean_sugar = 0.0
            mean_age = 0.0

        sq_norm = sum((v * v for v in mean_w_dec), Decimal("0")) + mean_b_dec * mean_b_dec
        grad_norm = math.sqrt(float(sq_norm)) if sq_norm > 0 else 0.0

        digest_src = "|".join(
            [
                version_id,
                str(total_valid),
                *(format(v, "f") for v in mean_w_dec),
                format(mean_b_dec, "f"),
            ]
        )
        digest = hashlib.sha256(digest_src.encode("utf-8")).hexdigest()[:16]

    return ReducedGradient(
        version_id=version_id,
        valid_count=total_valid,
        masked_count=total_masked,
        shard_count=active_shards,
        grad_w_sum=(
            format(sum_w[0], "f"),
            format(sum_w[1], "f"),
            format(sum_w[2], "f"),
            format(sum_w[3], "f"),
        ),
        grad_b_sum=format(sum_b, "f"),
        loss_sum=format(sum_loss, "f"),
        mean_grad_w=(
            float(mean_w_dec[0]),
            float(mean_w_dec[1]),
            float(mean_w_dec[2]),
            float(mean_w_dec[3]),
        ),
        mean_grad_b=float(mean_b_dec),
        mean_loss=float(mean_loss_dec),
        mean_sugar_ppm=mean_sugar,
        mean_raney_age_h=mean_age,
        grad_l2_norm=grad_norm,
        digest=digest,
    )
