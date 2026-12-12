"""Internal Raney-nickel aging schedule, global L2 gradient clip, and Decimal weight update."""

from __future__ import annotations

from decimal import ROUND_HALF_EVEN, Decimal, localcontext

from ..bed_reducer.contracts import BedWeightVector, ReducedGradient
from .contracts import StepScheduleConfig

STEP_PREC = 34
QUANT = Decimal("0.000000000000000001")


def _dec(val: float | str) -> Decimal:
    return Decimal(val) if isinstance(val, str) else Decimal(repr(float(val)))


def _q(val: Decimal) -> Decimal:
    return val.quantize(QUANT, rounding=ROUND_HALF_EVEN)


def compute_raney_effective_lr(mean_raney_age_h: float, config: StepScheduleConfig) -> float:
    """Monotonically decay step size as Raney nickel catalyst operating hours increase."""
    age = max(0.0, float(mean_raney_age_h))
    with localcontext() as ctx:
        ctx.prec = STEP_PREC
        denom = Decimal("1") + _dec(config.age_decay_rate) * (_dec(age) / _dec(config.age_reference_h))
        lr = _dec(config.base_lr) / denom
        floor = _dec(config.min_lr)
        eff = lr if lr >= floor else floor
        return float(_q(eff))


def clip_global_gradient(
    reduced: ReducedGradient,
    max_grad_norm: float,
) -> tuple[tuple[Decimal, Decimal, Decimal, Decimal], Decimal, float, float, bool]:
    """Apply L2 norm clipping once over the globally reduced mean gradient."""
    with localcontext() as ctx:
        ctx.prec = STEP_PREC
        if reduced.valid_count <= 0:
            zero = Decimal("0")
            return (zero, zero, zero, zero), zero, 0.0, 0.0, False

        denom = Decimal(reduced.valid_count)
        gw = [_q(_dec(v) / denom) for v in reduced.grad_w_sum]
        gb = _q(_dec(reduced.grad_b_sum) / denom)
        sq = sum((v * v for v in gw), Decimal("0")) + gb * gb
        raw_norm = sq.sqrt() if sq > Decimal("0") else Decimal("0")
        cap = _dec(max_grad_norm)

        if raw_norm > cap and raw_norm > Decimal("0"):
            scale = cap / raw_norm
            gw_clipped = [_q(v * scale) for v in gw]
            gb_clipped = _q(gb * scale)
            sq_c = sum((v * v for v in gw_clipped), Decimal("0")) + gb_clipped * gb_clipped
            clipped_norm = sq_c.sqrt() if sq_c > Decimal("0") else Decimal("0")
            return (
                (gw_clipped[0], gw_clipped[1], gw_clipped[2], gw_clipped[3]),
                gb_clipped,
                float(_q(raw_norm)),
                float(_q(clipped_norm)),
                True,
            )

        return (
            (gw[0], gw[1], gw[2], gw[3]),
            gb,
            float(_q(raw_norm)),
            float(_q(raw_norm)),
            False,
        )


def apply_gradient_step(
    params: BedWeightVector,
    reduced: ReducedGradient,
    config: StepScheduleConfig,
) -> tuple[BedWeightVector, float, float, float, bool]:
    """Compute next weight vector using global-clipped gradient and Raney-nickel lr."""
    eff_lr = compute_raney_effective_lr(reduced.mean_raney_age_h, config)
    gw, gb, raw_norm, clipped_norm, was_clipped = clip_global_gradient(
        reduced=reduced,
        max_grad_norm=config.max_grad_norm,
    )
    if reduced.valid_count <= 0:
        return params, eff_lr, raw_norm, clipped_norm, was_clipped

    with localcontext() as ctx:
        ctx.prec = STEP_PREC
        lr_d = _dec(eff_lr)
        wd_d = _dec(config.l2_weight_decay)
        next_w: list[float] = []
        for idx in range(4):
            w_old = _dec(params.weights[idx])
            w_new = _q(w_old - lr_d * (gw[idx] + wd_d * w_old))
            next_w.append(float(w_new))
        b_old = _dec(params.bias)
        b_new = float(_q(b_old - lr_d * gb))

    updated = BedWeightVector(
        weights=(next_w[0], next_w[1], next_w[2], next_w[3]),
        bias=b_new,
    )
    return updated, eff_lr, raw_norm, clipped_norm, was_clipped
