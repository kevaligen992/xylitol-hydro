"""Internal cancellation-safe normalization and titration fault sentinel kernel."""

from __future__ import annotations

import math
from decimal import Decimal, localcontext
from typing import Sequence

from ..syrup_ingester.contracts import SyrupSample
from .contracts import FEATURE_NAMES, BrixScaleProfile, FeatureMoment, ScaledSyrupRow

SENTINEL_CODES = frozenset({"FAULT_DRIFT", "FAULT_SATURATED", "NO_SIGNAL", "SENSOR_ERR"})
SENTINEL_VALUES = (-999.0, -9999.0, 999999.0)
MIN_STD_FLOOR = Decimal("1e-12")
SCALE_PREC = 28


def _is_sentinel_number(value: float) -> bool:
    if not math.isfinite(value):
        return True
    for sentinel in SENTINEL_VALUES:
        if math.isclose(value, sentinel, rel_tol=0.0, abs_tol=1e-9):
            return True
    return False


def detect_sample_fault(sample: SyrupSample, valve_mask: float = 1.0) -> str:
    """Return empty string for valid sample, otherwise explicit isolation reason."""
    if not sample.valve_open or valve_mask <= 0.0:
        return "closed_valve_pad"
    if sample.titrator_code != "OK" or sample.titrator_code in SENTINEL_CODES:
        return f"titrator_fault:{sample.titrator_code}"
    values = (
        sample.h2_mpa,
        sample.brix_pct,
        sample.bed_temp_c,
        sample.feed_ph,
        sample.raney_age_h,
        sample.reducing_sugar_ppm,
    )
    for idx, val in enumerate(values):
        if _is_sentinel_number(val):
            return f"sentinel_value:field_{idx}"
    if sample.reducing_sugar_ppm < 0.0:
        return "negative_sugar_reading"
    if sample.raney_age_h < 0.0:
        return "negative_catalyst_age"
    return ""


def _dec(value: float) -> Decimal:
    return Decimal(repr(float(value)))


def compute_shifted_moment(name: str, values: Sequence[float]) -> FeatureMoment:
    """Compute shift-invariant mean and std in 28-digit Decimal to eliminate cancellation."""
    n = len(values)
    if n == 0:
        return FeatureMoment(name=name, mean_str="0", std_str="1", is_constant=True, valid_count=0)

    with localcontext() as ctx:
        ctx.prec = SCALE_PREC
        dec_vals = [_dec(v) for v in values]
        anchor = dec_vals[0]
        shifted = [v - anchor for v in dec_vals]
        n_dec = Decimal(n)
        sum_s = sum(shifted, Decimal("0"))
        mean_s = sum_s / n_dec
        mean_abs = anchor + mean_s
        sq_diff = sum(((s - mean_s) * (s - mean_s) for s in shifted), Decimal("0"))
        variance = sq_diff / n_dec
        if variance <= Decimal("0"):
            return FeatureMoment(
                name=name,
                mean_str=format(mean_abs, "f"),
                std_str="1",
                is_constant=True,
                valid_count=n,
            )
        std_val = variance.sqrt()
        if std_val < MIN_STD_FLOOR:
            return FeatureMoment(
                name=name,
                mean_str=format(mean_abs, "f"),
                std_str="1",
                is_constant=True,
                valid_count=n,
            )
        return FeatureMoment(
            name=name,
            mean_str=format(mean_abs, "f"),
            std_str=format(std_val, "f"),
            is_constant=False,
            valid_count=n,
        )


def fit_scale_profile(samples: Sequence[SyrupSample], version_id: str) -> BrixScaleProfile:
    """Fit version-bound feature & target moments strictly over clean active samples."""
    clean: list[SyrupSample] = []
    fault_count = 0
    for sample in sorted(samples, key=lambda item: item.sample_id):
        reason = detect_sample_fault(sample, 1.0 if sample.valve_open else 0.0)
        if reason:
            if reason != "closed_valve_pad":
                fault_count += 1
            continue
        clean.append(sample)

    h2_m = compute_shifted_moment(FEATURE_NAMES[0], [s.h2_mpa for s in clean])
    brix_m = compute_shifted_moment(FEATURE_NAMES[1], [s.brix_pct for s in clean])
    temp_m = compute_shifted_moment(FEATURE_NAMES[2], [s.bed_temp_c for s in clean])
    ph_m = compute_shifted_moment(FEATURE_NAMES[3], [s.feed_ph for s in clean])
    target_m = compute_shifted_moment("reducing_sugar_ppm", [s.reducing_sugar_ppm for s in clean])

    return BrixScaleProfile(
        version_id=version_id,
        feature_moments=(h2_m, brix_m, temp_m, ph_m),
        target_mean_str=target_m.mean_str,
        target_std_str=target_m.std_str,
        valid_sample_count=len(clean),
        quarantined_fault_count=fault_count,
    )


def scale_single_sample(
    sample: SyrupSample,
    profile: BrixScaleProfile,
    valve_mask: float,
) -> ScaledSyrupRow:
    """Normalize a single sample; masked or faulted rows receive exact zero contribution."""
    reason = detect_sample_fault(sample, valve_mask)
    if reason:
        return ScaledSyrupRow(
            sample_id=sample.sample_id,
            syrup_lot=sample.syrup_lot,
            reactor_no=sample.reactor_no,
            bed_zone=sample.bed_zone,
            raney_age_h=0.0,
            raw_sugar_ppm=0.0,
            features=(0.0, 0.0, 0.0, 0.0),
            features_exact=("0", "0", "0", "0"),
            target=0.0,
            target_exact="0",
            mask=0.0,
            fault_reason=reason,
        )

    raw_feats = (sample.h2_mpa, sample.brix_pct, sample.bed_temp_c, sample.feed_ph)
    with localcontext() as ctx:
        ctx.prec = SCALE_PREC
        exact_feats: list[str] = []
        float_feats: list[float] = []
        for raw_val, moment in zip(raw_feats, profile.feature_moments):
            if moment.is_constant:
                scaled = Decimal("0")
            else:
                scaled = (_dec(raw_val) - Decimal(moment.mean_str)) / Decimal(moment.std_str)
            exact_feats.append(format(scaled, "f"))
            float_feats.append(float(scaled))

        t_std = Decimal(profile.target_std_str)
        if t_std < MIN_STD_FLOOR:
            scaled_t = Decimal("0")
        else:
            scaled_t = (_dec(sample.reducing_sugar_ppm) - Decimal(profile.target_mean_str)) / t_std

    return ScaledSyrupRow(
        sample_id=sample.sample_id,
        syrup_lot=sample.syrup_lot,
        reactor_no=sample.reactor_no,
        bed_zone=sample.bed_zone,
        raney_age_h=float(sample.raney_age_h),
        raw_sugar_ppm=float(sample.reducing_sugar_ppm),
        features=(float_feats[0], float_feats[1], float_feats[2], float_feats[3]),
        features_exact=(exact_feats[0], exact_feats[1], exact_feats[2], exact_feats[3]),
        target=float(scaled_t),
        target_exact=format(scaled_t, "f"),
        mask=1.0,
        fault_reason="",
    )
