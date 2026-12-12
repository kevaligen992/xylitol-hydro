"""Public service facade for hydrogenation syrup feature scaling and fault isolation."""

from __future__ import annotations

from typing import Sequence

from ..reactor_log.contracts import ProcessVersion, VersionMismatchError
from ..syrup_ingester.contracts import MicroBatchShard, SyrupSample
from .brix_norm import fit_scale_profile, scale_single_sample
from .contracts import BrixScaleProfile, ScaledShard, ScaledSyrupRow


class SugarScalerService:
    """Fits version-bound scaling profiles and normalizes microbatch shards safely."""

    def fit_profile(
        self,
        samples: Sequence[SyrupSample],
        version: ProcessVersion | str,
    ) -> BrixScaleProfile:
        version_id = version.version_id if isinstance(version, ProcessVersion) else str(version)
        return fit_scale_profile(samples=samples, version_id=version_id)

    def transform_shard(
        self,
        shard: MicroBatchShard,
        profile: BrixScaleProfile,
        expected_version_id: str | None = None,
    ) -> ScaledShard:
        if expected_version_id is not None and profile.version_id != expected_version_id:
            raise VersionMismatchError(
                f"Scaler profile version '{profile.version_id}' does not match '{expected_version_id}'"
            )
        rows: list[ScaledSyrupRow] = []
        valid_count = 0
        masked_count = 0
        fault_count = 0
        for sample, mask in zip(shard.samples, shard.valve_mask):
            row = scale_single_sample(sample=sample, profile=profile, valve_mask=mask)
            rows.append(row)
            if row.mask > 0.0:
                valid_count += 1
            else:
                masked_count += 1
                if row.fault_reason and row.fault_reason != "closed_valve_pad":
                    fault_count += 1
        return ScaledShard(
            shard_id=shard.shard_id,
            reactor_no=shard.reactor_no,
            bed_zone=shard.bed_zone,
            version_id=profile.version_id,
            rows=tuple(rows),
            valid_count=valid_count,
            masked_count=masked_count,
            fault_count=fault_count,
        )

    def transform_shards(
        self,
        shards: Sequence[MicroBatchShard],
        profile: BrixScaleProfile,
        expected_version_id: str | None = None,
    ) -> list[ScaledShard]:
        return [
            self.transform_shard(shard=shard, profile=profile, expected_version_id=expected_version_id)
            for shard in shards
        ]
