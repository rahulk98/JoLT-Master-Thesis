from __future__ import annotations

import torch

from kv_compress.decompositions.tucker2_partial_lowrank import (
    Tucker2PartialMode2LowRank,
    resolve_q_cap,
)

from .registry import register
from .tucker_jl_joint import TuckerJLJointCompressor


class TuckerJointFastCompressor(TuckerJLJointCompressor):
    name = "tucker_joint_fast"

    def __init__(
        self,
        residual_seed: int = 0,
        q_cap: int | None = None,
        *,
        quant_bits: int | None = None,
    ):
        super().__init__(residual_seed, quant_bits=quant_bits)
        self.q_cap_override = None if q_cap is None else int(q_cap)

    def _decomposition(self, target_ratio: float, k_stacks: list[torch.Tensor]):
        seq_len = int(k_stacks[0].shape[-2]) if k_stacks else None
        q_cap = resolve_q_cap(
            float(target_ratio), override=self.q_cap_override, seq_len=seq_len
        )
        return Tucker2PartialMode2LowRank(q_cap=q_cap), int(q_cap)


@register("tucker_joint_fast")
def _make() -> TuckerJointFastCompressor:
    return TuckerJointFastCompressor()
