from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CompressedCacheConfig:
    target_compression_ratio: float | None = 4.0
    memory_budget_bytes: int | None = None
    decomposition: str = "tucker2_partial_lowrank"
    allocation: str = "tucker+jl_joint"
    residual: str = "jl_rotated"
    q_cap: int | None = None
    grouping: str = "adaptive"
    alignment_source: str = "k_only"
    dtype_bytes: int = 2
    residual_seed: int = 0
    use_fused_decode: bool = False
    factor_storage_dtype: str = "bf16"

    def __post_init__(self) -> None:
        budgets = [self.target_compression_ratio, self.memory_budget_bytes]
        n_set = sum(b is not None for b in budgets)
        if n_set != 1:
            raise ValueError(
                "CompressedCacheConfig requires exactly one of "
                "(target_compression_ratio, memory_budget_bytes); "
                f"got {n_set} set."
            )
        if self.decomposition not in ("tucker2_partial", "tucker2_partial_lowrank"):
            raise ValueError(f"unknown decomposition {self.decomposition}")
        if self.q_cap is not None and int(self.q_cap) <= 0:
            raise ValueError(f"q_cap must be a positive int or None, got {self.q_cap!r}")

        if (
            self.decomposition == "tucker2_partial_lowrank"
            and self.memory_budget_bytes is not None
            and self.q_cap is None
        ):
            raise ValueError(
                "decomposition='tucker2_partial_lowrank' with a "
                "memory_budget_bytes target requires an explicit q_cap"
            )
        if self.allocation != "tucker+jl_joint":
            raise ValueError(f"unknown allocation {self.allocation}")
        if self.residual != "jl_rotated":
            raise ValueError(f"unknown residual {self.residual}")
        if self.alignment_source not in ("k_only", "v_only", "joint"):
            raise ValueError(f"unknown alignment_source {self.alignment_source}")
        if self.dtype_bytes not in (1, 2, 4):
            raise ValueError(f"unknown dtype_bytes {self.dtype_bytes}")
        if not isinstance(self.use_fused_decode, bool):
            raise ValueError(f"use_fused_decode must be a bool, got {self.use_fused_decode!r}")
        if self.factor_storage_dtype not in ("bf16", "fp32"):
            raise ValueError(f"unknown factor_storage_dtype {self.factor_storage_dtype}")

    def budget_mode(self) -> str:
        return "ratio" if self.target_compression_ratio is not None else "bytes"
