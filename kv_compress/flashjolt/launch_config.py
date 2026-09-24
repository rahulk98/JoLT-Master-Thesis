from __future__ import annotations

import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)

try:
    import torch

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


A100_SHARED_MEM_LIMIT_BYTES = 166912

_FP32_BYTES = 4

_DEFAULT_RANK_CAP = 32
_DEFAULT_BLOCK_DI = 32
_DEFAULT_BLOCK_T = 32

_DEFAULT_NUM_STAGES = 2


def _next_pow2(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


def _rank_block(rank: int, cap: int) -> int:
    return min(cap, max(16, _next_pow2(rank)))


@dataclass(frozen=True)
class KernelShapeParams:
    token_rank_k: int
    feature_rank_k: int
    token_rank_v: int
    head_dim: int
    n_rep: int


@dataclass(frozen=True)
class LaunchConfig:
    block_t: int
    rank_cap: int
    block_di: int
    num_stages: int
    shape: KernelShapeParams

    @property
    def block_rk(self) -> int:
        return _rank_block(self.shape.token_rank_k, self.rank_cap)

    @property
    def block_fk(self) -> int:
        return _rank_block(self.shape.feature_rank_k, self.rank_cap)

    @property
    def block_d(self) -> int:
        return max(16, _next_pow2(self.shape.head_dim))

    @property
    def block_h(self) -> int:
        return max(16, _next_pow2(self.shape.n_rep))

    @property
    def block_di_eff(self) -> int:
        return min(self.block_di, self.block_d)

    @property
    def block_rv_full(self) -> int:
        return max(16, _next_pow2(self.shape.token_rank_v))


def estimate_shared_mem_bytes(config: LaunchConfig) -> int:
    bt, bd, bh = config.block_t, config.block_d, config.block_h
    brk, bfk = config.block_rk, config.block_fk
    bdi = config.block_di_eff
    brv = config.block_rv_full

    pipelined_elems = (
        bt * brk
        + brk * bfk
    )
    single_buffered_elems = (
        2 * bd * bfk
        + 3 * bdi * bd
        + 2 * bt * bd
        + bt * brv
        + bh * bt
    )
    total_elems = config.num_stages * pipelined_elems + single_buffered_elems
    return total_elems * _FP32_BYTES


_DEFAULT_LADDER: tuple[tuple[int, int, int, int], ...] = (
    (_DEFAULT_NUM_STAGES, _DEFAULT_RANK_CAP, _DEFAULT_BLOCK_DI, _DEFAULT_BLOCK_T),
    (1, _DEFAULT_RANK_CAP, _DEFAULT_BLOCK_DI, _DEFAULT_BLOCK_T),
    (1, _DEFAULT_RANK_CAP, _DEFAULT_BLOCK_DI, 16),
    (1, 16, _DEFAULT_BLOCK_DI, 16),
    (1, 16, 16, 16),
)


@dataclass(frozen=True)
class SelectedLaunchConfig:
    config: LaunchConfig
    estimated_bytes: int
    limit_bytes: int
    rung_index: int


def select_launch_config(
    shape: KernelShapeParams,
    limit_bytes: int,
    ladder: tuple[tuple[int, int, int, int], ...] = _DEFAULT_LADDER,
) -> SelectedLaunchConfig:
    if not ladder:
        raise RuntimeError("empty launch-config ladder")
    last_config: LaunchConfig | None = None
    last_bytes: int | None = None
    for rung_index, (num_stages, rank_cap, block_di, block_t) in enumerate(ladder):
        config = LaunchConfig(
            block_t=block_t,
            rank_cap=rank_cap,
            block_di=block_di,
            num_stages=num_stages,
            shape=shape,
        )
        needed = estimate_shared_mem_bytes(config)
        logger.info(
            "flashjolt fused-decode launch-config rung %d: num_stages=%d rank_cap=%d "
            "block_di=%d block_t=%d -> estimated %d bytes (limit %d bytes)",
            rung_index, num_stages, rank_cap, block_di, block_t, needed, limit_bytes,
        )
        if needed <= limit_bytes:
            return SelectedLaunchConfig(
                config=config, estimated_bytes=needed, limit_bytes=limit_bytes, rung_index=rung_index,
            )
        last_config, last_bytes = config, needed

    raise RuntimeError(
        f"no launch configuration in the {len(ladder)}-rung ladder fits the "
        f"device's shared-memory limit ({limit_bytes} bytes); smallest rung "
        f"needs {last_bytes} bytes"
    )


@dataclass(frozen=True)
class ReduceKernelShapeParams:
    token_rank_v: int
    feature_rank_v: int
    head_dim: int
    n_rep: int


@dataclass(frozen=True)
class ReduceLaunchConfig:
    num_stages: int
    feature_rank_cap: int
    shape: ReduceKernelShapeParams

    @property
    def block_rv_full(self) -> int:
        return max(16, _next_pow2(self.shape.token_rank_v))

    @property
    def block_fv(self) -> int:
        return _rank_block(self.shape.feature_rank_v, self.feature_rank_cap)

    @property
    def block_d(self) -> int:
        return max(16, _next_pow2(self.shape.head_dim))

    @property
    def block_h(self) -> int:
        return max(16, _next_pow2(self.shape.n_rep))


def estimate_reduce_shared_mem_bytes(config: ReduceLaunchConfig) -> int:
    brv = config.block_rv_full
    bfv = config.block_fv
    bd = config.block_d
    bh = config.block_h

    pipelined_elems = (
        brv * bfv
        + bd * bfv
    )
    single_buffered_elems = (
        bh * brv
        + bh * bfv
    )
    total_elems = config.num_stages * pipelined_elems + single_buffered_elems
    return total_elems * _FP32_BYTES


_DEFAULT_REDUCE_LADDER: tuple[tuple[int, int], ...] = (
    (_DEFAULT_NUM_STAGES, _DEFAULT_RANK_CAP),
    (1, _DEFAULT_RANK_CAP),
    (1, 16),
)


@dataclass(frozen=True)
class SelectedReduceLaunchConfig:
    config: ReduceLaunchConfig
    estimated_bytes: int
    limit_bytes: int
    rung_index: int


def select_reduce_launch_config(
    shape: ReduceKernelShapeParams,
    limit_bytes: int,
    ladder: tuple[tuple[int, int], ...] = _DEFAULT_REDUCE_LADDER,
) -> SelectedReduceLaunchConfig:
    if not ladder:
        raise RuntimeError("empty launch-config ladder")
    last_config: ReduceLaunchConfig | None = None
    last_bytes: int | None = None
    for rung_index, (num_stages, feature_rank_cap) in enumerate(ladder):
        config = ReduceLaunchConfig(
            num_stages=num_stages,
            feature_rank_cap=feature_rank_cap,
            shape=shape,
        )
        needed = estimate_reduce_shared_mem_bytes(config)
        logger.info(
            "flashjolt fused-decode REDUCE launch-config rung %d: num_stages=%d "
            "feature_rank_cap=%d -> estimated %d bytes (limit %d bytes)",
            rung_index, num_stages, feature_rank_cap, needed, limit_bytes,
        )
        if needed <= limit_bytes:
            return SelectedReduceLaunchConfig(
                config=config, estimated_bytes=needed, limit_bytes=limit_bytes, rung_index=rung_index,
            )
        last_config, last_bytes = config, needed

    raise RuntimeError(
        f"no launch configuration in the {len(ladder)}-rung reduce ladder "
        f"fits the device's shared-memory limit ({limit_bytes} bytes); "
        f"smallest rung needs {last_bytes} bytes"
    )


def query_device_shared_mem_limit(device: "torch.device") -> int:
    if TORCH_AVAILABLE and torch.cuda.is_available():
        try:
            props = torch.cuda.get_device_properties(device)
            limit = getattr(props, "shared_memory_per_block_optin", None)
            if limit:
                return int(limit)
        except Exception:
            logger.warning(
                "flashjolt: failed to query the device's shared-memory limit; "
                "falling back to the documented A100 constant (%d bytes)",
                A100_SHARED_MEM_LIMIT_BYTES,
                exc_info=True,
            )
    return A100_SHARED_MEM_LIMIT_BYTES
