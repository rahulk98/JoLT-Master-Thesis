from __future__ import annotations

import logging
from dataclasses import dataclass

import torch

from . import launch_config
from . import reference as _reference
from .layout import (
    AttentionInputs,
    FactorizedKVGroup,
    GroupLayout,
    HeadMap,
    ResidualPayload,
    TuckerGroupFactors,
)
from .triton_unpack import TRITON_AVAILABLE, select_backend

logger = logging.getLogger(__name__)

if TRITON_AVAILABLE:
    import triton
    import triton.language as tl

    from .triton_unpack import _decode_lane

    @triton.jit
    def _reconstruct_kernel(
        token_factor_ptr, core_ptr, feature_factor_ptr,
        packed_ptr, scale_ptr, rotation_ptr,
        out_ptr,
        T, token_rank, feature_rank, head_dim, n_kv, slot,
        bits: tl.constexpr, vpb: tl.constexpr, HAS_RESIDUAL: tl.constexpr,
        BLOCK_T: tl.constexpr, BLOCK_R: tl.constexpr, BLOCK_F: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        pid_h = tl.program_id(0)
        pid_t = tl.program_id(1)

        t0 = pid_t * BLOCK_T
        t_offsets = t0 + tl.arange(0, BLOCK_T)
        t_mask = t_offsets < T

        d_offsets = tl.arange(0, BLOCK_D)
        d_mask = d_offsets < head_dim
        core_head_base = (slot * n_kv + pid_h) * token_rank * feature_rank

        low = tl.zeros((BLOCK_T, BLOCK_D), dtype=tl.float32)
        for f0 in range(0, feature_rank, BLOCK_F):
            f_offsets = f0 + tl.arange(0, BLOCK_F)
            f_mask = f_offsets < feature_rank

            mid = tl.zeros((BLOCK_T, BLOCK_F), dtype=tl.float32)
            for r0 in range(0, token_rank, BLOCK_R):
                r_offsets = r0 + tl.arange(0, BLOCK_R)
                r_mask = r_offsets < token_rank
                u_blk = tl.load(
                    token_factor_ptr + t_offsets[:, None] * token_rank + r_offsets[None, :],
                    mask=t_mask[:, None] & r_mask[None, :], other=0.0,
                ).to(tl.float32)
                core_blk = tl.load(
                    core_ptr + core_head_base + r_offsets[:, None] * feature_rank + f_offsets[None, :],
                    mask=r_mask[:, None] & f_mask[None, :], other=0.0,
                ).to(tl.float32)
                mid += tl.dot(u_blk, core_blk, input_precision="ieee")

            ff_blk = tl.load(
                feature_factor_ptr + d_offsets[:, None] * feature_rank + f_offsets[None, :],
                mask=d_mask[:, None] & f_mask[None, :], other=0.0,
            ).to(tl.float32)
            low += tl.dot(mid, tl.trans(ff_blk), input_precision="ieee")

        if HAS_RESIDUAL:
            idx = (pid_h * T + t_offsets[:, None]) * head_dim + d_offsets[None, :]
            lane_mask = t_mask[:, None] & d_mask[None, :]
            codes = _decode_lane(packed_ptr, idx, lane_mask, bits, vpb).to(tl.float32)
            scale_blk = tl.load(scale_ptr + pid_h * T + t_offsets, mask=t_mask, other=0.0).to(tl.float32)
            rotated = codes * scale_blk[:, None]
            rot_blk = tl.load(
                rotation_ptr + d_offsets[:, None] * head_dim + d_offsets[None, :],
                mask=d_mask[:, None] & d_mask[None, :], other=0.0,
            ).to(tl.float32)
            res = tl.dot(rotated, rot_blk, input_precision="ieee")
            low = low + res

        out_offsets = (pid_h * T + t_offsets[:, None]) * head_dim + d_offsets[None, :]
        tl.store(out_ptr + out_offsets, low, mask=t_mask[:, None] & d_mask[None, :])


_BLOCK_T = 64

_BLOCK_RANK = 32


def _rank_block(rank: int) -> int:
    return min(_BLOCK_RANK, max(16, triton.next_power_of_2(rank)))


def reconstruct_dense_triton(
    tucker: TuckerGroupFactors,
    residual: ResidualPayload | None,
    slot: int,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    if not TRITON_AVAILABLE:
        raise RuntimeError("reconstruct_dense_triton() needs triton")
    if not torch.cuda.is_available() or not tucker.core.is_cuda:
        raise RuntimeError(
            f"reconstruct_dense_triton() requires tucker tensors on a CUDA device, "
            f"got tucker.core.device={tucker.core.device}"
        )

    n_kv = tucker.num_kv_heads
    T = tucker.seq_len
    head_dim = tucker.head_dim
    token_rank = tucker.token_rank
    feature_rank = tucker.feature_rank
    device = tucker.core.device

    core = tucker.core.contiguous()
    token_factor = tucker.token_factor.contiguous()
    feature_factor = tucker.feature_factor.contiguous()

    has_residual = residual is not None and residual.bits > 0
    if has_residual:
        packed = residual.packed.contiguous()
        scale = residual.scale.contiguous()
        rotation = residual.rotation.contiguous()
        bits = residual.bits
        vpb = 1 if bits == 8 else 8 // bits
    else:
        packed = torch.empty(1, dtype=torch.uint8, device=device)
        scale = torch.empty(1, dtype=torch.float32, device=device)
        rotation = torch.empty(1, dtype=torch.float32, device=device)
        bits, vpb = 8, 1

    out = torch.empty(n_kv, T, head_dim, dtype=torch.float32, device=device)

    BLOCK_R = _rank_block(token_rank)
    BLOCK_F = _rank_block(feature_rank)
    BLOCK_D = max(16, triton.next_power_of_2(head_dim))
    grid = (n_kv, triton.cdiv(T, _BLOCK_T))
    _reconstruct_kernel[grid](
        token_factor, core, feature_factor,
        packed, scale, rotation,
        out,
        T, token_rank, feature_rank, head_dim, n_kv, slot,
        bits=bits, vpb=vpb, HAS_RESIDUAL=has_residual,
        BLOCK_T=_BLOCK_T, BLOCK_R=BLOCK_R, BLOCK_F=BLOCK_F, BLOCK_D=BLOCK_D,
    )
    return out if out_dtype == torch.float32 else out.to(out_dtype)


reconstruct_dense_cpu = _reference.reconstruct_dense


def reconstruct_dense(
    tucker: TuckerGroupFactors,
    residual: ResidualPayload | None,
    slot: int,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    backend = select_backend(tucker.core.device)
    logger.info(
        "reconstruct_dense dispatch: backend=%s device=%s slot=%s",
        backend, tucker.core.device, slot,
    )
    if backend == "triton":
        return reconstruct_dense_triton(tucker, residual, slot, out_dtype=out_dtype)
    dense = reconstruct_dense_cpu(tucker, residual, slot)
    return dense if out_dtype == torch.float32 else dense.to(out_dtype)


if TRITON_AVAILABLE:
    @triton.jit
    def _rope_kernel(
        k_ptr, cos_ptr, sin_ptr, out_ptr,
        T, head_dim, half,
        BLOCK_T: tl.constexpr, BLOCK_D: tl.constexpr,
    ):
        pid_h = tl.program_id(0)
        pid_t = tl.program_id(1)
        t0 = pid_t * BLOCK_T
        t_offsets = t0 + tl.arange(0, BLOCK_T)
        t_mask = t_offsets < T
        d_offsets = tl.arange(0, BLOCK_D)
        d_mask = d_offsets < head_dim
        mask2d = t_mask[:, None] & d_mask[None, :]

        d_shifted = tl.where(d_offsets < half, d_offsets + half, d_offsets - half)
        sign = tl.where(d_offsets < half, -1.0, 1.0).to(tl.float32)

        base = pid_h * T * head_dim
        k = tl.load(
            k_ptr + base + t_offsets[:, None] * head_dim + d_offsets[None, :],
            mask=mask2d, other=0.0,
        ).to(tl.float32)
        k_shift = tl.load(
            k_ptr + base + t_offsets[:, None] * head_dim + d_shifted[None, :],
            mask=mask2d, other=0.0,
        ).to(tl.float32)
        cos = tl.load(
            cos_ptr + t_offsets[:, None] * head_dim + d_offsets[None, :],
            mask=mask2d, other=0.0,
        ).to(tl.float32)
        sin = tl.load(
            sin_ptr + t_offsets[:, None] * head_dim + d_offsets[None, :],
            mask=mask2d, other=0.0,
        ).to(tl.float32)

        out = k * cos + sign[None, :] * k_shift * sin
        tl.store(
            out_ptr + base + t_offsets[:, None] * head_dim + d_offsets[None, :],
            out, mask=mask2d,
        )


def _apply_rope_triton(k_pre: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    if not TRITON_AVAILABLE:
        raise RuntimeError(
            "_apply_rope_triton() called but `triton` is not importable in this environment."
        )
    if not torch.cuda.is_available() or not k_pre.is_cuda:
        raise RuntimeError(
            "_apply_rope_triton() requires k_pre on a CUDA device with CUDA available; "
            f"got k_pre.device={k_pre.device}, torch.cuda.is_available()={torch.cuda.is_available()}."
        )
    n_kv, T, head_dim = k_pre.shape
    if head_dim % 2 != 0:
        raise ValueError(f"_apply_rope_triton: head_dim must be even for RoPE, got {head_dim}")
    k_pre = k_pre.contiguous()
    cos = cos.contiguous()
    sin = sin.contiguous()
    out = torch.empty_like(k_pre)
    BLOCK_D = max(16, triton.next_power_of_2(head_dim))
    grid = (n_kv, triton.cdiv(T, _BLOCK_T))
    _rope_kernel[grid](
        k_pre, cos, sin, out,
        T, head_dim, head_dim // 2,
        BLOCK_T=_BLOCK_T, BLOCK_D=BLOCK_D,
    )
    return out


def reconstruct_dense_k_post_rope_triton(
    tucker_k: TuckerGroupFactors,
    residual_k: ResidualPayload | None,
    slot: int,
    cos: torch.Tensor,
    sin: torch.Tensor,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    k_pre = reconstruct_dense_triton(tucker_k, residual_k, slot)
    k_post = _apply_rope_triton(k_pre, cos, sin)
    return k_post if out_dtype == torch.float32 else k_post.to(out_dtype)


reconstruct_dense_k_post_rope_cpu = _reference.reconstruct_dense_k_post_rope


def reconstruct_dense_k_post_rope(
    tucker_k: TuckerGroupFactors,
    residual_k: ResidualPayload | None,
    slot: int,
    cos: torch.Tensor,
    sin: torch.Tensor,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    backend = select_backend(tucker_k.core.device)
    logger.info(
        "reconstruct_dense_k_post_rope dispatch: backend=%s device=%s slot=%s",
        backend, tucker_k.core.device, slot,
    )
    if backend == "triton":
        return reconstruct_dense_k_post_rope_triton(
            tucker_k, residual_k, slot, cos, sin, out_dtype=out_dtype
        )
    k_post = reconstruct_dense_k_post_rope_cpu(tucker_k, residual_k, slot, cos, sin)
    return k_post if out_dtype == torch.float32 else k_post.to(out_dtype)


if TRITON_AVAILABLE:
    @triton.jit
    def _fused_decode_kernel(
        q_ptr,
        token_factor_k_ptr, core_k_ptr, feature_factor_k_ptr,
        packed_k_ptr, scale_k_ptr, rotation_k_ptr,
        token_factor_v_ptr,
        packed_v_ptr, scale_v_ptr, rotation_v_ptr,
        cos_ptr, sin_ptr,
        tail_k_ptr, tail_v_ptr,
        m_partial_ptr, l_partial_ptr, acc_partial_ptr, s_partial_ptr,
        T, T_tail,
        token_rank_k, feature_rank_k, token_rank_v,
        head_dim, n_kv, n_rep, slot, query_position,
        sm_scale,
        n_splits_alloc, blocks_per_split, n_blocks_prefill, n_blocks_total,
        bits_k: tl.constexpr, vpb_k: tl.constexpr, HAS_RESIDUAL_K: tl.constexpr,
        bits_v: tl.constexpr, vpb_v: tl.constexpr, HAS_RESIDUAL_V: tl.constexpr,
        CAUSAL: tl.constexpr,
        BLOCK_T: tl.constexpr, BLOCK_H: tl.constexpr,
        BLOCK_RK: tl.constexpr, BLOCK_FK: tl.constexpr,
        BLOCK_RV_FULL: tl.constexpr,
        BLOCK_D: tl.constexpr, BLOCK_DI: tl.constexpr,
    ):
        pid_h = tl.program_id(0)
        pid_s = tl.program_id(1)

        b_lo = pid_s * blocks_per_split
        b_hi = tl.minimum(b_lo + blocks_per_split, n_blocks_total)

        half = head_dim // 2
        d_offsets = tl.arange(0, BLOCK_D)
        d_mask = d_offsets < head_dim
        d_shifted = tl.where(d_offsets < half, d_offsets + half, d_offsets - half)
        sign = tl.where(d_offsets < half, -1.0, 1.0).to(tl.float32)

        h_offsets = tl.arange(0, BLOCK_H)
        h_mask = h_offsets < n_rep
        q_rows = pid_h * n_rep + h_offsets

        q = tl.load(
            q_ptr + q_rows[:, None] * head_dim + d_offsets[None, :],
            mask=h_mask[:, None] & d_mask[None, :], other=0.0,
        ).to(tl.float32)

        m = tl.full((BLOCK_H,), float("-inf"), dtype=tl.float32)
        l = tl.zeros((BLOCK_H,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_H, BLOCK_D), dtype=tl.float32)
        rv_offsets = tl.arange(0, BLOCK_RV_FULL)
        rv_mask = rv_offsets < token_rank_v
        s = tl.zeros((BLOCK_H, BLOCK_RV_FULL), dtype=tl.float32)

        core_k_base = (slot * n_kv + pid_h) * token_rank_k * feature_rank_k

        p_hi = tl.minimum(b_hi, n_blocks_prefill)
        for b in range(b_lo, p_hi):
            t0 = b * BLOCK_T
            t_offsets = t0 + tl.arange(0, BLOCK_T)
            t_mask = t_offsets < T

            low_k = tl.zeros((BLOCK_T, BLOCK_D), dtype=tl.float32)
            low_k_shift = tl.zeros((BLOCK_T, BLOCK_D), dtype=tl.float32)
            for f0 in range(0, feature_rank_k, BLOCK_FK):
                f_offsets_k = f0 + tl.arange(0, BLOCK_FK)
                f_mask_k = f_offsets_k < feature_rank_k
                mid_k = tl.zeros((BLOCK_T, BLOCK_FK), dtype=tl.float32)
                for r0 in range(0, token_rank_k, BLOCK_RK):
                    r_offsets_k = r0 + tl.arange(0, BLOCK_RK)
                    r_mask_k = r_offsets_k < token_rank_k
                    u_k_blk = tl.load(
                        token_factor_k_ptr + t_offsets[:, None] * token_rank_k + r_offsets_k[None, :],
                        mask=t_mask[:, None] & r_mask_k[None, :], other=0.0,
                    ).to(tl.float32)
                    core_k_blk = tl.load(
                        core_k_ptr + core_k_base + r_offsets_k[:, None] * feature_rank_k + f_offsets_k[None, :],
                        mask=r_mask_k[:, None] & f_mask_k[None, :], other=0.0,
                    ).to(tl.float32)
                    mid_k += tl.dot(u_k_blk, core_k_blk, input_precision="ieee")
                ff_k_blk = tl.load(
                    feature_factor_k_ptr + d_offsets[:, None] * feature_rank_k + f_offsets_k[None, :],
                    mask=d_mask[:, None] & f_mask_k[None, :], other=0.0,
                ).to(tl.float32)
                ff_k_shift_blk = tl.load(
                    feature_factor_k_ptr + d_shifted[:, None] * feature_rank_k + f_offsets_k[None, :],
                    mask=d_mask[:, None] & f_mask_k[None, :], other=0.0,
                ).to(tl.float32)
                low_k += tl.dot(mid_k, tl.trans(ff_k_blk), input_precision="ieee")
                low_k_shift += tl.dot(mid_k, tl.trans(ff_k_shift_blk), input_precision="ieee")

            if HAS_RESIDUAL_K:
                scale_k_blk = tl.load(scale_k_ptr + pid_h * T + t_offsets, mask=t_mask, other=0.0).to(tl.float32)
                res_k = tl.zeros((BLOCK_T, BLOCK_D), dtype=tl.float32)
                res_k_shift = tl.zeros((BLOCK_T, BLOCK_D), dtype=tl.float32)

                for di0 in range(0, head_dim, BLOCK_DI):
                    di_offsets = di0 + tl.arange(0, BLOCK_DI)
                    di_mask = di_offsets < head_dim
                    idx_k = (pid_h * T + t_offsets[:, None]) * head_dim + di_offsets[None, :]
                    lane_mask_k = t_mask[:, None] & di_mask[None, :]
                    codes_k = _decode_lane(packed_k_ptr, idx_k, lane_mask_k, bits_k, vpb_k).to(tl.float32)
                    rotated_k = codes_k * scale_k_blk[:, None]
                    rot_k_chunk = tl.load(
                        rotation_k_ptr + di_offsets[:, None] * head_dim + d_offsets[None, :],
                        mask=di_mask[:, None] & d_mask[None, :], other=0.0,
                    ).to(tl.float32)
                    rot_k_shift_chunk = tl.load(
                        rotation_k_ptr + di_offsets[:, None] * head_dim + d_shifted[None, :],
                        mask=di_mask[:, None] & d_mask[None, :], other=0.0,
                    ).to(tl.float32)
                    res_k += tl.dot(rotated_k, rot_k_chunk, input_precision="ieee")
                    res_k_shift += tl.dot(rotated_k, rot_k_shift_chunk, input_precision="ieee")
                low_k = low_k + res_k
                low_k_shift = low_k_shift + res_k_shift

            cos_blk = tl.load(
                cos_ptr + t_offsets[:, None] * head_dim + d_offsets[None, :],
                mask=t_mask[:, None] & d_mask[None, :], other=0.0,
            ).to(tl.float32)
            sin_blk = tl.load(
                sin_ptr + t_offsets[:, None] * head_dim + d_offsets[None, :],
                mask=t_mask[:, None] & d_mask[None, :], other=0.0,
            ).to(tl.float32)

            k_blk = low_k * cos_blk + sign[None, :] * low_k_shift * sin_blk

            u_v_blk = tl.load(
                token_factor_v_ptr + t_offsets[:, None] * token_rank_v + rv_offsets[None, :],
                mask=t_mask[:, None] & rv_mask[None, :], other=0.0,
            ).to(tl.float32)
            if HAS_RESIDUAL_V:
                scale_v_blk = tl.load(scale_v_ptr + pid_h * T + t_offsets, mask=t_mask, other=0.0).to(tl.float32)
                res_v = tl.zeros((BLOCK_T, BLOCK_D), dtype=tl.float32)
                for di0 in range(0, head_dim, BLOCK_DI):
                    di_offsets = di0 + tl.arange(0, BLOCK_DI)
                    di_mask = di_offsets < head_dim
                    idx_v = (pid_h * T + t_offsets[:, None]) * head_dim + di_offsets[None, :]
                    lane_mask_v = t_mask[:, None] & di_mask[None, :]
                    codes_v = _decode_lane(packed_v_ptr, idx_v, lane_mask_v, bits_v, vpb_v).to(tl.float32)
                    rotated_v = codes_v * scale_v_blk[:, None]
                    rot_v_chunk = tl.load(
                        rotation_v_ptr + di_offsets[:, None] * head_dim + d_offsets[None, :],
                        mask=di_mask[:, None] & d_mask[None, :], other=0.0,
                    ).to(tl.float32)
                    res_v += tl.dot(rotated_v, rot_v_chunk, input_precision="ieee")

            scores = tl.dot(q, tl.trans(k_blk), input_precision="ieee") * sm_scale
            valid = h_mask[:, None] & t_mask[None, :]
            if CAUSAL:
                valid = valid & (query_position >= t_offsets)[None, :]
            scores = tl.where(valid, scores, float("-inf"))

            block_max = tl.max(scores, axis=1)
            new_max = tl.maximum(m, block_max)

            new_max_safe = tl.where(
                (new_max == float("-inf")) | (new_max == float("inf")), 0.0, new_max
            )
            correction = tl.exp(m - new_max_safe)
            p = tl.exp(scores - new_max_safe[:, None])
            l = l * correction + tl.sum(p, axis=1)

            acc = acc * correction[:, None]
            if HAS_RESIDUAL_V:
                acc += tl.dot(p, res_v, input_precision="ieee")
            s = s * correction[:, None] + tl.dot(p, u_v_blk, input_precision="ieee")
            m = new_max

        tail_lo = tl.maximum(b_lo, n_blocks_prefill)
        for b in range(tail_lo, b_hi):
            t0 = (b - n_blocks_prefill) * BLOCK_T
            t_offsets = t0 + tl.arange(0, BLOCK_T)
            t_mask = t_offsets < T_tail
            base = (pid_h * T_tail + t_offsets[:, None]) * head_dim + d_offsets[None, :]
            mask2d = t_mask[:, None] & d_mask[None, :]
            k_blk = tl.load(tail_k_ptr + base, mask=mask2d, other=0.0).to(tl.float32)
            v_blk = tl.load(tail_v_ptr + base, mask=mask2d, other=0.0).to(tl.float32)
            key_positions = T + t_offsets

            scores = tl.dot(q, tl.trans(k_blk), input_precision="ieee") * sm_scale
            valid = h_mask[:, None] & t_mask[None, :]
            if CAUSAL:
                valid = valid & (query_position >= key_positions)[None, :]
            scores = tl.where(valid, scores, float("-inf"))

            block_max = tl.max(scores, axis=1)
            new_max = tl.maximum(m, block_max)
            new_max_safe = tl.where(
                (new_max == float("-inf")) | (new_max == float("inf")), 0.0, new_max
            )
            correction = tl.exp(m - new_max_safe)
            p = tl.exp(scores - new_max_safe[:, None])
            l = l * correction + tl.sum(p, axis=1)

            acc = acc * correction[:, None] + tl.dot(p, v_blk, input_precision="ieee")
            s = s * correction[:, None]
            m = new_max

        base_ml = (pid_h * n_splits_alloc + pid_s) * n_rep
        tl.store(m_partial_ptr + base_ml + h_offsets, m, mask=h_mask)
        tl.store(l_partial_ptr + base_ml + h_offsets, l, mask=h_mask)
        tl.store(
            acc_partial_ptr + (base_ml + h_offsets[:, None]) * head_dim + d_offsets[None, :],
            acc, mask=h_mask[:, None] & d_mask[None, :],
        )

        tl.store(
            s_partial_ptr + (base_ml + h_offsets[:, None]) * BLOCK_RV_FULL + rv_offsets[None, :],
            s, mask=h_mask[:, None],
        )

    @triton.jit
    def _fused_decode_reduce_kernel(
        m_partial_ptr, l_partial_ptr, acc_partial_ptr, s_partial_ptr,
        core_v_ptr, feature_factor_v_ptr,
        out_ptr,
        n_splits, n_splits_alloc, n_rep, head_dim,
        token_rank_v, feature_rank_v, n_kv, slot,
        BLOCK_H: tl.constexpr, BLOCK_D: tl.constexpr,
        BLOCK_FV: tl.constexpr, BLOCK_RV_FULL: tl.constexpr,
    ):
        pid_h = tl.program_id(0)
        h_offsets = tl.arange(0, BLOCK_H)
        h_mask = h_offsets < n_rep
        d_offsets = tl.arange(0, BLOCK_D)
        d_mask = d_offsets < head_dim

        m = tl.full((BLOCK_H,), float("-inf"), dtype=tl.float32)
        for s_i in range(0, n_splits):
            base_ml = (pid_h * n_splits_alloc + s_i) * n_rep
            m_s = tl.load(m_partial_ptr + base_ml + h_offsets, mask=h_mask, other=float("-inf"))
            m = tl.maximum(m, m_s)

        m_safe = tl.where((m == float("-inf")) | (m == float("inf")), 0.0, m)

        l = tl.zeros((BLOCK_H,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_H, BLOCK_D), dtype=tl.float32)
        rv_offsets = tl.arange(0, BLOCK_RV_FULL)
        rv_mask = rv_offsets < token_rank_v
        s_merged = tl.zeros((BLOCK_H, BLOCK_RV_FULL), dtype=tl.float32)
        for s_i in range(0, n_splits):
            base_ml = (pid_h * n_splits_alloc + s_i) * n_rep
            m_s = tl.load(m_partial_ptr + base_ml + h_offsets, mask=h_mask, other=float("-inf"))
            c_s = tl.exp(m_s - m_safe)
            l_s = tl.load(l_partial_ptr + base_ml + h_offsets, mask=h_mask, other=0.0)
            acc_s = tl.load(
                acc_partial_ptr + (base_ml + h_offsets[:, None]) * head_dim + d_offsets[None, :],
                mask=h_mask[:, None] & d_mask[None, :], other=0.0,
            )
            s_s = tl.load(
                s_partial_ptr + (base_ml + h_offsets[:, None]) * BLOCK_RV_FULL + rv_offsets[None, :],
                mask=h_mask[:, None] & rv_mask[None, :], other=0.0,
            )
            l += l_s * c_s
            acc += acc_s * c_s[:, None]
            s_merged += s_s * c_s[:, None]

        core_v_base = (slot * n_kv + pid_h) * token_rank_v * feature_rank_v
        for f0 in range(0, feature_rank_v, BLOCK_FV):
            f_offsets = f0 + tl.arange(0, BLOCK_FV)
            f_mask = f_offsets < feature_rank_v
            core_blk = tl.load(
                core_v_ptr + core_v_base + rv_offsets[:, None] * feature_rank_v + f_offsets[None, :],
                mask=rv_mask[:, None] & f_mask[None, :], other=0.0,
            ).to(tl.float32)
            mid = tl.dot(s_merged, core_blk, input_precision="ieee")
            ff_blk = tl.load(
                feature_factor_v_ptr + d_offsets[:, None] * feature_rank_v + f_offsets[None, :],
                mask=d_mask[:, None] & f_mask[None, :], other=0.0,
            ).to(tl.float32)
            acc += tl.dot(mid, tl.trans(ff_blk), input_precision="ieee")

        l_safe = tl.where(l == 0.0, 1.0, l)
        out = acc / l_safe[:, None]
        q_rows = pid_h * n_rep + h_offsets
        tl.store(
            out_ptr + q_rows[:, None] * head_dim + d_offsets[None, :],
            out, mask=h_mask[:, None] & d_mask[None, :],
        )


if TRITON_AVAILABLE:
    @triton.jit
    def _fused_decode_qrope_kernel(
        q_ptr,
        token_factor_k_ptr, core_k_ptr, feature_factor_k_ptr,
        packed_k_ptr, scale_k_ptr, rotation_k_ptr,
        token_factor_v_ptr,
        packed_v_ptr, scale_v_ptr, rotation_v_ptr,
        cos_ptr, sin_ptr,
        tail_k_ptr, tail_v_ptr,
        m_partial_ptr, l_partial_ptr, acc_partial_ptr, s_partial_ptr,
        T, T_tail,
        token_rank_k, feature_rank_k, token_rank_v,
        head_dim, n_kv, n_rep, slot, query_position,
        sm_scale,
        n_splits_alloc, blocks_per_split, n_blocks_prefill, n_blocks_total,
        bits_k: tl.constexpr, vpb_k: tl.constexpr, HAS_RESIDUAL_K: tl.constexpr,
        bits_v: tl.constexpr, vpb_v: tl.constexpr, HAS_RESIDUAL_V: tl.constexpr,
        CAUSAL: tl.constexpr,
        BLOCK_T: tl.constexpr, BLOCK_H: tl.constexpr, BLOCK_HT: tl.constexpr,
        BLOCK_RK: tl.constexpr, BLOCK_FK: tl.constexpr,
        BLOCK_RV_FULL: tl.constexpr,
        BLOCK_D: tl.constexpr, BLOCK_DI: tl.constexpr,
    ):
        pid_h = tl.program_id(0)
        pid_s = tl.program_id(1)
        pid_q = tl.program_id(2)

        b_lo = pid_s * blocks_per_split
        b_hi = tl.minimum(b_lo + blocks_per_split, n_blocks_total)

        half = head_dim // 2
        d_offsets = tl.arange(0, BLOCK_D)
        d_mask = d_offsets < head_dim
        d_shifted = tl.where(d_offsets < half, d_offsets + half, d_offsets - half)
        sign = tl.where(d_offsets < half, -1.0, 1.0).to(tl.float32)

        h_offsets = tl.arange(0, BLOCK_H)
        h_mask = h_offsets < n_rep

        q_rows = pid_h * n_rep + pid_q + h_offsets
        q = tl.load(
            q_ptr + q_rows[:, None] * head_dim + d_offsets[None, :],
            mask=h_mask[:, None] & d_mask[None, :], other=0.0,
        ).to(tl.float32)
        q_shift = tl.load(
            q_ptr + q_rows[:, None] * head_dim + d_shifted[None, :],
            mask=h_mask[:, None] & d_mask[None, :], other=0.0,
        ).to(tl.float32)
        q_rot = sign[None, :] * q_shift

        ht_offsets = tl.arange(0, BLOCK_HT)
        ht_t_local = ht_offsets % BLOCK_T

        m = tl.full((BLOCK_H,), float("-inf"), dtype=tl.float32)
        l = tl.zeros((BLOCK_H,), dtype=tl.float32)
        acc = tl.zeros((BLOCK_H, BLOCK_D), dtype=tl.float32)
        rv_offsets = tl.arange(0, BLOCK_RV_FULL)
        rv_mask = rv_offsets < token_rank_v
        s = tl.zeros((BLOCK_H, BLOCK_RV_FULL), dtype=tl.float32)

        core_k_base = (slot * n_kv + pid_h) * token_rank_k * feature_rank_k

        p_hi = tl.minimum(b_hi, n_blocks_prefill)
        for b in range(b_lo, p_hi):
            t0 = b * BLOCK_T
            t_offsets = t0 + tl.arange(0, BLOCK_T)
            t_mask = t_offsets < T

            cos_blk = tl.load(
                cos_ptr + t_offsets[:, None] * head_dim + d_offsets[None, :],
                mask=t_mask[:, None] & d_mask[None, :], other=0.0,
            ).to(tl.float32)
            sin_blk = tl.load(
                sin_ptr + t_offsets[:, None] * head_dim + d_offsets[None, :],
                mask=t_mask[:, None] & d_mask[None, :], other=0.0,
            ).to(tl.float32)

            w_blk = (
                q[:, None, :] * cos_blk[None, :, :]
                - q_rot[:, None, :] * sin_blk[None, :, :]
            )
            w_flat = tl.reshape(w_blk, (BLOCK_HT, BLOCK_D))

            scores_low_flat = tl.zeros((BLOCK_HT,), dtype=tl.float32)
            for f0 in range(0, feature_rank_k, BLOCK_FK):
                f_offsets = f0 + tl.arange(0, BLOCK_FK)
                f_mask = f_offsets < feature_rank_k
                z = tl.dot(
                    w_flat,
                    tl.load(
                        feature_factor_k_ptr
                        + d_offsets[:, None] * feature_rank_k
                        + f_offsets[None, :],
                        mask=d_mask[:, None] & f_mask[None, :], other=0.0,
                    ).to(tl.float32),
                    input_precision="ieee",
                )
                for r0 in range(0, token_rank_k, BLOCK_RK):
                    r_offsets = r0 + tl.arange(0, BLOCK_RK)
                    r_mask = r_offsets < token_rank_k
                    core_rf = tl.load(
                        core_k_ptr
                        + core_k_base
                        + r_offsets[:, None] * feature_rank_k
                        + f_offsets[None, :],
                        mask=r_mask[:, None] & f_mask[None, :], other=0.0,
                    ).to(tl.float32)
                    h_chunk = tl.dot(z, tl.trans(core_rf), input_precision="ieee")
                    u_t_flat = tl.load(
                        token_factor_k_ptr
                        + (t0 + ht_t_local)[:, None] * token_rank_k
                        + r_offsets[None, :],
                        mask=((t0 + ht_t_local)[:, None] < T) & r_mask[None, :], other=0.0,
                    ).to(tl.float32)
                    scores_low_flat += tl.sum(h_chunk * u_t_flat, axis=1)

            scores_res_flat = tl.zeros((BLOCK_HT,), dtype=tl.float32)
            if HAS_RESIDUAL_K:
                scale_flat = tl.load(
                    scale_k_ptr + pid_h * T + (t0 + ht_t_local),
                    mask=(t0 + ht_t_local) < T, other=0.0,
                ).to(tl.float32)
                res_w_flat = tl.zeros((BLOCK_HT, BLOCK_D), dtype=tl.float32)
                for di0 in range(0, head_dim, BLOCK_DI):
                    di_offsets = di0 + tl.arange(0, BLOCK_DI)
                    di_mask = di_offsets < head_dim
                    d_shifted_chunk = tl.where(
                        di_offsets < half, di_offsets + half, di_offsets - half
                    )
                    sign_chunk = tl.where(di_offsets < half, -1.0, 1.0).to(tl.float32)
                    q_chunk = tl.load(
                        q_ptr + q_rows[:, None] * head_dim + di_offsets[None, :],
                        mask=h_mask[:, None] & di_mask[None, :], other=0.0,
                    ).to(tl.float32)
                    q_shift_chunk = tl.load(
                        q_ptr + q_rows[:, None] * head_dim + d_shifted_chunk[None, :],
                        mask=h_mask[:, None] & di_mask[None, :], other=0.0,
                    ).to(tl.float32)
                    cos_chunk = tl.load(
                        cos_ptr + t_offsets[:, None] * head_dim + di_offsets[None, :],
                        mask=t_mask[:, None] & di_mask[None, :], other=0.0,
                    ).to(tl.float32)
                    sin_chunk = tl.load(
                        sin_ptr + t_offsets[:, None] * head_dim + di_offsets[None, :],
                        mask=t_mask[:, None] & di_mask[None, :], other=0.0,
                    ).to(tl.float32)
                    w_chunk = (
                        q_chunk[:, None, :] * cos_chunk[None, :, :]
                        - (sign_chunk[None, :] * q_shift_chunk)[:, None, :]
                        * sin_chunk[None, :, :]
                    )
                    w_chunk_flat = tl.reshape(w_chunk, (BLOCK_HT, BLOCK_DI))
                    rot_k_chunk = tl.load(
                        rotation_k_ptr
                        + d_offsets[:, None] * head_dim
                        + di_offsets[None, :],
                        mask=d_mask[:, None] & di_mask[None, :], other=0.0,
                    ).to(tl.float32)
                    res_w_chunk = tl.dot(
                        w_chunk_flat,
                        tl.trans(rot_k_chunk),
                        input_precision="ieee",
                    )
                    res_w_flat += res_w_chunk

                idx_k = (
                    pid_h * T + (t0 + ht_t_local)[:, None]
                ) * head_dim + d_offsets[None, :]
                lane_mask_k = ((t0 + ht_t_local)[:, None] < T) & d_mask[None, :]
                codes_k = _decode_lane(
                    packed_k_ptr, idx_k, lane_mask_k, bits_k, vpb_k
                ).to(tl.float32)
                scores_res_flat += tl.sum(
                    res_w_flat * codes_k * scale_flat[:, None], axis=1
                )

            u_v_blk = tl.load(
                token_factor_v_ptr + t_offsets[:, None] * token_rank_v + rv_offsets[None, :],
                mask=t_mask[:, None] & rv_mask[None, :], other=0.0,
            ).to(tl.float32)
            if HAS_RESIDUAL_V:
                scale_v_blk = tl.load(
                    scale_v_ptr + pid_h * T + t_offsets, mask=t_mask, other=0.0
                ).to(tl.float32)
                res_v = tl.zeros((BLOCK_T, BLOCK_D), dtype=tl.float32)
                for di0 in range(0, head_dim, BLOCK_DI):
                    di_offsets = di0 + tl.arange(0, BLOCK_DI)
                    di_mask = di_offsets < head_dim
                    idx_v = (pid_h * T + t_offsets[:, None]) * head_dim + di_offsets[None, :]
                    lane_mask_v = t_mask[:, None] & di_mask[None, :]
                    codes_v = _decode_lane(
                        packed_v_ptr, idx_v, lane_mask_v, bits_v, vpb_v
                    ).to(tl.float32)
                    rotated_v = codes_v * scale_v_blk[:, None]
                    rot_v_chunk = tl.load(
                        rotation_v_ptr
                        + di_offsets[:, None] * head_dim
                        + d_offsets[None, :],
                        mask=di_mask[:, None] & d_mask[None, :], other=0.0,
                    ).to(tl.float32)
                    res_v += tl.dot(rotated_v, rot_v_chunk, input_precision="ieee")

            scores = tl.reshape(
                (scores_low_flat + scores_res_flat) * sm_scale,
                (BLOCK_H, BLOCK_T),
            )
            valid = h_mask[:, None] & t_mask[None, :]
            if CAUSAL:
                valid = valid & (query_position >= t_offsets)[None, :]
            scores = tl.where(valid, scores, float("-inf"))

            block_max = tl.max(scores, axis=1)
            new_max = tl.maximum(m, block_max)
            new_max_safe = tl.where(
                (new_max == float("-inf")) | (new_max == float("inf")), 0.0, new_max
            )
            correction = tl.exp(m - new_max_safe)
            p = tl.exp(scores - new_max_safe[:, None])
            l = l * correction + tl.sum(p, axis=1)
            acc = acc * correction[:, None]
            if HAS_RESIDUAL_V:
                acc += tl.sum(p[:, :, None] * res_v[None, :, :], axis=1)
            s = s * correction[:, None] + tl.sum(
                p[:, :, None] * u_v_blk[None, :, :], axis=1
            )
            m = new_max

        tail_lo = tl.maximum(b_lo, n_blocks_prefill)
        for b in range(tail_lo, b_hi):
            t0 = (b - n_blocks_prefill) * BLOCK_T
            t_offsets = t0 + tl.arange(0, BLOCK_T)
            t_mask = t_offsets < T_tail
            base = (pid_h * T_tail + t_offsets[:, None]) * head_dim + d_offsets[None, :]
            mask2d = t_mask[:, None] & d_mask[None, :]
            k_blk = tl.load(tail_k_ptr + base, mask=mask2d, other=0.0).to(tl.float32)
            v_blk = tl.load(tail_v_ptr + base, mask=mask2d, other=0.0).to(tl.float32)
            key_positions = T + t_offsets

            scores = tl.sum(
                q[:, None, :] * k_blk[None, :, :], axis=2
            ) * sm_scale
            valid = h_mask[:, None] & t_mask[None, :]
            if CAUSAL:
                valid = valid & (query_position >= key_positions)[None, :]
            scores = tl.where(valid, scores, float("-inf"))

            block_max = tl.max(scores, axis=1)
            new_max = tl.maximum(m, block_max)
            new_max_safe = tl.where(
                (new_max == float("-inf")) | (new_max == float("inf")), 0.0, new_max
            )
            correction = tl.exp(m - new_max_safe)
            p = tl.exp(scores - new_max_safe[:, None])
            l = l * correction + tl.sum(p, axis=1)
            acc = acc * correction[:, None] + tl.sum(
                p[:, :, None] * v_blk[None, :, :], axis=1
            )
            s = s * correction[:, None]
            m = new_max

        base_ml = (pid_h * n_splits_alloc + pid_s) * n_rep + pid_q
        tl.store(m_partial_ptr + base_ml + h_offsets, m, mask=h_mask)
        tl.store(l_partial_ptr + base_ml + h_offsets, l, mask=h_mask)
        tl.store(
            acc_partial_ptr + (base_ml + h_offsets[:, None]) * head_dim + d_offsets[None, :],
            acc, mask=h_mask[:, None] & d_mask[None, :],
        )

        tl.store(
            s_partial_ptr + (base_ml + h_offsets[:, None]) * BLOCK_RV_FULL + rv_offsets[None, :],
            s, mask=h_mask[:, None],
        )


_SPLIT_WAVES = 4
_SM_COUNT_CACHE: dict[int, int] = {}


def _num_sms(device: torch.device) -> int:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    if idx not in _SM_COUNT_CACHE:
        _SM_COUNT_CACHE[idx] = torch.cuda.get_device_properties(idx).multi_processor_count
    return _SM_COUNT_CACHE[idx]


def fused_decode_attention_cpu(
    tucker_k: TuckerGroupFactors,
    residual_k: ResidualPayload | None,
    tucker_v: TuckerGroupFactors,
    residual_v: ResidualPayload | None,
    slot: int,
    cos: torch.Tensor,
    sin: torch.Tensor,
    query: torch.Tensor,
    query_position: int,
    n_rep: int,
    tail_k: torch.Tensor | None = None,
    tail_v: torch.Tensor | None = None,
    sm_scale: float = 1.0,
    causal: bool = True,
    block_size: int = 128,
) -> torch.Tensor:
    n_kv = tucker_k.num_kv_heads
    n_q = query.shape[0]
    if n_q != n_kv * n_rep:
        raise ValueError(
            f"fused_decode_attention_cpu: query has {n_q} rows, expected n_kv*n_rep={n_kv * n_rep}"
        )
    tucker_k_slot = TuckerGroupFactors(
        core=tucker_k.core[slot:slot + 1],
        token_factor=tucker_k.token_factor,
        feature_factor=tucker_k.feature_factor,
    )
    tucker_v_slot = TuckerGroupFactors(
        core=tucker_v.core[slot:slot + 1],
        token_factor=tucker_v.token_factor,
        feature_factor=tucker_v.feature_factor,
    )
    layout = GroupLayout(groups=[[0]])
    head_map = HeadMap(num_query_heads=n_q, num_kv_heads=n_kv)
    group = FactorizedKVGroup(
        layout=layout, tucker_k=tucker_k_slot, tucker_v=tucker_v_slot,
        residual_k={0: residual_k}, residual_v={0: residual_v}, head_map=head_map,
    )
    group.validate()
    attn = AttentionInputs(
        query=query.unsqueeze(1),
        query_positions=torch.tensor([query_position], dtype=torch.int64, device=query.device),
        cos=cos, sin=sin, scale=sm_scale, causal=causal,
        tail_k=tail_k, tail_v=tail_v,
    )
    out = _reference.attention_on_factors(group, 0, attn, block_size=block_size)
    return out.squeeze(1)


def fused_decode_attention_qrope_cpu(
    tucker_k: TuckerGroupFactors,
    residual_k: ResidualPayload | None,
    tucker_v: TuckerGroupFactors,
    residual_v: ResidualPayload | None,
    slot: int,
    cos: torch.Tensor,
    sin: torch.Tensor,
    query: torch.Tensor,
    query_position: int,
    n_rep: int,
    tail_k: torch.Tensor | None = None,
    tail_v: torch.Tensor | None = None,
    sm_scale: float = 1.0,
    causal: bool = True,
    block_size: int = 128,
) -> torch.Tensor:
    n_kv = tucker_k.num_kv_heads
    n_q = query.shape[0]
    if n_q != n_kv * n_rep:
        raise ValueError(
            f"fused_decode_attention_qrope_cpu: query has {n_q} rows, "
            f"expected n_kv*n_rep={n_kv * n_rep}"
        )
    tucker_k_slot = TuckerGroupFactors(
        core=tucker_k.core[slot:slot + 1],
        token_factor=tucker_k.token_factor,
        feature_factor=tucker_k.feature_factor,
    )
    tucker_v_slot = TuckerGroupFactors(
        core=tucker_v.core[slot:slot + 1],
        token_factor=tucker_v.token_factor,
        feature_factor=tucker_v.feature_factor,
    )
    layout = GroupLayout(groups=[[0]])
    head_map = HeadMap(num_query_heads=n_q, num_kv_heads=n_kv)
    group = FactorizedKVGroup(
        layout=layout, tucker_k=tucker_k_slot, tucker_v=tucker_v_slot,
        residual_k={0: residual_k}, residual_v={0: residual_v}, head_map=head_map,
    )
    group.validate()
    attn = AttentionInputs(
        query=query.unsqueeze(1),
        query_positions=torch.tensor([query_position], dtype=torch.int64, device=query.device),
        cos=cos, sin=sin, scale=sm_scale, causal=causal,
        tail_k=tail_k, tail_v=tail_v,
    )
    out = _reference.attention_on_factors_qrope(group, 0, attn, block_size=block_size)
    return out.squeeze(1)


@dataclass
class _FusedDecodePartials:
    m_partial: torch.Tensor
    l_partial: torch.Tensor
    acc_partial: torch.Tensor
    s_partial: torch.Tensor
    n_splits: int
    n_splits_alloc: int
    n_kv: int
    n_rep: int
    n_q: int
    head_dim: int
    block_h: int
    block_d: int
    device: torch.device
    core_v: torch.Tensor
    feature_factor_v: torch.Tensor
    token_rank_v: int
    feature_rank_v: int
    slot: int
    rv_pad: int


def _fused_decode_split_partials(
    tucker_k: TuckerGroupFactors,
    residual_k: ResidualPayload | None,
    tucker_v: TuckerGroupFactors,
    residual_v: ResidualPayload | None,
    slot: int,
    cos: torch.Tensor,
    sin: torch.Tensor,
    query: torch.Tensor,
    query_position: int,
    n_rep: int,
    tail_k: torch.Tensor | None = None,
    tail_v: torch.Tensor | None = None,
    sm_scale: float = 1.0,
    causal: bool = True,
) -> _FusedDecodePartials:
    if not TRITON_AVAILABLE:
        raise RuntimeError("fused_decode_attention_triton() needs triton")
    if not torch.cuda.is_available() or not tucker_k.core.is_cuda:
        raise RuntimeError(
            f"fused_decode_attention_triton() requires tucker tensors on a CUDA device, "
            f"got tucker_k.core.device={tucker_k.core.device}"
        )
    head_dim = tucker_k.head_dim
    if head_dim % 2 != 0:
        raise ValueError(f"fused_decode_attention_triton: head_dim must be even for RoPE, got {head_dim}")

    n_kv = tucker_k.num_kv_heads
    T = tucker_k.seq_len
    n_q = query.shape[0]
    if n_q != n_kv * n_rep:
        raise ValueError(
            f"fused_decode_attention_triton: query has {n_q} rows, expected n_kv*n_rep={n_kv * n_rep}"
        )
    device = tucker_k.core.device

    token_factor_k = tucker_k.token_factor.contiguous()
    core_k = tucker_k.core.contiguous()
    feature_factor_k = tucker_k.feature_factor.contiguous()
    token_factor_v = tucker_v.token_factor.contiguous()
    core_v = tucker_v.core.contiguous()
    feature_factor_v = tucker_v.feature_factor.contiguous()
    query = query.contiguous()
    cos = cos.contiguous()
    sin = sin.contiguous()

    has_residual_k = residual_k is not None and residual_k.bits > 0
    if has_residual_k:
        packed_k = residual_k.packed.contiguous()
        scale_k = residual_k.scale.contiguous()
        rotation_k = residual_k.rotation.contiguous()
        bits_k = residual_k.bits
        vpb_k = 1 if bits_k == 8 else 8 // bits_k
    else:
        packed_k = torch.empty(1, dtype=torch.uint8, device=device)
        scale_k = torch.empty(1, dtype=torch.float32, device=device)
        rotation_k = torch.empty(1, dtype=torch.float32, device=device)
        bits_k, vpb_k = 8, 1

    has_residual_v = residual_v is not None and residual_v.bits > 0
    if has_residual_v:
        packed_v = residual_v.packed.contiguous()
        scale_v = residual_v.scale.contiguous()
        rotation_v = residual_v.rotation.contiguous()
        bits_v = residual_v.bits
        vpb_v = 1 if bits_v == 8 else 8 // bits_v
    else:
        packed_v = torch.empty(1, dtype=torch.uint8, device=device)
        scale_v = torch.empty(1, dtype=torch.float32, device=device)
        rotation_v = torch.empty(1, dtype=torch.float32, device=device)
        bits_v, vpb_v = 8, 1

    has_tail = tail_k is not None and tail_k.shape[1] > 0
    if has_tail:
        T_tail = tail_k.shape[1]
        tail_k_c = tail_k.contiguous()
        tail_v_c = tail_v.contiguous()
    else:
        T_tail = 0

        tail_k_c = torch.empty(1, dtype=torch.float32, device=device)
        tail_v_c = torch.empty(1, dtype=torch.float32, device=device)

    _shape = launch_config.KernelShapeParams(
        token_rank_k=tucker_k.token_rank,
        feature_rank_k=tucker_k.feature_rank,
        token_rank_v=tucker_v.token_rank,
        head_dim=head_dim,
        n_rep=n_rep,
    )
    _limit_bytes = launch_config.query_device_shared_mem_limit(device)
    _selected = launch_config.select_launch_config(_shape, _limit_bytes)
    _cfg = _selected.config
    logger.info(
        "fused_decode_attention_triton: launch-config rung %d selected "
        "(num_stages=%d, rank_cap=%d, block_di=%d, block_t=%d), estimated "
        "%d bytes <= device limit %d bytes",
        _selected.rung_index, _cfg.num_stages, _cfg.rank_cap, _cfg.block_di,
        _cfg.block_t, _selected.estimated_bytes, _selected.limit_bytes,
    )

    BLOCK_RK = _cfg.block_rk
    BLOCK_FK = _cfg.block_fk
    BLOCK_D = _cfg.block_d
    BLOCK_H = _cfg.block_h
    BLOCK_DI = _cfg.block_di_eff
    BLOCK_T_DECODE = _cfg.block_t

    n_blocks_prefill = triton.cdiv(T, BLOCK_T_DECODE)
    n_blocks_total = n_blocks_prefill + triton.cdiv(T_tail, BLOCK_T_DECODE)
    n_splits_alloc = max(1, triton.cdiv(_SPLIT_WAVES * _num_sms(device), n_kv))
    n_splits = max(1, min(n_splits_alloc, n_blocks_total))
    blocks_per_split = triton.cdiv(n_blocks_total, n_splits)

    BLOCK_RV_FULL = _cfg.block_rv_full
    m_partial = torch.empty(n_kv * n_splits_alloc * n_rep, dtype=torch.float32, device=device)
    l_partial = torch.empty(n_kv * n_splits_alloc * n_rep, dtype=torch.float32, device=device)
    acc_partial = torch.empty(
        n_kv * n_splits_alloc * n_rep * head_dim, dtype=torch.float32, device=device
    )
    s_partial = torch.empty(
        n_kv * n_splits_alloc * n_rep * BLOCK_RV_FULL, dtype=torch.float32, device=device
    )

    grid = (n_kv, n_splits)
    _fused_decode_kernel[grid](
        query,
        token_factor_k, core_k, feature_factor_k,
        packed_k, scale_k, rotation_k,
        token_factor_v,
        packed_v, scale_v, rotation_v,
        cos, sin,
        tail_k_c, tail_v_c,
        m_partial, l_partial, acc_partial, s_partial,
        T, T_tail,
        tucker_k.token_rank, tucker_k.feature_rank, tucker_v.token_rank,
        head_dim, n_kv, n_rep, slot, query_position,
        sm_scale,
        n_splits_alloc, blocks_per_split, n_blocks_prefill, n_blocks_total,
        bits_k=bits_k, vpb_k=vpb_k, HAS_RESIDUAL_K=has_residual_k,
        bits_v=bits_v, vpb_v=vpb_v, HAS_RESIDUAL_V=has_residual_v,
        CAUSAL=causal,
        BLOCK_T=BLOCK_T_DECODE, BLOCK_H=BLOCK_H,
        BLOCK_RK=BLOCK_RK, BLOCK_FK=BLOCK_FK,
        BLOCK_RV_FULL=BLOCK_RV_FULL,
        BLOCK_D=BLOCK_D, BLOCK_DI=BLOCK_DI,
        num_stages=_cfg.num_stages,
    )
    return _FusedDecodePartials(
        m_partial=m_partial, l_partial=l_partial, acc_partial=acc_partial,
        s_partial=s_partial,
        n_splits=n_splits, n_splits_alloc=n_splits_alloc,
        n_kv=n_kv, n_rep=n_rep, n_q=n_q, head_dim=head_dim,
        block_h=BLOCK_H, block_d=BLOCK_D, device=device,
        core_v=core_v, feature_factor_v=feature_factor_v,
        token_rank_v=tucker_v.token_rank, feature_rank_v=tucker_v.feature_rank,
        slot=slot, rv_pad=BLOCK_RV_FULL,
    )


def _fused_decode_qrope_split_partials(
    tucker_k: TuckerGroupFactors,
    residual_k: ResidualPayload | None,
    tucker_v: TuckerGroupFactors,
    residual_v: ResidualPayload | None,
    slot: int,
    cos: torch.Tensor,
    sin: torch.Tensor,
    query: torch.Tensor,
    query_position: int,
    n_rep: int,
    tail_k: torch.Tensor | None = None,
    tail_v: torch.Tensor | None = None,
    sm_scale: float = 1.0,
    causal: bool = True,
) -> _FusedDecodePartials:
    if not TRITON_AVAILABLE:
        raise RuntimeError("fused_decode_attention_qrope_triton() needs triton")
    if not torch.cuda.is_available() or not tucker_k.core.is_cuda:
        raise RuntimeError(
            f"fused_decode_attention_qrope_triton() requires tucker tensors on a CUDA device, "
            f"got tucker_k.core.device={tucker_k.core.device}"
        )
    head_dim = tucker_k.head_dim
    if head_dim % 2 != 0:
        raise ValueError(
            "fused_decode_attention_qrope_triton: head_dim must be even for RoPE, "
            f"got {head_dim}"
        )

    n_kv = tucker_k.num_kv_heads
    T = tucker_k.seq_len
    n_q = query.shape[0]
    if n_q != n_kv * n_rep:
        raise ValueError(
            f"fused_decode_attention_qrope_triton: query has {n_q} rows, "
            f"expected n_kv*n_rep={n_kv * n_rep}"
        )
    device = tucker_k.core.device

    token_factor_k = tucker_k.token_factor.contiguous()
    core_k = tucker_k.core.contiguous()
    feature_factor_k = tucker_k.feature_factor.contiguous()
    token_factor_v = tucker_v.token_factor.contiguous()
    core_v = tucker_v.core.contiguous()
    feature_factor_v = tucker_v.feature_factor.contiguous()
    query = query.contiguous()
    cos = cos.contiguous()
    sin = sin.contiguous()

    has_residual_k = residual_k is not None and residual_k.bits > 0
    if has_residual_k:
        packed_k = residual_k.packed.contiguous()
        scale_k = residual_k.scale.contiguous()
        rotation_k = residual_k.rotation.contiguous()
        bits_k = residual_k.bits
        vpb_k = 1 if bits_k == 8 else 8 // bits_k
    else:
        packed_k = torch.empty(1, dtype=torch.uint8, device=device)
        scale_k = torch.empty(1, dtype=torch.float32, device=device)
        rotation_k = torch.empty(1, dtype=torch.float32, device=device)
        bits_k, vpb_k = 8, 1

    has_residual_v = residual_v is not None and residual_v.bits > 0
    if has_residual_v:
        packed_v = residual_v.packed.contiguous()
        scale_v = residual_v.scale.contiguous()
        rotation_v = residual_v.rotation.contiguous()
        bits_v = residual_v.bits
        vpb_v = 1 if bits_v == 8 else 8 // bits_v
    else:
        packed_v = torch.empty(1, dtype=torch.uint8, device=device)
        scale_v = torch.empty(1, dtype=torch.float32, device=device)
        rotation_v = torch.empty(1, dtype=torch.float32, device=device)
        bits_v, vpb_v = 8, 1

    has_tail = tail_k is not None and tail_k.shape[1] > 0
    if has_tail:
        T_tail = tail_k.shape[1]
        tail_k_c = tail_k.contiguous()
        tail_v_c = tail_v.contiguous()
    else:
        T_tail = 0
        tail_k_c = torch.empty(1, dtype=torch.float32, device=device)
        tail_v_c = torch.empty(1, dtype=torch.float32, device=device)

    _shape = launch_config.KernelShapeParams(
        token_rank_k=tucker_k.token_rank,
        feature_rank_k=tucker_k.feature_rank,
        token_rank_v=tucker_v.token_rank,
        head_dim=head_dim,
        n_rep=n_rep,
    )
    _limit_bytes = launch_config.query_device_shared_mem_limit(device)
    _selected = launch_config.select_launch_config(_shape, _limit_bytes)
    _cfg = _selected.config
    logger.info(
        "fused_decode_attention_qrope_triton: launch-config rung %d selected "
        "(num_stages=%d, rank_cap=%d, block_di=%d, block_t=%d), estimated "
        "%d bytes <= device limit %d bytes",
        _selected.rung_index, _cfg.num_stages, _cfg.rank_cap, _cfg.block_di,
        _cfg.block_t, _selected.estimated_bytes, _selected.limit_bytes,
    )

    BLOCK_RK = min(_cfg.block_rk, 16)
    BLOCK_FK = min(_cfg.block_fk, 16)
    BLOCK_D = _cfg.block_d

    BLOCK_H = 1
    BLOCK_DI = min(_cfg.block_di_eff, 16)
    BLOCK_T_DECODE = min(_cfg.block_t, 16)
    QROPE_NUM_STAGES = 1

    n_blocks_prefill = triton.cdiv(T, BLOCK_T_DECODE)
    n_blocks_total = n_blocks_prefill + triton.cdiv(T_tail, BLOCK_T_DECODE)
    n_splits_alloc = max(1, triton.cdiv(_SPLIT_WAVES * _num_sms(device), n_kv))
    n_splits = max(1, min(n_splits_alloc, n_blocks_total))
    blocks_per_split = triton.cdiv(n_blocks_total, n_splits)

    BLOCK_RV_FULL = _cfg.block_rv_full
    m_partial = torch.empty(n_kv * n_splits_alloc * n_rep, dtype=torch.float32, device=device)
    l_partial = torch.empty(n_kv * n_splits_alloc * n_rep, dtype=torch.float32, device=device)
    acc_partial = torch.empty(
        n_kv * n_splits_alloc * n_rep * head_dim, dtype=torch.float32, device=device
    )
    s_partial = torch.empty(
        n_kv * n_splits_alloc * n_rep * BLOCK_RV_FULL, dtype=torch.float32, device=device
    )

    grid = (n_kv, n_splits, n_rep)
    _fused_decode_qrope_kernel[grid](
        query,
        token_factor_k, core_k, feature_factor_k,
        packed_k, scale_k, rotation_k,
        token_factor_v,
        packed_v, scale_v, rotation_v,
        cos, sin,
        tail_k_c, tail_v_c,
        m_partial, l_partial, acc_partial, s_partial,
        T, T_tail,
        tucker_k.token_rank, tucker_k.feature_rank, tucker_v.token_rank,
        head_dim, n_kv, n_rep, slot, query_position,
        sm_scale,
        n_splits_alloc, blocks_per_split, n_blocks_prefill, n_blocks_total,
        bits_k=bits_k, vpb_k=vpb_k, HAS_RESIDUAL_K=has_residual_k,
        bits_v=bits_v, vpb_v=vpb_v, HAS_RESIDUAL_V=has_residual_v,
        CAUSAL=causal,
        BLOCK_T=BLOCK_T_DECODE, BLOCK_H=BLOCK_H, BLOCK_HT=BLOCK_T_DECODE,
        BLOCK_RK=BLOCK_RK, BLOCK_FK=BLOCK_FK,
        BLOCK_RV_FULL=BLOCK_RV_FULL,
        BLOCK_D=BLOCK_D, BLOCK_DI=BLOCK_DI,
        num_stages=QROPE_NUM_STAGES,
    )
    return _FusedDecodePartials(
        m_partial=m_partial, l_partial=l_partial, acc_partial=acc_partial,
        s_partial=s_partial,
        n_splits=n_splits, n_splits_alloc=n_splits_alloc,
        n_kv=n_kv, n_rep=n_rep, n_q=n_q, head_dim=head_dim,
        block_h=_cfg.block_h, block_d=BLOCK_D, device=device,
        core_v=core_v, feature_factor_v=feature_factor_v,
        token_rank_v=tucker_v.token_rank, feature_rank_v=tucker_v.feature_rank,
        slot=slot, rv_pad=BLOCK_RV_FULL,
    )


def _fused_decode_reduce(partials: _FusedDecodePartials) -> torch.Tensor:
    out = torch.empty(
        partials.n_q, partials.head_dim, dtype=torch.float32, device=partials.device
    )

    _reduce_shape = launch_config.ReduceKernelShapeParams(
        token_rank_v=partials.token_rank_v,
        feature_rank_v=partials.feature_rank_v,
        head_dim=partials.head_dim,
        n_rep=partials.n_rep,
    )
    _limit_bytes = launch_config.query_device_shared_mem_limit(partials.device)
    _selected = launch_config.select_reduce_launch_config(_reduce_shape, _limit_bytes)
    _cfg = _selected.config
    logger.info(
        "fused_decode_reduce: launch-config rung %d selected (num_stages=%d, "
        "block_fv=%d), estimated %d bytes <= device limit %d bytes",
        _selected.rung_index, _cfg.num_stages, _cfg.block_fv,
        _selected.estimated_bytes, _selected.limit_bytes,
    )

    if _cfg.block_rv_full != partials.rv_pad:
        raise RuntimeError(
            f"fused_decode_reduce: block_rv_full ({_cfg.block_rv_full}) != "
            f"partials.rv_pad ({partials.rv_pad})"
        )
    _fused_decode_reduce_kernel[(partials.n_kv,)](
        partials.m_partial, partials.l_partial, partials.acc_partial,
        partials.s_partial,
        partials.core_v, partials.feature_factor_v,
        out,
        partials.n_splits, partials.n_splits_alloc, partials.n_rep, partials.head_dim,
        partials.token_rank_v, partials.feature_rank_v, partials.n_kv, partials.slot,
        BLOCK_H=partials.block_h, BLOCK_D=partials.block_d,
        BLOCK_FV=_cfg.block_fv, BLOCK_RV_FULL=partials.rv_pad,
        num_stages=_cfg.num_stages,
    )
    return out


def fused_decode_attention_triton(
    tucker_k: TuckerGroupFactors,
    residual_k: ResidualPayload | None,
    tucker_v: TuckerGroupFactors,
    residual_v: ResidualPayload | None,
    slot: int,
    cos: torch.Tensor,
    sin: torch.Tensor,
    query: torch.Tensor,
    query_position: int,
    n_rep: int,
    tail_k: torch.Tensor | None = None,
    tail_v: torch.Tensor | None = None,
    sm_scale: float = 1.0,
    causal: bool = True,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    partials = _fused_decode_split_partials(
        tucker_k, residual_k, tucker_v, residual_v, slot, cos, sin, query,
        query_position, n_rep, tail_k=tail_k, tail_v=tail_v, sm_scale=sm_scale,
        causal=causal,
    )
    out = _fused_decode_reduce(partials)
    n_kv = partials.n_kv
    n_splits = partials.n_splits
    n_splits_alloc = partials.n_splits_alloc
    n_rep = partials.n_rep
    l_partial = partials.l_partial

    l_launched = l_partial.view(n_kv, n_splits_alloc, n_rep)[:, :n_splits, :]
    if not bool(torch.isfinite(l_launched).all()):
        raise FloatingPointError(
            "fused_decode_attention_triton: online-softmax denominator "
            "contains NaN/inf"
        )
    return out if out_dtype == torch.float32 else out.to(out_dtype)


def fused_decode_attention_qrope_triton(
    tucker_k: TuckerGroupFactors,
    residual_k: ResidualPayload | None,
    tucker_v: TuckerGroupFactors,
    residual_v: ResidualPayload | None,
    slot: int,
    cos: torch.Tensor,
    sin: torch.Tensor,
    query: torch.Tensor,
    query_position: int,
    n_rep: int,
    tail_k: torch.Tensor | None = None,
    tail_v: torch.Tensor | None = None,
    sm_scale: float = 1.0,
    causal: bool = True,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    partials = _fused_decode_qrope_split_partials(
        tucker_k, residual_k, tucker_v, residual_v, slot, cos, sin, query,
        query_position, n_rep, tail_k=tail_k, tail_v=tail_v, sm_scale=sm_scale,
        causal=causal,
    )
    out = _fused_decode_reduce(partials)
    n_kv = partials.n_kv
    n_splits = partials.n_splits
    n_splits_alloc = partials.n_splits_alloc
    n_rep = partials.n_rep
    l_partial = partials.l_partial
    l_launched = l_partial.view(n_kv, n_splits_alloc, n_rep)[:, :n_splits, :]
    if not bool(torch.isfinite(l_launched).all()):
        raise FloatingPointError(
            "fused_decode_attention_qrope_triton: online-softmax denominator "
            "contains NaN/inf"
        )
    return out if out_dtype == torch.float32 else out.to(out_dtype)


def fused_decode_attention(
    tucker_k: TuckerGroupFactors,
    residual_k: ResidualPayload | None,
    tucker_v: TuckerGroupFactors,
    residual_v: ResidualPayload | None,
    slot: int,
    cos: torch.Tensor,
    sin: torch.Tensor,
    query: torch.Tensor,
    query_position: int,
    n_rep: int,
    tail_k: torch.Tensor | None = None,
    tail_v: torch.Tensor | None = None,
    sm_scale: float = 1.0,
    causal: bool = True,
    out_dtype: torch.dtype = torch.float32,
    *,
    use_qrope_transfer: bool = False,
) -> torch.Tensor:
    backend = select_backend(tucker_k.core.device)
    logger.info(
        "fused_decode_attention dispatch: backend=%s device=%s slot=%s n_rep=%s",
        backend, tucker_k.core.device, slot, n_rep,
    )
    if backend == "triton":
        if use_qrope_transfer:
            return fused_decode_attention_qrope_triton(
                tucker_k, residual_k, tucker_v, residual_v, slot, cos, sin, query,
                query_position, n_rep, tail_k=tail_k, tail_v=tail_v, sm_scale=sm_scale,
                causal=causal, out_dtype=out_dtype,
            )
        return fused_decode_attention_triton(
            tucker_k, residual_k, tucker_v, residual_v, slot, cos, sin, query,
            query_position, n_rep, tail_k=tail_k, tail_v=tail_v, sm_scale=sm_scale,
            causal=causal, out_dtype=out_dtype,
        )
    if use_qrope_transfer:
        out = fused_decode_attention_qrope_cpu(
            tucker_k, residual_k, tucker_v, residual_v, slot, cos, sin, query,
            query_position, n_rep, tail_k=tail_k, tail_v=tail_v, sm_scale=sm_scale,
            causal=causal,
        )
    else:
        out = fused_decode_attention_cpu(
            tucker_k, residual_k, tucker_v, residual_v, slot, cos, sin, query,
            query_position, n_rep, tail_k=tail_k, tail_v=tail_v, sm_scale=sm_scale, causal=causal,
        )
    return out if out_dtype == torch.float32 else out.to(out_dtype)
