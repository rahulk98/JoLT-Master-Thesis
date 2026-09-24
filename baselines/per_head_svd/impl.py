from __future__ import annotations

from dataclasses import dataclass, field

import torch

from kv_methods.contract import Compressor
from kv_methods.registry import METHODS, register
from kv_methods._quant_rank import max_rank_within_budget
from kv_compress.residuals._quant import payload_quant_bytes, quantize_dequantize_block


@dataclass
class PerHeadSVDFactors:
    U_k: torch.Tensor
    S_k: torch.Tensor
    Vh_k: torch.Tensor
    U_v: torch.Tensor
    S_v: torch.Tensor
    Vh_v: torch.Tensor


@dataclass
class PerHeadSVDState:
    factors: dict[int, PerHeadSVDFactors]
    rank_k: int
    rank_v: int
    persistent_bytes: int
    original_bytes: int
    recon: dict[int, tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)


def _solve_rank(T: int, d_h: int, target_ratio: float) -> int:
    r = int(round(T * d_h / (target_ratio * (T + d_h + 1))))
    return max(1, min(r, min(T, d_h)))


def _factors_bytes(n_kv: int, T: int, d_h: int, r: int, dtype_bytes: int) -> int:
    return int(n_kv * (T * r + r + r * d_h) * dtype_bytes)


def _factors_bytes_quantized(n_kv: int, T: int, d_h: int, r: int, bits: int) -> int:
    return (
        payload_quant_bytes((n_kv, T, r), bits)
        + payload_quant_bytes((n_kv, r), bits)
        + payload_quant_bytes((n_kv, r, d_h), bits)
    )


def _solve_rank_quantized(
    n_kv: int, T: int, d_h: int, target_ratio: float, bits: int, dtype_bytes: int
) -> int:
    original_per_layer = 2 * n_kv * T * d_h * dtype_bytes
    side_budget = (original_per_layer / float(target_ratio)) / 2.0
    r_max = min(T, d_h)
    r = max_rank_within_budget(
        lambda rr: _factors_bytes_quantized(n_kv, T, d_h, rr, bits),
        r_max,
        side_budget,
    )
    return max(1, min(r, r_max))


def _quantize_factors(f: PerHeadSVDFactors, bits: int) -> tuple[PerHeadSVDFactors, int]:
    Uk_hat, uk_b = quantize_dequantize_block(f.U_k, bits)
    Sk_hat, sk_b = quantize_dequantize_block(f.S_k, bits)
    Vhk_hat, vhk_b = quantize_dequantize_block(f.Vh_k, bits)
    Uv_hat, uv_b = quantize_dequantize_block(f.U_v, bits)
    Sv_hat, sv_b = quantize_dequantize_block(f.S_v, bits)
    Vhv_hat, vv_b = quantize_dequantize_block(f.Vh_v, bits)
    total = uk_b + sk_b + vhk_b + uv_b + sv_b + vv_b
    return (
        PerHeadSVDFactors(
            U_k=Uk_hat, S_k=Sk_hat, Vh_k=Vhk_hat,
            U_v=Uv_hat, S_v=Sv_hat, Vh_v=Vhv_hat,
        ),
        total,
    )


class PerHeadSVDCompressor(Compressor):
    k_space = "pre_rope"
    needs_q = False
    name = "per_head_svd"

    def __init__(self, quant_bits: int | None = None):
        self.quant_bits = quant_bits

    def fit(
        self,
        k_per_layer: dict[int, torch.Tensor],
        v_per_layer: dict[int, torch.Tensor],
        target_ratio: float,
        dtype_bytes: int = 2,
        *,
        q_per_layer: dict[int, torch.Tensor] | None = None,
    ) -> PerHeadSVDState:
        if target_ratio <= 0:
            raise ValueError(f"target_ratio must be positive, got {target_ratio}")

        first = next(iter(k_per_layer.values()))
        n_kv, T, d_h = first.shape

        if self.quant_bits is None:
            r_k = _solve_rank(T, d_h, float(target_ratio))
            r_v = _solve_rank(T, d_h, float(target_ratio))
        else:
            r_k = _solve_rank_quantized(
                n_kv, T, d_h, float(target_ratio), self.quant_bits, dtype_bytes
            )
            r_v = r_k

        factors: dict[int, PerHeadSVDFactors] = {}
        quantized_bytes = 0
        for layer_idx in sorted(k_per_layer):
            K = k_per_layer[layer_idx]
            V = v_per_layer[layer_idx]

            Uk, Sk, Vhk = torch.linalg.svd(K, full_matrices=False)
            Uv, Sv, Vhv = torch.linalg.svd(V, full_matrices=False)
            f = PerHeadSVDFactors(
                U_k=Uk[:, :, :r_k].contiguous(),
                S_k=Sk[:, :r_k].contiguous(),
                Vh_k=Vhk[:, :r_k, :].contiguous(),
                U_v=Uv[:, :, :r_v].contiguous(),
                S_v=Sv[:, :r_v].contiguous(),
                Vh_v=Vhv[:, :r_v, :].contiguous(),
            )
            if self.quant_bits is not None:
                f, layer_bytes = _quantize_factors(f, self.quant_bits)
                quantized_bytes += layer_bytes
            factors[layer_idx] = f

        n_layers = len(k_per_layer)
        original_bytes = 2 * n_layers * n_kv * T * d_h * dtype_bytes
        if self.quant_bits is not None:
            persistent_bytes = quantized_bytes
        else:
            per_layer = _factors_bytes(n_kv, T, d_h, r_k, dtype_bytes) + _factors_bytes(
                n_kv, T, d_h, r_v, dtype_bytes
            )
            persistent_bytes = n_layers * per_layer

        return PerHeadSVDState(
            factors=factors,
            rank_k=r_k,
            rank_v=r_v,
            persistent_bytes=int(persistent_bytes),
            original_bytes=int(original_bytes),
        )

    def begin_forward(self, state: PerHeadSVDState) -> None:
        return

    def reconstruct(
        self, state: PerHeadSVDState, layer_idx: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if layer_idx in state.recon:
            return state.recon[layer_idx]
        f = state.factors[layer_idx]

        K_hat = (f.U_k * f.S_k.unsqueeze(1)) @ f.Vh_k
        V_hat = (f.U_v * f.S_v.unsqueeze(1)) @ f.Vh_v
        state.recon[layer_idx] = (K_hat, V_hat)
        return K_hat, V_hat

    def persistent_bytes(self, state: PerHeadSVDState) -> int:
        return state.persistent_bytes

    def original_bytes(self, state: PerHeadSVDState) -> int:
        return state.original_bytes


def _make() -> PerHeadSVDCompressor:
    return PerHeadSVDCompressor()


if "per_head_svd" not in METHODS:
    register("per_head_svd")(_make)
