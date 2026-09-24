from __future__ import annotations

import contextlib
from dataclasses import dataclass, field

import torch

from kv_methods.contract import Compressor
from kv_methods.registry import METHODS, register
from kv_methods._quant_rank import max_rank_within_budget
from kv_compress.residuals._quant import payload_quant_bytes, quantize_dequantize_block


WINDOW_DEFAULT = 4

KV_RANK_RATIO = 1.5

_LOWRANK_OVERSAMPLE = 8
_LOWRANK_NITER = 2

_LOWRANK_SEED = 0


@contextlib.contextmanager
def _seeded_rng(seed: int):
    state = torch.random.get_rng_state()
    try:
        torch.manual_seed(seed)
        yield
    finally:
        torch.random.set_rng_state(state)


def _cross_layer_svd_lowrank(
    tensor: torch.Tensor, rank: int, quantizer=None
) -> torch.Tensor:
    bs, nh, sl, hd = tensor.shape
    tensor_reshaped = tensor.transpose(1, 2).reshape(bs, sl, nh * hd)

    q = min(rank + _LOWRANK_OVERSAMPLE, min(tensor_reshaped.shape[-2:]))
    with _seeded_rng(_LOWRANK_SEED):
        U, S, V = torch.svd_lowrank(tensor_reshaped, q=q, niter=_LOWRANK_NITER)

    U_trunc = U[:, :, :rank]
    S_trunc = S[:, :rank]
    Vt_trunc = V[:, :, :rank].transpose(1, 2)

    sqrt_S = torch.sqrt(S_trunc)
    U_scaled = U_trunc * sqrt_S.unsqueeze(1)
    Vt_scaled = sqrt_S.unsqueeze(-1) * Vt_trunc

    U_final = quantizer(U_scaled) if quantizer is not None else U_scaled
    Vt_final = Vt_scaled

    approx = torch.matmul(U_final, Vt_final)
    return approx.view(bs, sl, nh, hd).transpose(1, 2)


@dataclass
class XKVState:
    groups: list[list[int]]
    n_kv: int
    T: int
    d_h: int
    L: int
    k_group_ranks: list[int]
    v_group_ranks: list[int]
    persistent_bytes: int
    original_bytes: int
    recon: dict[int, tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)


def _consecutive_groups(ordered_layers: list[int], window: int) -> list[list[int]]:
    return [ordered_layers[i : i + window] for i in range(0, len(ordered_layers), window)]


def _side_bytes(T: int, F: int, r: int, dtype_bytes: int, quant_bits: int | None) -> int:
    if quant_bits is None:
        return int(r * (T + F) * dtype_bytes)
    return int(payload_quant_bytes((1, T, r), quant_bits) + r * F * dtype_bytes)


def _solve_rank_pair(
    T: int, F: int, target_ratio: float, dtype_bytes: int, quant_bits: int | None
) -> tuple[int, int]:
    if target_ratio <= 0:
        raise ValueError(f"target_ratio must be positive, got {target_ratio}")
    r_max = min(T, F)

    budget = 2 * T * F * dtype_bytes / float(target_ratio)

    def combined_bytes(r_k: int) -> int:
        r_v = min(max(1, round(r_k * KV_RANK_RATIO)), r_max)
        return _side_bytes(T, F, r_k, dtype_bytes, quant_bits) + _side_bytes(
            T, F, r_v, dtype_bytes, quant_bits
        )

    r_k = max_rank_within_budget(combined_bytes, r_max, budget)
    r_k = max(1, min(r_k, r_max))
    r_v = max(1, min(round(r_k * KV_RANK_RATIO), r_max))
    return r_k, r_v


class XKVCompressor(Compressor):
    k_space = "pre_rope"
    needs_q = False
    name = "xkv"

    def __init__(
        self, layer_group_size: int = WINDOW_DEFAULT, quant_bits: int | None = None
    ):
        self.L = int(layer_group_size)

        self.quant_bits = quant_bits

    def fit(
        self,
        k_per_layer: dict[int, torch.Tensor],
        v_per_layer: dict[int, torch.Tensor],
        target_ratio: float,
        dtype_bytes: int = 2,
        *,
        q_per_layer: dict[int, torch.Tensor] | None = None,
    ) -> XKVState:
        ordered = sorted(k_per_layer)
        groups = _consecutive_groups(ordered, self.L)

        first = next(iter(k_per_layer.values()))
        n_kv, T, d_h = first.shape

        quant_bits = None if self.quant_bits is None else int(self.quant_bits)
        quantizer = None
        if quant_bits is not None:
            def quantizer(t: torch.Tensor) -> torch.Tensor:
                t_hat, _ = quantize_dequantize_block(t, quant_bits)
                return t_hat

        recon: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        k_group_ranks: list[int] = []
        v_group_ranks: list[int] = []
        compressed_bytes = 0

        for group in groups:
            W_g = len(group)
            F = W_g * n_kv * d_h

            r_k, r_v = _solve_rank_pair(T, F, float(target_ratio), dtype_bytes, quant_bits)

            sides = {}
            for side, per_layer, r_side in (
                ("k", k_per_layer, r_k),
                ("v", v_per_layer, r_v),
            ):
                X = torch.cat([per_layer[i] for i in group], dim=0).unsqueeze(0)
                approx = _cross_layer_svd_lowrank(X, rank=r_side, quantizer=quantizer)
                sides[side] = torch.split(approx.squeeze(0), n_kv, dim=0)
                compressed_bytes += _side_bytes(T, F, r_side, dtype_bytes, quant_bits)

            for slot, layer_idx in enumerate(group):
                recon[layer_idx] = (
                    sides["k"][slot].contiguous(),
                    sides["v"][slot].contiguous(),
                )
            k_group_ranks.append(r_k)
            v_group_ranks.append(r_v)

        original_bytes = 2 * len(ordered) * n_kv * T * d_h * dtype_bytes
        return XKVState(
            groups=groups,
            n_kv=n_kv,
            T=T,
            d_h=d_h,
            L=self.L,
            k_group_ranks=k_group_ranks,
            v_group_ranks=v_group_ranks,
            persistent_bytes=int(compressed_bytes),
            original_bytes=int(original_bytes),
            recon=recon,
        )

    def begin_forward(self, state: XKVState) -> None:
        return

    def reconstruct(
        self, state: XKVState, layer_idx: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return state.recon[layer_idx]

    def persistent_bytes(self, state: XKVState) -> int:
        return state.persistent_bytes

    def original_bytes(self, state: XKVState) -> int:
        return state.original_bytes


def _make() -> XKVCompressor:
    return XKVCompressor(layer_group_size=WINDOW_DEFAULT)


if "xkv" not in METHODS:
    register("xkv")(_make)
