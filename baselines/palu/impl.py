from __future__ import annotations

from dataclasses import dataclass, field

import torch

from kv_methods.contract import Compressor
from kv_methods.registry import METHODS, register


GROUP_SIZE_DEFAULT = 4


@dataclass
class PaluLayerPack:
    H_k: torch.Tensor
    B_k: torch.Tensor
    H_v: torch.Tensor
    B_v: torch.Tensor


@dataclass
class PaluState:
    packs: dict[int, PaluLayerPack]
    n_groups: int
    group_size: int
    T: int
    d_h: int
    rank_k: int
    rank_v: int
    persistent_bytes: int
    original_bytes: int
    recon: dict[int, tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)


def _solve_rank(s: int, T: int, d_h: int, target_ratio: float) -> int:
    if target_ratio <= 0:
        raise ValueError(f"target_ratio must be positive, got {target_ratio}")
    r = int(round(T * s * d_h / (target_ratio * (T + s * d_h))))
    return max(1, min(r, min(T, s * d_h)))


def _glrd_factors(
    X: torch.Tensor, n_groups: int, s: int, r: int
) -> tuple[torch.Tensor, torch.Tensor]:
    n_kv, T, d_h = X.shape

    Xg = X.view(n_groups, s, T, d_h).permute(0, 2, 1, 3).reshape(n_groups, T, s * d_h)
    U, S, Vh = torch.linalg.svd(Xg, full_matrices=False)
    sqrt_S = S[:, :r].clamp_min(0).sqrt()
    H = (U[:, :, :r] * sqrt_S.unsqueeze(1)).contiguous()
    B = (sqrt_S.unsqueeze(-1) * Vh[:, :r, :]).contiguous()
    return H, B


class PaluGLRDCompressor(Compressor):
    k_space = "pre_rope"
    needs_q = False
    name = "palu_glrp"

    def __init__(self, group_size: int = GROUP_SIZE_DEFAULT):
        self.group_size = int(group_size)

    def fit(
        self,
        k_per_layer: dict[int, torch.Tensor],
        v_per_layer: dict[int, torch.Tensor],
        target_ratio: float,
        dtype_bytes: int = 2,
        *,
        q_per_layer: dict[int, torch.Tensor] | None = None,
    ) -> PaluState:
        first = next(iter(k_per_layer.values()))
        n_kv, T, d_h = first.shape
        s = self.group_size
        if n_kv % s != 0:
            raise ValueError(f"palu_glrp requires n_kv ({n_kv}) divisible by group_size ({s})")
        n_groups = n_kv // s

        r_k = _solve_rank(s, T, d_h, float(target_ratio))
        r_v = _solve_rank(s, T, d_h, float(target_ratio))

        packs: dict[int, PaluLayerPack] = {}
        for layer_idx in sorted(k_per_layer):
            H_k, B_k = _glrd_factors(k_per_layer[layer_idx], n_groups, s, r_k)
            H_v, B_v = _glrd_factors(v_per_layer[layer_idx], n_groups, s, r_v)
            packs[layer_idx] = PaluLayerPack(H_k=H_k, B_k=B_k, H_v=H_v, B_v=B_v)

        n_layers = len(k_per_layer)
        original_bytes = 2 * n_layers * n_kv * T * d_h * dtype_bytes

        per_layer_bytes = (
            n_groups * (r_k + r_v) * (T + s * d_h) * dtype_bytes
        )
        persistent_bytes = n_layers * per_layer_bytes

        return PaluState(
            packs=packs,
            n_groups=n_groups,
            group_size=s,
            T=T,
            d_h=d_h,
            rank_k=r_k,
            rank_v=r_v,
            persistent_bytes=int(persistent_bytes),
            original_bytes=int(original_bytes),
        )

    def begin_forward(self, state: PaluState) -> None:
        return

    def reconstruct(
        self, state: PaluState, layer_idx: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if layer_idx in state.recon:
            return state.recon[layer_idx]
        p = state.packs[layer_idx]
        s = state.group_size
        T = state.T
        d_h = state.d_h
        n_kv = state.n_groups * s

        def _assemble(H: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
            Xg_hat = torch.bmm(H, B)

            return (
                Xg_hat.view(state.n_groups, T, s, d_h)
                .permute(0, 2, 1, 3)
                .reshape(n_kv, T, d_h)
                .contiguous()
            )

        K_hat = _assemble(p.H_k, p.B_k)
        V_hat = _assemble(p.H_v, p.B_v)
        state.recon[layer_idx] = (K_hat, V_hat)
        return K_hat, V_hat

    def persistent_bytes(self, state: PaluState) -> int:
        return state.persistent_bytes

    def original_bytes(self, state: PaluState) -> int:
        return state.original_bytes


def _make() -> PaluGLRDCompressor:
    return PaluGLRDCompressor(group_size=GROUP_SIZE_DEFAULT)


if "palu_glrp" not in METHODS:
    register("palu_glrp")(_make)
