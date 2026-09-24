from __future__ import annotations

from dataclasses import dataclass, field

import torch

from kv_methods.contract import Compressor
from kv_methods.registry import METHODS, register

from baselines.recalkv.vendor.svd_linear_excerpt import (
    center_matrix,
    compute_gram_matrix,
    greedy_grouping,
)


GROUP_SIZE_DEFAULT = 4

_INT64_BYTES = 8


@dataclass
class RecalKVLayerPack:
    head_order: torch.Tensor
    H_k: torch.Tensor
    B_k: torch.Tensor
    H_v: torch.Tensor
    B_v: torch.Tensor


@dataclass
class RecalKVState:
    packs: dict[int, RecalKVLayerPack]
    n_groups: int
    group_size: int
    T: int
    d_h: int
    rank_k: int
    rank_v: int
    persistent_bytes: int
    original_bytes: int
    recon: dict[int, tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)


def _solve_rank_k(
    n_kv: int, T: int, d_h: int, n_groups: int, s: int, target_ratio: float
) -> int:
    if target_ratio <= 0:
        raise ValueError(f"target_ratio must be positive, got {target_ratio}")
    r = int(round(n_kv * T * d_h / (target_ratio * (n_groups * T + n_kv * d_h))))
    return max(1, min(r, min(T, s * d_h)))


def _solve_rank_v(n_kv: int, T: int, d_h: int, target_ratio: float) -> int:
    if target_ratio <= 0:
        raise ValueError(f"target_ratio must be positive, got {target_ratio}")
    r = int(round(n_kv * T * d_h / (target_ratio * (T + n_kv * d_h))))
    return max(1, min(r, min(T, n_kv * d_h)))


def _hsic_from_gh(GHX: torch.Tensor, GHY: torch.Tensor, n: int) -> torch.Tensor:
    return torch.trace(torch.mm(GHX, GHY)) / (n - 1) ** 2


def _hsr_head_order(K: torch.Tensor, n_groups: int, s: int) -> torch.Tensor:
    n_kv, T, _ = K.shape
    device = K.device
    H = (torch.eye(T) - torch.ones((T, T)) / T).to(device)

    grams: list[torch.Tensor | None] = [
        compute_gram_matrix(center_matrix(K[i])) for i in range(n_kv)
    ]
    GH: list[torch.Tensor] = []
    self_hsic: list[torch.Tensor] = []
    for i in range(n_kv):
        gh = torch.mm(grams[i], H)
        GH.append(gh)
        self_hsic.append(_hsic_from_gh(gh, gh, T).to(torch.float32))
        grams[i] = None

    cka = torch.zeros(n_kv, n_kv, device=device)
    for i in range(n_kv):
        for j in range(i + 1, n_kv):
            hsic_ij = _hsic_from_gh(GH[i], GH[j], T)
            v = hsic_ij.to(torch.float32) / torch.sqrt(self_hsic[i] * self_hsic[j])
            cka[i, j] = v
            cka[j, i] = v
    groups = greedy_grouping(cka, num_groups=n_groups, group_size=s)
    order = [head for group in groups for head in group]
    return torch.tensor(order, dtype=torch.int64, device=K.device)


def _truncated_svd_factors(
    X: torch.Tensor, r: int
) -> tuple[torch.Tensor, torch.Tensor]:
    U, S, Vh = torch.linalg.svd(X, full_matrices=False)
    sqrt_S = S[..., :r].clamp_min(0).sqrt()
    H = (U[..., :, :r] * sqrt_S.unsqueeze(-2)).contiguous()
    B = (sqrt_S.unsqueeze(-1) * Vh[..., :r, :]).contiguous()
    return H, B


class RecalKVCompressor(Compressor):
    k_space = "pre_rope"
    needs_q = False
    name = "recalkv"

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
    ) -> RecalKVState:
        first = next(iter(k_per_layer.values()))
        n_kv, T, d_h = first.shape
        s = self.group_size
        if n_kv % s != 0:
            raise ValueError(f"recalkv requires n_kv ({n_kv}) divisible by group_size ({s})")
        n_groups = n_kv // s

        r_k = _solve_rank_k(n_kv, T, d_h, n_groups, s, float(target_ratio))
        r_v = _solve_rank_v(n_kv, T, d_h, float(target_ratio))

        packs: dict[int, RecalKVLayerPack] = {}
        for layer_idx in sorted(k_per_layer):
            K = k_per_layer[layer_idx]
            V = v_per_layer[layer_idx]

            head_order = _hsr_head_order(K, n_groups, s)

            Kg = (
                K[head_order]
                .view(n_groups, s, T, d_h)
                .permute(0, 2, 1, 3)
                .reshape(n_groups, T, s * d_h)
            )
            H_k, B_k = _truncated_svd_factors(Kg, r_k)

            V_flat = V.permute(1, 0, 2).reshape(T, n_kv * d_h)
            H_v, B_v = _truncated_svd_factors(V_flat, r_v)

            packs[layer_idx] = RecalKVLayerPack(
                head_order=head_order, H_k=H_k, B_k=B_k, H_v=H_v, B_v=B_v
            )

        n_layers = len(k_per_layer)
        original_bytes = 2 * n_layers * n_kv * T * d_h * dtype_bytes
        factor_elems = n_groups * r_k * (T + s * d_h) + r_v * (T + n_kv * d_h)
        per_layer_bytes = factor_elems * dtype_bytes + n_kv * _INT64_BYTES
        persistent_bytes = n_layers * per_layer_bytes

        return RecalKVState(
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

    def begin_forward(self, state: RecalKVState) -> None:
        return

    def reconstruct(
        self, state: RecalKVState, layer_idx: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if layer_idx in state.recon:
            return state.recon[layer_idx]
        p = state.packs[layer_idx]
        s = state.group_size
        T = state.T
        d_h = state.d_h
        n_kv = state.n_groups * s

        Kg_hat = torch.bmm(p.H_k, p.B_k)
        K_sorted = (
            Kg_hat.view(state.n_groups, T, s, d_h)
            .permute(0, 2, 1, 3)
            .reshape(n_kv, T, d_h)
        )
        K_hat = torch.empty_like(K_sorted)
        K_hat[p.head_order] = K_sorted
        K_hat = K_hat.contiguous()

        V_flat_hat = p.H_v @ p.B_v
        V_hat = V_flat_hat.view(T, n_kv, d_h).permute(1, 0, 2).contiguous()

        state.recon[layer_idx] = (K_hat, V_hat)
        return K_hat, V_hat

    def persistent_bytes(self, state: RecalKVState) -> int:
        return state.persistent_bytes

    def original_bytes(self, state: RecalKVState) -> int:
        return state.original_bytes


def _make() -> RecalKVCompressor:
    return RecalKVCompressor(group_size=GROUP_SIZE_DEFAULT)


if "recalkv" not in METHODS:
    register("recalkv")(_make)
