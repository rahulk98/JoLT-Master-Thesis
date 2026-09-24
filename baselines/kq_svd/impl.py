from __future__ import annotations

from dataclasses import dataclass, field

import torch

from kv_methods.contract import Compressor
from kv_methods.registry import METHODS, register


@dataclass
class KQSvdFactors:
    K_tilde: torch.Tensor
    B_k: torch.Tensor
    V_tilde: torch.Tensor
    Vh_v: torch.Tensor


@dataclass
class KQSvdState:
    factors: dict[int, KQSvdFactors]
    rank_k: int
    rank_v: int
    persistent_bytes: int
    original_bytes: int
    recon: dict[int, tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)


def _solve_rank(T: int, d_h: int, target_ratio: float) -> int:
    r = int(round(T * d_h / (float(target_ratio) * (T + d_h))))
    return max(1, min(r, min(T, d_h)))


class KQSvdCompressor(Compressor):
    k_space = "pre_rope"
    needs_q = True
    name = "kq_svd"

    def fit(
        self,
        k_per_layer: dict[int, torch.Tensor],
        v_per_layer: dict[int, torch.Tensor],
        target_ratio: float,
        dtype_bytes: int = 2,
        *,
        q_per_layer: dict[int, torch.Tensor] | None = None,
    ) -> KQSvdState:
        if q_per_layer is None:
            raise ValueError("kq_svd requires q_per_layer (set needs_q=True)")
        first_k = next(iter(k_per_layer.values()))
        first_q = next(iter(q_per_layer.values()))
        n_kv, T, d_h = first_k.shape
        n_q = first_q.shape[0]
        if n_q % n_kv != 0:
            raise ValueError(f"n_q ({n_q}) must be divisible by n_kv ({n_kv})")
        q_per_kv = n_q // n_kv

        r_k = _solve_rank(T, d_h, float(target_ratio))
        r_v = _solve_rank(T, d_h, float(target_ratio))

        factors: dict[int, KQSvdFactors] = {}
        stored_elems = 0
        for layer_idx in sorted(k_per_layer):
            K = k_per_layer[layer_idx]
            V = v_per_layer[layer_idx]
            Q = q_per_layer[layer_idx]
            Tq = Q.shape[1]

            Q_stack = Q.view(n_kv, q_per_kv, Tq, d_h).reshape(n_kv, q_per_kv * Tq, d_h)

            Qk, Rk = torch.linalg.qr(K)
            Qq, Rq = torch.linalg.qr(Q_stack)
            Us, _S, _Vs = torch.linalg.svd(Rk @ Rq.transpose(-1, -2), full_matrices=False)
            K_tilde = (Qk @ Us)[:, :, :r_k].contiguous()
            B_k = (K.transpose(-1, -2) @ K_tilde).contiguous()

            Uv, Sv, Vhv = torch.linalg.svd(V, full_matrices=False)
            V_tilde = (Uv[:, :, :r_v] * Sv[:, :r_v].unsqueeze(1)).contiguous()
            Vh_v = Vhv[:, :r_v, :].contiguous()

            factors[layer_idx] = KQSvdFactors(
                K_tilde=K_tilde, B_k=B_k, V_tilde=V_tilde, Vh_v=Vh_v
            )
            stored_elems += (
                K_tilde.numel() + B_k.numel() + V_tilde.numel() + Vh_v.numel()
            )

        n_layers = len(k_per_layer)
        original_bytes = 2 * n_layers * n_kv * T * d_h * dtype_bytes

        return KQSvdState(
            factors=factors,
            rank_k=r_k,
            rank_v=r_v,
            persistent_bytes=int(stored_elems * dtype_bytes),
            original_bytes=int(original_bytes),
        )

    def begin_forward(self, state: KQSvdState) -> None:
        return

    def reconstruct(
        self, state: KQSvdState, layer_idx: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if layer_idx in state.recon:
            return state.recon[layer_idx]
        f = state.factors[layer_idx]
        K_hat = f.K_tilde @ f.B_k.transpose(-1, -2)
        V_hat = f.V_tilde @ f.Vh_v
        state.recon[layer_idx] = (K_hat, V_hat)
        return K_hat, V_hat

    def persistent_bytes(self, state: KQSvdState) -> int:
        return state.persistent_bytes

    def original_bytes(self, state: KQSvdState) -> int:
        return state.original_bytes


def _make() -> KQSvdCompressor:
    return KQSvdCompressor()


if "kq_svd" not in METHODS:
    register("kq_svd")(_make)
