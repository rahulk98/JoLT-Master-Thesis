from __future__ import annotations

from dataclasses import dataclass

import torch

from .contract import Compressor


@dataclass
class ReconstructionErrorResult:
    rel_err_k_mean: float
    rel_err_v_mean: float
    rel_err_k_per_layer: list[float]
    rel_err_v_per_layer: list[float]
    achieved_ratio: float
    persistent_bytes: int
    original_bytes: int


def reconstruction_error(
    compressor: Compressor,
    k_per_layer: dict[int, torch.Tensor],
    v_per_layer: dict[int, torch.Tensor],
    target_ratio: float,
    dtype_bytes: int = 2,
    q_per_layer: dict[int, torch.Tensor] | None = None,
) -> ReconstructionErrorResult:
    state = compressor.fit(
        k_per_layer,
        v_per_layer,
        target_ratio,
        dtype_bytes,
        q_per_layer=q_per_layer,
    )

    errs_k: list[float] = []
    errs_v: list[float] = []
    for layer_idx in sorted(k_per_layer):
        k_hat, v_hat = compressor.reconstruct(state, layer_idx)
        k = k_per_layer[layer_idx]
        v = v_per_layer[layer_idx]
        err_k = (k - k_hat.to(k.dtype).to(k.device)).norm() / k.norm()
        err_v = (v - v_hat.to(v.dtype).to(v.device)).norm() / v.norm()
        errs_k.append(float(err_k.item()))
        errs_v.append(float(err_v.item()))

    p = compressor.persistent_bytes(state)
    o = compressor.original_bytes(state)
    return ReconstructionErrorResult(
        rel_err_k_mean=sum(errs_k) / len(errs_k),
        rel_err_v_mean=sum(errs_v) / len(errs_v),
        rel_err_k_per_layer=errs_k,
        rel_err_v_per_layer=errs_v,
        achieved_ratio=float(o) / float(max(1, p)),
        persistent_bytes=int(p),
        original_bytes=int(o),
    )
