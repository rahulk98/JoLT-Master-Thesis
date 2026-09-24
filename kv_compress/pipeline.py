from __future__ import annotations

import time

import torch

from .allocation.base import BudgetSpec
from .allocation.memory import mem_original, mem_tucker4d_compressed
from .residuals.jl_rotated import JLRotatedResidual


def normalize_layers(
    layers: dict[int, dict[str, torch.Tensor]],
    k_target_resolved: str,
) -> dict[int, dict[str, torch.Tensor]]:
    out: dict[int, dict[str, torch.Tensor]] = {}
    k_key = "k_post_rope" if k_target_resolved == "post_rope" else "k_pre_rope"
    for idx, t in layers.items():
        k = t[k_key]
        if k is None:
            raise ValueError(f"layer {idx}: requested {k_key} is None")
        v = t["v"]
        out[idx] = {
            "k": k.detach().to(torch.float32),
            "v": v.detach().to(torch.float32),
        }
    return out


def stack_groups(
    layers_kv: dict[int, dict[str, torch.Tensor]],
    groups: list[list[int]],
    kind: str,
):
    from .utils.tensors import stack_layer_group
    return [stack_layer_group(layers_kv, g, kind) for g in groups]


def evaluate_joint_allocation(
    decomp,
    allocator,
    k_groups: list[torch.Tensor],
    v_groups: list[torch.Tensor],
    target_ratio: float,
    dtype_bytes: int,
    frozen_allocation: tuple | None = None,
) -> dict:
    budget = BudgetSpec(mode="ratio", value=target_ratio, dtype_bytes=dtype_bytes)
    t0 = time.time()
    if frozen_allocation is not None:
        rk, rv, bk, bv = frozen_allocation
    else:
        rk, rv, bk, bv = allocator.allocate_joint_with_bits(
            k_groups, v_groups, budget, decomp
        )
    alloc_t = time.time() - t0

    encoders: dict[int, JLRotatedResidual] = {}

    def get_enc(bits: int) -> JLRotatedResidual:
        if bits not in encoders:
            encoders[bits] = JLRotatedResidual(bits=bits, seed=0)
        return encoders[bits]

    total_orig = 0
    total_tucker = 0
    total_resid = 0
    sq_err_k_total = 0.0
    sq_norm_k_total = 0.0
    sq_err_v_total = 0.0
    sq_norm_v_total = 0.0

    for kind, groups, ranks_list, bits_list in (
        ("k", k_groups, rk, bk),
        ("v", v_groups, rv, bv),
    ):
        for X, ranks, bits in zip(groups, ranks_list, bits_list):
            dims = tuple(X.shape)
            total_orig += mem_original(dims, dtype_bytes)
            total_tucker += mem_tucker4d_compressed(tuple(ranks), dims, dtype_bytes)
            approx = decomp.fit(X, tuple(ranks))
            X_hat = approx.reconstruct().to(X.dtype)
            resid = X - X_hat
            if bits > 0:
                enc = get_enc(bits)
                resid_hat = enc.decode(enc.encode(resid))
                X_final = X_hat + resid_hat
                total_resid += enc.expected_footprint_bytes(dims)
            else:
                X_final = X_hat
            sq_err = float(((X - X_final) ** 2).sum())
            sq_norm = float((X**2).sum())
            if kind == "k":
                sq_err_k_total += sq_err
                sq_norm_k_total += sq_norm
            else:
                sq_err_v_total += sq_err
                sq_norm_v_total += sq_norm

    total_compressed = total_tucker + total_resid
    achieved = total_orig / max(total_compressed, 1)
    rel_err_k = (sq_err_k_total / max(sq_norm_k_total, 1e-12)) ** 0.5
    rel_err_v = (sq_err_v_total / max(sq_norm_v_total, 1e-12)) ** 0.5
    rel_err = ((sq_err_k_total + sq_err_v_total)
               / max(sq_norm_k_total + sq_norm_v_total, 1e-12)) ** 0.5

    return {
        "target": target_ratio,
        "achieved": achieved,
        "rel_err": rel_err,
        "rel_err_k": rel_err_k,
        "rel_err_v": rel_err_v,
        "tucker_bytes": total_tucker,
        "resid_bytes": total_resid,
        "orig_bytes": total_orig,
        "bits_k": list(bk),
        "bits_v": list(bv),
        "ranks_k": [list(r) for r in rk],
        "ranks_v": [list(r) for r in rv],
        "alloc_time_s": alloc_t,
    }
