from __future__ import annotations

import torch
import tensorly as tl
from tensorly.decomposition import parafac, tensor_train, tucker
from tensorly.cp_tensor import cp_to_tensor
from tensorly.tt_tensor import tt_to_tensor

tl.set_backend("pytorch")


CP_INIT = "random"


def tucker_compress(tensor, ranks, tensor_norm=None):
    core, factors = tucker(tensor, rank=list(ranks))
    reconstructed = tl.tucker_to_tensor((core, factors))
    if tensor_norm is None:
        tensor_norm = torch.norm(tensor)
    error = torch.norm(tensor - reconstructed) / tensor_norm
    compressed = core.numel() + sum(f.numel() for f in factors)
    return error.item(), int(compressed)


def tucker_ranks_for_ratio(ratio, n_h, T, d_h):
    original = n_h * T * d_h
    target = original / ratio
    r2 = int(round((target - n_h * n_h - d_h * d_h) / (n_h * d_h + T)))
    r2 = max(1, min(r2, T))
    return (n_h, r2, d_h)


def cp_compress(tensor, rank, tensor_norm=None, n_iter_max=300, tol=1e-6, random_state=0):
    cp_tensor, rec_errors = parafac(
        tensor,
        rank=rank,
        init=CP_INIT,
        normalize_factors=False,
        n_iter_max=n_iter_max,
        tol=tol,
        random_state=random_state,
        return_errors=True,
    )
    reconstructed = cp_to_tensor(cp_tensor)
    if tensor_norm is None:
        tensor_norm = torch.norm(tensor)
    error = torch.norm(tensor - reconstructed) / tensor_norm
    weights, factors = cp_tensor
    compressed = weights.numel() + sum(f.numel() for f in factors)
    n_iter_run = len(rec_errors)

    converged = n_iter_run >= 2 and abs(float(rec_errors[-1]) - float(rec_errors[-2])) < tol
    return error.item(), int(compressed), n_iter_run, bool(converged)


def cp_rank_for_ratio(ratio, n_h, T, d_h):
    original = n_h * T * d_h
    target = original / ratio
    return max(1, int(round(target / (n_h + T + d_h + 1))))


def tt_compress(tensor, tt_ranks, tensor_norm=None):
    rank = [1, tt_ranks[0], tt_ranks[1], 1]
    tt_tensor = tensor_train(tensor, rank=rank)
    reconstructed = tt_to_tensor(tt_tensor)
    if tensor_norm is None:
        tensor_norm = torch.norm(tensor)
    error = torch.norm(tensor - reconstructed) / tensor_norm
    cores = tt_tensor.factors if hasattr(tt_tensor, "factors") else tt_tensor
    compressed = sum(core.numel() for core in cores)
    return error.item(), int(compressed)


def tt_ranks_for_ratio(ratio, n_h, T, d_h, r1=None):
    if r1 is None:
        r1 = n_h
    original = n_h * T * d_h
    target = original / ratio
    r2 = int(round((target - n_h * r1) / (r1 * T + d_h)))
    r2 = max(1, min(r2, d_h))
    return (r1, r2)


def tsvd_compress(tensor, rank, tensor_norm=None):
    X = tensor.permute(1, 2, 0).contiguous()
    n1, n2, n3 = X.shape

    Xf = torch.fft.rfft(X, dim=2)
    n_bins = Xf.shape[2]
    Xf_hat = torch.zeros_like(Xf)

    r_eff = min(rank, n1, n2)
    real_params = 0
    with torch.no_grad():
        for i in range(n_bins):
            U, S, Vh = torch.linalg.svd(Xf[:, :, i], full_matrices=False)
            Ur = U[:, :r_eff]
            Sr = S[:r_eff]
            Vhr = Vh[:r_eff, :]
            Xf_hat[:, :, i] = (Ur * Sr.unsqueeze(0)) @ Vhr
            is_real_bin = (i == 0) or (n3 % 2 == 0 and i == n_bins - 1)
            if is_real_bin:
                real_params += r_eff * (n1 + 1 + n2)
            else:
                real_params += 2 * r_eff * n1 + r_eff + 2 * r_eff * n2

    X_hat = torch.fft.irfft(Xf_hat, n=n3, dim=2)
    reconstructed = X_hat.permute(2, 0, 1).contiguous()
    if tensor_norm is None:
        tensor_norm = torch.norm(tensor)
    error = torch.norm(tensor - reconstructed) / tensor_norm
    return error.item(), int(real_params)


def tsvd_rank_for_ratio(ratio, n_h, T, d_h):
    n3, n1, n2 = n_h, T, d_h
    n_bins = n3 // 2 + 1
    n_real_bins = 2 if (n3 % 2 == 0 and n3 >= 2) else 1
    n_complex_bins = n_bins - n_real_bins
    per_rank = n_real_bins * (n1 + 1 + n2) + n_complex_bins * (2 * n1 + 1 + 2 * n2)
    original = n_h * T * d_h
    target = original / ratio
    r = int(round(target / per_rank))
    return max(1, min(r, min(n1, n2)))


def rank_for_ratio(method, ratio, n_h, T, d_h):
    if method == "tucker":
        return tucker_ranks_for_ratio(ratio, n_h, T, d_h)
    if method == "cp":
        return cp_rank_for_ratio(ratio, n_h, T, d_h)
    if method == "tt":
        return tt_ranks_for_ratio(ratio, n_h, T, d_h)
    if method == "tsvd":
        return tsvd_rank_for_ratio(ratio, n_h, T, d_h)
    raise ValueError(f"unknown method {method!r}")


def compress(method, tensor, rank, tensor_norm=None, cp_n_iter_max=300, cp_tol=1e-6, random_state=0):
    if method == "tucker":
        e, c = tucker_compress(tensor, rank, tensor_norm)
        return e, c, {}
    if method == "cp":
        e, c, n_iter, converged = cp_compress(
            tensor, rank, tensor_norm, n_iter_max=cp_n_iter_max, tol=cp_tol, random_state=random_state
        )
        return e, c, {"cp_n_iter": n_iter, "cp_converged": converged}
    if method == "tt":
        e, c = tt_compress(tensor, rank, tensor_norm)
        return e, c, {}
    if method == "tsvd":
        e, c = tsvd_compress(tensor, rank, tensor_norm)
        return e, c, {}
    raise ValueError(f"unknown method {method!r}")
