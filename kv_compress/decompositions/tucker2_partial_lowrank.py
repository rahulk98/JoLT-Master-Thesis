from __future__ import annotations

from math import ceil

import tensorly as tl
import torch

from .tucker2_partial import Tucker2Partial
from .tucker4d import Tucker4DApproximation

tl.set_backend("pytorch")


class Tucker2PartialMode2LowRank(Tucker2Partial):
    def __init__(self, q_cap: int = 32, niter: int = 1) -> None:
        self.q_cap = int(q_cap)
        self.niter = int(niter)
        self._mode2_cache: dict[int, torch.Tensor] = {}

    def _lowrank_mode2(
        self, X32: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        unf = tl.unfold(X32, 2)
        q = min(self.q_cap, X32.shape[2], unf.shape[1])
        U, S, _ = torch.svd_lowrank(unf, q=q, niter=self.niter)
        return U, S

    def fit(
        self,
        X: torch.Tensor,
        ranks: tuple[int, ...],
    ) -> Tucker4DApproximation:
        orig_dtype = X.dtype
        X32 = X.to(torch.float32)

        factors: list[torch.Tensor] = [
            torch.eye(X32.shape[0], dtype=X32.dtype, device=X32.device),
            torch.eye(X32.shape[1], dtype=X32.dtype, device=X32.device),
        ]

        U2 = self._mode2_cache.pop(id(X), None)
        if U2 is None or U2.device != X32.device:
            U2, _ = self._lowrank_mode2(X32)
        U2_r = U2[:, : ranks[2]].to(device=X32.device, dtype=X32.dtype)
        factors.append(U2_r)
        Z = torch.tensordot(X32, U2_r, dims=([2], [0])).movedim(-1, 2)

        U3, _, _ = torch.linalg.svd(tl.unfold(Z, 3), full_matrices=False)
        U3_r = U3[:, : ranks[3]]
        factors.append(U3_r)
        core = torch.tensordot(Z, U3_r, dims=([3], [0])).movedim(-1, 3)

        return Tucker4DApproximation(
            core=core,
            factors=factors,
            ranks=tuple(int(r) for r in ranks),
            shape=tuple(X.shape),
            orig_dtype=orig_dtype,
        )

    def hosvd_singular_values(self, X: torch.Tensor) -> list[torch.Tensor]:
        X32 = X.to(torch.float32)
        norm = float(torch.linalg.vector_norm(X32))
        placeholder = torch.tensor([norm], dtype=X32.dtype, device=X32.device)

        U2, S2 = self._lowrank_mode2(X32)

        residual2 = torch.clamp(
            norm ** 2 - (S2.to(torch.float32) ** 2).sum(),
            min=0.0,
        ).sqrt().reshape(1)
        S2_for_alloc = torch.cat(
            [S2, residual2.to(device=S2.device, dtype=S2.dtype)]
        )
        self._mode2_cache[id(X)] = U2

        S3 = torch.linalg.svdvals(tl.unfold(X32, 3))
        return [placeholder, placeholder, S2_for_alloc, S3]

    def max_ranks(self, shape: tuple[int, ...]) -> tuple[int, ...]:
        ranks = list(super().max_ranks(shape))
        ranks[2] = min(ranks[2], self.q_cap)
        return tuple(ranks)


QCAP_ALPHA_DENOM = 32
QCAP_HARD_MAX = 512


def _q_min(target_ratio: float) -> int:
    return 32 if float(target_ratio) <= 4.0 else 64


def resolve_q_cap(
    target_ratio: float,
    override: int | None = None,
    *,
    seq_len: int | None = None,
) -> int:
    if override is not None:
        return int(override)
    q_min = _q_min(target_ratio)
    if seq_len is None:
        return q_min
    q_alpha = ceil(int(seq_len) / QCAP_ALPHA_DENOM)
    return min(max(q_min, q_alpha), QCAP_HARD_MAX)
