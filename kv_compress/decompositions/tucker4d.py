from __future__ import annotations

import warnings
from dataclasses import dataclass
from math import prod

import tensorly as tl
import torch

from ..allocation.memory import mem_tucker4d_compressed
from .base import Approximation, Decomposition

tl.set_backend("pytorch")


def _st_hosvd(
    X: torch.Tensor,
    ranks: tuple[int, ...],
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    Z = X
    factors: list[torch.Tensor] = []
    for mode in range(X.ndim):
        unf = tl.unfold(Z, mode)
        U, _, _ = torch.linalg.svd(unf, full_matrices=False)
        U_r = U[:, :ranks[mode]]
        factors.append(U_r)

        Z = torch.tensordot(Z, U_r, dims=([mode], [0])).movedim(-1, mode)
    return Z, factors


@dataclass
class Tucker4DApproximation(Approximation):
    core: torch.Tensor
    factors: list[torch.Tensor]
    ranks: tuple[int, ...]
    shape: tuple[int, ...]
    orig_dtype: torch.dtype
    _quant_bits: int | None = None
    _quant_bytes: int | None = None

    def cast_storage_bf16_(self) -> None:
        self.core = self.core.to(torch.bfloat16)
        self.factors[2] = self.factors[2].to(torch.bfloat16)
        self.factors[3] = self.factors[3].to(torch.bfloat16)

    def reconstruct(self) -> torch.Tensor:
        core32 = self.core.to(torch.float32)
        factors32 = [f.to(torch.float32) for f in self.factors]
        X_hat = tl.tucker_to_tensor((core32, factors32))
        return X_hat.to(self.orig_dtype)

    def payload_tensors(self) -> list[torch.Tensor]:
        return [self.core, *self.factors]

    def footprint_bytes(self, dtype_bytes: int = 2) -> int:
        if self._quant_bits is not None:
            return int(self._quant_bytes)
        return mem_tucker4d_compressed(self.ranks, self.shape, dtype_bytes)


class Tucker4D(Decomposition):
    def fit(
        self,
        X: torch.Tensor,
        ranks: tuple[int, ...],
    ) -> Tucker4DApproximation:
        warnings.warn(
            "Tucker4D is the full-4D allocator, slower; use tucker2_partial instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        orig_dtype = X.dtype
        X32 = X.to(torch.float32)
        core, factors = _st_hosvd(X32, ranks)
        return Tucker4DApproximation(
            core=core,
            factors=list(factors),
            ranks=tuple(int(r) for r in ranks),
            shape=tuple(X.shape),
            orig_dtype=orig_dtype,
        )

    def hosvd_singular_values(self, X: torch.Tensor) -> list[torch.Tensor]:
        X32 = X.to(torch.float32)
        sigmas: list[torch.Tensor] = []
        for mode in range(X32.ndim):
            unf = tl.unfold(X32, mode)
            sigmas.append(torch.linalg.svdvals(unf))
        return sigmas

    def max_ranks(self, shape: tuple[int, ...]) -> tuple[int, ...]:
        total = prod(shape)
        return tuple(min(shape[m], total // shape[m]) for m in range(len(shape)))
