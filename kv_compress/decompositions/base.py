from __future__ import annotations

from abc import ABC, abstractmethod

import torch


class Approximation(ABC):
    ranks: tuple[int, ...]
    shape: tuple[int, ...]

    @abstractmethod
    def reconstruct(self) -> torch.Tensor: ...

    @abstractmethod
    def footprint_bytes(self, dtype_bytes: int = 2) -> int: ...

    def payload_tensors(self) -> list[torch.Tensor]:
        return []

    def quantize_payload_(self, bits: int) -> None:
        from ..residuals._quant import quantize_dequantize_block

        tensors = self.payload_tensors()
        if not tensors:
            raise NotImplementedError(
                f"{type(self).__name__}.payload_tensors() returned an empty list"
            )
        total_bytes = 0
        for t in tensors:
            x_hat, nbytes = quantize_dequantize_block(t, bits)
            t.copy_(x_hat)
            total_bytes += nbytes
        self._quant_bits = int(bits)
        self._quant_bytes = int(total_bytes)


class Decomposition(ABC):
    @abstractmethod
    def fit(
        self,
        X: torch.Tensor,
        ranks: tuple[int, ...],
    ) -> "Approximation": ...

    @abstractmethod
    def hosvd_singular_values(self, X: torch.Tensor) -> list[torch.Tensor]: ...

    @abstractmethod
    def max_ranks(self, shape: tuple[int, ...]) -> tuple[int, ...]: ...
