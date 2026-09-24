from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Literal

import torch


class Compressor(ABC):
    k_space: Literal["pre_rope", "post_rope"] = "pre_rope"
    needs_q: bool = False
    name: str = "abstract"

    @abstractmethod
    def fit(
        self,
        k_per_layer: dict[int, torch.Tensor],
        v_per_layer: dict[int, torch.Tensor],
        target_ratio: float,
        dtype_bytes: int = 2,
        *,
        q_per_layer: dict[int, torch.Tensor] | None = None,
    ) -> Any:
        pass

    @abstractmethod
    def reconstruct(self, state: Any, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        pass

    @abstractmethod
    def persistent_bytes(self, state: Any) -> int:
        pass

    @abstractmethod
    def original_bytes(self, state: Any) -> int:
        pass

    def begin_forward(self, state: Any) -> None:
        return
