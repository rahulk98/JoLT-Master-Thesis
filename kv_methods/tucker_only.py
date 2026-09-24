from __future__ import annotations

from dataclasses import dataclass, field

import torch

from kv_compress.allocation.base import BudgetSpec
from kv_compress.allocation.lagrangian import LagrangianRankAllocator
from kv_compress.allocation.memory import mem_original
from kv_compress.decompositions.tucker2_partial import Tucker2Partial
from kv_compress.grouping import parse_grouping_id

from .contract import Compressor
from .registry import register


@dataclass
class TuckerOnlyState:
    groups: list[list[int]]
    layer_to_group_slot: dict[int, tuple[int, int]]
    approx_k: list
    approx_v: list
    persistent_bytes: int
    original_bytes: int
    recon_k: dict[int, torch.Tensor] = field(default_factory=dict)
    recon_v: dict[int, torch.Tensor] = field(default_factory=dict)


class TuckerOnlyCompressor(Compressor):
    k_space = "pre_rope"
    name = "tucker_only"

    def fit(
        self,
        k_per_layer: dict[int, torch.Tensor],
        v_per_layer: dict[int, torch.Tensor],
        target_ratio: float,
        dtype_bytes: int = 2,
        *,
        q_per_layer: dict[int, torch.Tensor] | None = None,
    ) -> TuckerOnlyState:
        grouper = parse_grouping_id("adaptive", alignment_source="k_only")
        layers_for_alloc = {
            i: {"k": k_per_layer[i], "v": v_per_layer[i]} for i in k_per_layer
        }
        groups = grouper.assign(layers_for_alloc)

        k_stacks = [
            torch.stack([k_per_layer[i] for i in g], dim=0) for g in groups
        ]
        v_stacks = [
            torch.stack([v_per_layer[i] for i in g], dim=0) for g in groups
        ]

        decomp = Tucker2Partial()
        allocator = LagrangianRankAllocator(active_modes=(2, 3))
        budget = BudgetSpec(
            mode="ratio", value=float(target_ratio), dtype_bytes=int(dtype_bytes)
        )

        ranks_k, ranks_v = allocator.allocate_joint(k_stacks, v_stacks, budget, decomp)

        approx_k: list = []
        approx_v: list = []
        layer_to_group_slot: dict[int, tuple[int, int]] = {}
        compressed_bytes = 0
        original_bytes = sum(
            mem_original(tuple(k_per_layer[i].shape), dtype_bytes)
            + mem_original(tuple(v_per_layer[i].shape), dtype_bytes)
            for i in k_per_layer
        )

        for g_idx, group in enumerate(groups):
            ak = decomp.fit(k_stacks[g_idx], ranks_k[g_idx])
            av = decomp.fit(v_stacks[g_idx], ranks_v[g_idx])
            approx_k.append(ak)
            approx_v.append(av)
            compressed_bytes += ak.footprint_bytes(dtype_bytes)
            compressed_bytes += av.footprint_bytes(dtype_bytes)
            for slot, layer_idx in enumerate(group):
                layer_to_group_slot[layer_idx] = (g_idx, slot)

        return TuckerOnlyState(
            groups=groups,
            layer_to_group_slot=layer_to_group_slot,
            approx_k=approx_k,
            approx_v=approx_v,
            persistent_bytes=int(compressed_bytes),
            original_bytes=int(original_bytes),
        )

    def begin_forward(self, state: TuckerOnlyState) -> None:
        return

    def reconstruct(
        self, state: TuckerOnlyState, layer_idx: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        g_idx, slot = state.layer_to_group_slot[layer_idx]
        if g_idx not in state.recon_k:
            state.recon_k[g_idx] = state.approx_k[g_idx].reconstruct()
            state.recon_v[g_idx] = state.approx_v[g_idx].reconstruct()
        return state.recon_k[g_idx][slot], state.recon_v[g_idx][slot]

    def persistent_bytes(self, state: TuckerOnlyState) -> int:
        return state.persistent_bytes

    def original_bytes(self, state: TuckerOnlyState) -> int:
        return state.original_bytes


@register("tucker_only")
def _make() -> TuckerOnlyCompressor:
    return TuckerOnlyCompressor()
