from __future__ import annotations

from dataclasses import dataclass, field

import torch

from kv_compress.allocation.base import BudgetSpec
from kv_compress.allocation.lagrangian_joint import JointTuckerJLAllocator
from kv_compress.allocation.memory import mem_original
from kv_compress.decompositions.tucker2_partial import Tucker2Partial
from kv_compress.grouping import parse_grouping_id
from kv_compress.integration.compressed_cache import LAYER_RECON_CACHE_MAX_T
from kv_compress.residuals.jl_rotated import JLRotatedResidual

from .contract import Compressor
from .registry import register


@dataclass
class TuckerJointState:
    groups: list[list[int]]
    layer_to_group_slot: dict[int, tuple[int, int]]
    approx_k: list
    approx_v: list
    residual_k: dict[int, object]
    residual_v: dict[int, object]
    bits_k: list[int]
    bits_v: list[int]
    enc_cache: dict[int, JLRotatedResidual]
    persistent_bytes: int
    original_bytes: int
    q_cap: int | None = None
    recon_k: dict[int, torch.Tensor] = field(default_factory=dict)
    recon_v: dict[int, torch.Tensor] = field(default_factory=dict)
    recon_layer: dict[int, tuple[torch.Tensor, torch.Tensor]] = field(
        default_factory=dict
    )


class TuckerJLJointCompressor(Compressor):
    k_space = "pre_rope"
    name = "tucker_jl_joint"

    def __init__(
        self,
        residual_seed: int = 0,
        *,
        force_bits: int | None = None,
        uniform_rank: bool = False,
        couple_kv: bool = True,
        quant_bits: int | None = None,
        max_token_rank: int | None = None,
    ):
        self.residual_seed = int(residual_seed)
        self.force_bits = force_bits
        self.uniform_rank = bool(uniform_rank)
        self.couple_kv = bool(couple_kv)
        self.quant_bits = quant_bits
        self.max_token_rank = max_token_rank

    def _decomposition(self, target_ratio: float, k_stacks: list[torch.Tensor]):
        return Tucker2Partial(), None

    def _get_encoder(
        self, state: TuckerJointState, bits: int
    ) -> JLRotatedResidual:
        enc = state.enc_cache.get(bits)
        if enc is None:
            enc = JLRotatedResidual(bits=bits, seed=self.residual_seed)
            state.enc_cache[bits] = enc
        return enc

    def fit(
        self,
        k_per_layer: dict[int, torch.Tensor],
        v_per_layer: dict[int, torch.Tensor],
        target_ratio: float,
        dtype_bytes: int = 2,
        *,
        q_per_layer: dict[int, torch.Tensor] | None = None,
    ) -> TuckerJointState:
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

        decomp, q_cap = self._decomposition(target_ratio, k_stacks)
        allocator = JointTuckerJLAllocator(
            active_modes=(2, 3),
            residual_seed=self.residual_seed,
            force_bits=self.force_bits,
            uniform_rank=self.uniform_rank,
            couple_kv=self.couple_kv,
            max_token_rank=self.max_token_rank,
        )
        budget = BudgetSpec(
            mode="ratio", value=float(target_ratio), dtype_bytes=int(dtype_bytes)
        )

        ranks_k, ranks_v, bits_k, bits_v = allocator.allocate_joint_with_bits(
            k_stacks, v_stacks, budget, decomp
        )

        approx_k: list = []
        approx_v: list = []
        residual_k: dict[int, object] = {}
        residual_v: dict[int, object] = {}
        layer_to_group_slot: dict[int, tuple[int, int]] = {}
        enc_cache: dict[int, JLRotatedResidual] = {}

        original_bytes = sum(
            mem_original(tuple(k_per_layer[i].shape), dtype_bytes)
            + mem_original(tuple(v_per_layer[i].shape), dtype_bytes)
            for i in k_per_layer
        )
        compressed_bytes = 0
        state_tmp = TuckerJointState(
            groups=groups,
            layer_to_group_slot=layer_to_group_slot,
            approx_k=approx_k,
            approx_v=approx_v,
            residual_k=residual_k,
            residual_v=residual_v,
            bits_k=list(bits_k),
            bits_v=list(bits_v),
            enc_cache=enc_cache,
            persistent_bytes=0,
            original_bytes=int(original_bytes),
            q_cap=q_cap,
        )

        for g_idx, group in enumerate(groups):
            X_k = k_stacks[g_idx]
            X_v = v_stacks[g_idx]
            b_k = int(bits_k[g_idx])
            b_v = int(bits_v[g_idx])

            ak = decomp.fit(X_k, ranks_k[g_idx])
            av = decomp.fit(X_v, ranks_v[g_idx])
            if self.quant_bits is not None:
                ak.quantize_payload_(self.quant_bits)
                av.quantize_payload_(self.quant_bits)
            approx_k.append(ak)
            approx_v.append(av)
            compressed_bytes += ak.footprint_bytes(dtype_bytes)
            compressed_bytes += av.footprint_bytes(dtype_bytes)

            X_k_recon = ak.reconstruct()
            X_v_recon = av.reconstruct()

            for slot, layer_idx in enumerate(group):
                layer_to_group_slot[layer_idx] = (g_idx, slot)

                if b_k > 0:
                    enc = self._get_encoder(state_tmp, b_k)
                    encoded = enc.encode(X_k[slot] - X_k_recon[slot])
                    residual_k[layer_idx] = encoded
                    compressed_bytes += encoded.nbytes
                else:
                    residual_k[layer_idx] = None

                if b_v > 0:
                    enc = self._get_encoder(state_tmp, b_v)
                    encoded = enc.encode(X_v[slot] - X_v_recon[slot])
                    residual_v[layer_idx] = encoded
                    compressed_bytes += encoded.nbytes
                else:
                    residual_v[layer_idx] = None

        state_tmp.persistent_bytes = int(compressed_bytes)
        return state_tmp

    def begin_forward(self, state: TuckerJointState) -> None:
        return

    def reconstruct(
        self, state: TuckerJointState, layer_idx: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        cached = state.recon_layer.get(layer_idx)
        if cached is not None:
            return cached

        g_idx, slot = state.layer_to_group_slot[layer_idx]
        if g_idx not in state.recon_k:
            state.recon_k[g_idx] = state.approx_k[g_idx].reconstruct()
            state.recon_v[g_idx] = state.approx_v[g_idx].reconstruct()
        k_layer = state.recon_k[g_idx][slot]
        v_layer = state.recon_v[g_idx][slot]

        enc_k = state.residual_k.get(layer_idx)
        if enc_k is not None:
            enc = self._get_encoder(state, state.bits_k[g_idx])
            k_layer = k_layer + enc.decode(enc_k)
        enc_v = state.residual_v.get(layer_idx)
        if enc_v is not None:
            enc = self._get_encoder(state, state.bits_v[g_idx])
            v_layer = v_layer + enc.decode(enc_v)

        if k_layer.shape[-2] <= LAYER_RECON_CACHE_MAX_T:
            state.recon_layer[layer_idx] = (k_layer, v_layer)
        return k_layer, v_layer

    def persistent_bytes(self, state: TuckerJointState) -> int:
        return state.persistent_bytes

    def original_bytes(self, state: TuckerJointState) -> int:
        return state.original_bytes


@register("tucker_jl_joint")
def _make() -> TuckerJLJointCompressor:
    return TuckerJLJointCompressor()
