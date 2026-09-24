from __future__ import annotations

from dataclasses import dataclass, field

import torch

from kv_methods.contract import Compressor
from kv_methods.registry import METHODS, register

from .vendor.new_pack import (
    quant_and_pack_kcache,
    quant_and_pack_vcache,
    unpack_and_dequant_kcache,
    unpack_and_dequant_vcache,
)


@dataclass
class KiviLayerPack:
    k_code: torch.Tensor | None
    k_scale: torch.Tensor | None
    k_mn: torch.Tensor | None
    k_full: torch.Tensor | None
    v_code: torch.Tensor | None
    v_scale: torch.Tensor | None
    v_mn: torch.Tensor | None
    v_full: torch.Tensor | None


@dataclass
class KiviState:
    layers: dict[int, KiviLayerPack]
    k_bits: int
    v_bits: int
    group_size: int
    residual_length: int
    n_kv: int
    T: int
    d_h: int
    persistent_bytes: int
    original_bytes: int
    recon: dict[int, tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)


class KiviCompressor(Compressor):
    k_space = "post_rope"
    name = "kivi_2bit"

    def __init__(
        self,
        k_bits: int = 2,
        v_bits: int = 2,
        group_size: int = 32,
        residual_length: int = 128,
    ):
        for b in (k_bits, v_bits):
            if b not in (2, 4, 8):
                raise ValueError(f"unsupported bits {b}; upstream packing supports 2/4/8")
        if group_size <= 0:
            raise ValueError(f"group_size must be positive, got {group_size}")
        if residual_length <= 0:
            raise ValueError(f"residual_length must be positive, got {residual_length}")
        if residual_length % group_size != 0:
            raise ValueError(
                f"residual_length ({residual_length}) must be a multiple of "
                f"group_size ({group_size})"
            )
        self.k_bits = int(k_bits)
        self.v_bits = int(v_bits)
        self.group_size = int(group_size)
        self.residual_length = int(residual_length)

    def fit(
        self,
        k_per_layer: dict[int, torch.Tensor],
        v_per_layer: dict[int, torch.Tensor],
        target_ratio: float,
        dtype_bytes: int = 2,
        *,
        q_per_layer: dict[int, torch.Tensor] | None = None,
    ) -> KiviState:
        first = next(iter(k_per_layer.values()))
        n_kv, T, d_h = first.shape
        G, R = self.group_size, self.residual_length
        if d_h % G != 0:
            raise ValueError(
                f"d_h ({d_h}) must be divisible by group_size ({G}) for "
                "per-token V quantization"
            )

        layers: dict[int, KiviLayerPack] = {}
        persistent = 0
        for layer_idx in sorted(k_per_layer):
            K = k_per_layer[layer_idx].unsqueeze(0)
            V = v_per_layer[layer_idx].unsqueeze(0)

            if T % R != 0:
                if T < R:
                    k_quant, k_full = None, K.contiguous()
                else:
                    k_quant = K[:, :, : -(T % R), :].contiguous()
                    k_full = K[:, :, -(T % R):, :].contiguous()
            else:
                k_quant, k_full = K.contiguous(), None

            if T <= R:
                v_quant, v_full = None, V.contiguous()
            else:
                v_quant = V[:, :, :-R, :].contiguous()
                v_full = V[:, :, -R:, :].contiguous()

            if k_quant is not None:
                k_code, k_scale, k_mn = quant_and_pack_kcache(k_quant, G, self.k_bits)
            else:
                k_code = k_scale = k_mn = None
            if v_quant is not None:
                v_code, v_scale, v_mn = quant_and_pack_vcache(v_quant, G, self.v_bits)
            else:
                v_code = v_scale = v_mn = None

            pack = KiviLayerPack(
                k_code=k_code, k_scale=k_scale, k_mn=k_mn, k_full=k_full,
                v_code=v_code, v_scale=v_scale, v_mn=v_mn, v_full=v_full,
            )
            layers[layer_idx] = pack
            persistent += self._pack_bytes(pack, dtype_bytes)

        original = 2 * len(k_per_layer) * n_kv * T * d_h * dtype_bytes
        return KiviState(
            layers=layers,
            k_bits=self.k_bits,
            v_bits=self.v_bits,
            group_size=G,
            residual_length=R,
            n_kv=n_kv,
            T=T,
            d_h=d_h,
            persistent_bytes=int(persistent),
            original_bytes=int(original),
        )

    @staticmethod
    def _pack_bytes(pack: KiviLayerPack, dtype_bytes: int) -> int:
        total = 0
        for code in (pack.k_code, pack.v_code):
            if code is not None:
                total += code.numel() * code.element_size()
        for meta in (pack.k_scale, pack.k_mn, pack.v_scale, pack.v_mn):
            if meta is not None:
                total += meta.numel() * dtype_bytes
        for full in (pack.k_full, pack.v_full):
            if full is not None:
                total += full.numel() * dtype_bytes
        return int(total)

    def reconstruct(
        self, state: KiviState, layer_idx: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if layer_idx in state.recon:
            return state.recon[layer_idx]
        pack = state.layers[layer_idx]
        G = state.group_size

        k_parts = []
        if pack.k_code is not None:
            k_deq = unpack_and_dequant_kcache(
                pack.k_code, pack.k_scale, pack.k_mn, G, state.k_bits
            )
            k_parts.append(k_deq.to(torch.float32))
        if pack.k_full is not None:
            k_parts.append(pack.k_full.to(torch.float32))
        K_hat = torch.cat(k_parts, dim=2).squeeze(0)

        v_parts = []
        if pack.v_code is not None:
            v_deq = unpack_and_dequant_vcache(
                pack.v_code, pack.v_scale, pack.v_mn, G, state.v_bits
            )
            v_parts.append(v_deq.to(torch.float32))
        if pack.v_full is not None:
            v_parts.append(pack.v_full.to(torch.float32))
        V_hat = torch.cat(v_parts, dim=2).squeeze(0)

        state.recon[layer_idx] = (K_hat, V_hat)
        return K_hat, V_hat

    def persistent_bytes(self, state: KiviState) -> int:
        return state.persistent_bytes

    def original_bytes(self, state: KiviState) -> int:
        return state.original_bytes


def _make() -> KiviCompressor:
    return KiviCompressor(k_bits=2, v_bits=2, group_size=32, residual_length=128)


if "kivi_2bit" not in METHODS:
    register("kivi_2bit")(_make)
