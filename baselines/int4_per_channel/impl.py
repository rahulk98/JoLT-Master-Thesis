from __future__ import annotations

from dataclasses import dataclass, field

import torch

from kv_methods.contract import Compressor
from kv_methods.registry import METHODS, register

_BITS = 4
_QMAX = (1 << _BITS) - 1


@dataclass
class ChannelPack:
    codes: torch.Tensor
    scale: torch.Tensor
    zero_point: torch.Tensor
    d_h: int


@dataclass
class Int4State:
    K_packs: dict[int, ChannelPack]
    V_packs: dict[int, ChannelPack]
    bits: int
    n_kv: int
    T: int
    d_h: int
    persistent_bytes: int
    original_bytes: int
    recon: dict[int, tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)


def _quantize_per_channel(x: torch.Tensor) -> ChannelPack:
    n_kv, T, d_h = x.shape

    mn = x.amin(dim=1, keepdim=True)
    mx = x.amax(dim=1, keepdim=True)
    scale = (mx - mn) / _QMAX

    scale16 = scale.to(torch.float16)
    zero16 = mn.to(torch.float16)

    scale_eff16 = torch.clamp(scale16, min=torch.finfo(torch.float16).tiny)
    q = (
        ((x - zero16.to(torch.float32)) / scale_eff16.to(torch.float32))
        .round()
        .clamp(0, _QMAX)
    )
    q = q.to(torch.uint8)

    if d_h % 2:
        q = torch.nn.functional.pad(q, (0, 1))
    codes = (q[..., 0::2] | (q[..., 1::2] << 4)).contiguous()

    return ChannelPack(
        codes=codes,
        scale=scale_eff16.contiguous(),
        zero_point=zero16.contiguous(),
        d_h=d_h,
    )


def _dequantize_per_channel(pack: ChannelPack) -> torch.Tensor:
    lo = pack.codes & 0x0F
    hi = pack.codes >> 4
    n_kv, T, n_bytes = pack.codes.shape
    q = torch.empty(
        (n_kv, T, 2 * n_bytes), dtype=torch.uint8, device=pack.codes.device
    )
    q[..., 0::2] = lo
    q[..., 1::2] = hi
    q = q[..., : pack.d_h]

    return q.to(torch.float32) * pack.scale.to(torch.float32) + pack.zero_point.to(
        torch.float32
    )


def _pack_bytes(pack: ChannelPack) -> int:
    return (
        pack.codes.numel() * pack.codes.element_size()
        + pack.scale.numel() * pack.scale.element_size()
        + pack.zero_point.numel() * pack.zero_point.element_size()
    )


class Int4PerChannelCompressor(Compressor):
    k_space = "post_rope"
    name = "int4_per_channel"

    def fit(
        self,
        k_per_layer: dict[int, torch.Tensor],
        v_per_layer: dict[int, torch.Tensor],
        target_ratio: float,
        dtype_bytes: int = 2,
        *,
        q_per_layer: dict[int, torch.Tensor] | None = None,
    ) -> Int4State:
        first = next(iter(k_per_layer.values()))
        n_kv, T, d_h = first.shape

        K_packs: dict[int, ChannelPack] = {}
        V_packs: dict[int, ChannelPack] = {}
        persistent = 0
        for layer_idx in sorted(k_per_layer):
            K_packs[layer_idx] = _quantize_per_channel(k_per_layer[layer_idx])
            V_packs[layer_idx] = _quantize_per_channel(v_per_layer[layer_idx])
            persistent += _pack_bytes(K_packs[layer_idx])
            persistent += _pack_bytes(V_packs[layer_idx])

        n_layers = len(k_per_layer)
        original_bytes = 2 * n_layers * n_kv * T * d_h * dtype_bytes

        return Int4State(
            K_packs=K_packs,
            V_packs=V_packs,
            bits=_BITS,
            n_kv=n_kv,
            T=T,
            d_h=d_h,
            persistent_bytes=int(persistent),
            original_bytes=int(original_bytes),
        )

    def begin_forward(self, state: Int4State) -> None:
        return

    def reconstruct(
        self, state: Int4State, layer_idx: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if layer_idx in state.recon:
            return state.recon[layer_idx]
        K_hat = _dequantize_per_channel(state.K_packs[layer_idx])
        V_hat = _dequantize_per_channel(state.V_packs[layer_idx])
        state.recon[layer_idx] = (K_hat, V_hat)
        return K_hat, V_hat

    def persistent_bytes(self, state: Int4State) -> int:
        return state.persistent_bytes

    def original_bytes(self, state: Int4State) -> int:
        return state.original_bytes


def _make() -> Int4PerChannelCompressor:
    return Int4PerChannelCompressor()


if "int4_per_channel" not in METHODS:
    register("int4_per_channel")(_make)
