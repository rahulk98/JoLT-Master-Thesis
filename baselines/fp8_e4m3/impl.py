from __future__ import annotations

from dataclasses import dataclass, field

import torch

from kv_methods.contract import Compressor
from kv_methods.registry import METHODS, register

_BITS = 8
_FP8_MAX = 448.0
_MIN_SCALE = 2.0**-24


@dataclass
class TensorPack:
    codes: torch.Tensor
    scale: torch.Tensor


@dataclass
class Fp8State:
    K_packs: dict[int, TensorPack]
    V_packs: dict[int, TensorPack]
    bits: int
    n_kv: int
    T: int
    d_h: int
    persistent_bytes: int
    original_bytes: int
    recon: dict[int, tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)


def _quantize_per_tensor(x: torch.Tensor) -> TensorPack:
    if not torch.isfinite(x).all():
        raise ValueError("non-finite value in KV tensor; the per-tensor amax would poison every element")
    amax = x.abs().amax()
    scale16 = (amax / _FP8_MAX).to(torch.float16)
    if not torch.isfinite(scale16):
        raise ValueError(f"KV amax {float(amax)} overflows the fp16 scale")
    scale_eff16 = torch.where(
        scale16 > 0, scale16, torch.full_like(scale16, _MIN_SCALE)
    )
    codes = (x / scale_eff16.to(torch.float32)).to(torch.float8_e4m3fn)

    return TensorPack(codes=codes, scale=scale_eff16)


def _dequantize_per_tensor(pack: TensorPack) -> torch.Tensor:
    return pack.codes.to(torch.float32) * pack.scale.to(torch.float32)


def _pack_bytes(pack: TensorPack) -> int:
    return pack.codes.numel() * pack.codes.element_size() + pack.scale.element_size()


class Fp8E4M3Compressor(Compressor):
    k_space = "post_rope"
    name = "fp8_e4m3"

    def fit(
        self,
        k_per_layer: dict[int, torch.Tensor],
        v_per_layer: dict[int, torch.Tensor],
        target_ratio: float,
        dtype_bytes: int = 2,
        *,
        q_per_layer: dict[int, torch.Tensor] | None = None,
    ) -> Fp8State:
        first = next(iter(k_per_layer.values()))
        n_kv, T, d_h = first.shape

        K_packs: dict[int, TensorPack] = {}
        V_packs: dict[int, TensorPack] = {}
        persistent = 0
        for layer_idx in sorted(k_per_layer):
            K_packs[layer_idx] = _quantize_per_tensor(k_per_layer[layer_idx])
            V_packs[layer_idx] = _quantize_per_tensor(v_per_layer[layer_idx])
            persistent += _pack_bytes(K_packs[layer_idx])
            persistent += _pack_bytes(V_packs[layer_idx])

        n_layers = len(k_per_layer)
        original_bytes = 2 * n_layers * n_kv * T * d_h * dtype_bytes

        return Fp8State(
            K_packs=K_packs,
            V_packs=V_packs,
            bits=_BITS,
            n_kv=n_kv,
            T=T,
            d_h=d_h,
            persistent_bytes=int(persistent),
            original_bytes=int(original_bytes),
        )

    def begin_forward(self, state: Fp8State) -> None:
        return

    def reconstruct(
        self, state: Fp8State, layer_idx: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if layer_idx in state.recon:
            return state.recon[layer_idx]
        K_hat = _dequantize_per_tensor(state.K_packs[layer_idx])
        V_hat = _dequantize_per_tensor(state.V_packs[layer_idx])
        state.recon[layer_idx] = (K_hat, V_hat)
        return K_hat, V_hat

    def persistent_bytes(self, state: Fp8State) -> int:
        return state.persistent_bytes

    def original_bytes(self, state: Fp8State) -> int:
        return state.original_bytes


def _make() -> Fp8E4M3Compressor:
    return Fp8E4M3Compressor()


if "fp8_e4m3" not in METHODS:
    register("fp8_e4m3")(_make)
