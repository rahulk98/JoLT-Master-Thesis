from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch

from kv_methods.contract import Compressor
from kv_methods.registry import METHODS, register

_NATURAL_RATIO_TO_BITS = {4: 4, 8: 2}

_CODEBOOK_CACHE: dict[tuple[int, int], torch.Tensor] = {}

_GRID = 1 << 15
_MAX_ITERS = 500


def _bits_for_ratio(target_ratio: float) -> int:
    nat = int(round(target_ratio))
    if abs(target_ratio - nat) > 1e-6 or nat not in _NATURAL_RATIO_TO_BITS:
        raise ValueError(
            f"TurboQuant only supports natural ratios in "
            f"{sorted(_NATURAL_RATIO_TO_BITS)} (bit widths "
            f"{[_NATURAL_RATIO_TO_BITS[r] for r in sorted(_NATURAL_RATIO_TO_BITS)]}); "
            f"got target_ratio={target_ratio}."
        )
    return _NATURAL_RATIO_TO_BITS[nat]


def lloyd_max_codebook(d: int, bits: int) -> torch.Tensor:
    key = (d, bits)
    if key in _CODEBOOK_CACHE:
        return _CODEBOOK_CACHE[key]
    n = 1 << bits
    y = torch.linspace(-1.0, 1.0, _GRID, dtype=torch.float64)

    w = (1.0 - y * y).clamp_min(0.0) ** ((d - 3) / 2.0)

    cdf = torch.cumsum(w, 0)
    cdf = cdf / cdf[-1]
    qs = (torch.arange(n, dtype=torch.float64) + 0.5) / n
    c = y[torch.searchsorted(cdf, qs).clamp(0, _GRID - 1)]
    for _ in range(_MAX_ITERS):
        bounds = (c[:-1] + c[1:]) / 2.0
        cell = torch.bucketize(y, bounds)
        num = torch.zeros(n, dtype=torch.float64).scatter_add_(0, cell, w * y)
        den = torch.zeros(n, dtype=torch.float64).scatter_add_(0, cell, w)
        c_new = torch.where(den > 0, num / den.clamp_min(1e-300), c)
        if torch.allclose(c_new, c, atol=1e-13, rtol=0.0):
            c = c_new
            break
        c = c_new
    _CODEBOOK_CACHE[key] = c
    return c


def _haar_rotation(d: int, seed: int) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    a = torch.randn(d, d, generator=gen, dtype=torch.float64)
    q, r = torch.linalg.qr(a)
    q = q * torch.sign(torch.diagonal(r)).unsqueeze(0)
    return q


def _qjl_projection(d: int, seed: int) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    return torch.randn(d, d, generator=gen, dtype=torch.float64)


@dataclass
class _LayerPack:
    k_idx: torch.Tensor
    k_qjl: torch.Tensor
    k_norm: torch.Tensor
    k_gamma: torch.Tensor
    v_idx: torch.Tensor
    v_norm: torch.Tensor
    shape: tuple[int, int, int]


@dataclass
class TurboQuantState:
    layers: dict[int, _LayerPack]
    rot_k: torch.Tensor
    rot_v: torch.Tensor
    proj_k: torch.Tensor
    cb_k: torch.Tensor
    cb_v: torch.Tensor
    bits: int
    n_kv: int
    T: int
    d_h: int
    persistent_bytes: int
    original_bytes: int
    recon: dict[int, tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)


class TurboQuantCompressor(Compressor):
    k_space = "post_rope"
    name = "turboquant"

    def __init__(self, bits: int | None = None, seed: int = 0):
        if bits is not None and not (2 <= bits <= 8):
            raise ValueError(f"bits must be in [2, 8], got {bits}")
        self._pin_bits = bits
        self.seed = int(seed)

    @staticmethod
    def _quant_mse(u: torch.Tensor, rot: torch.Tensor, cb: torch.Tensor) -> torch.Tensor:
        y = u @ rot.T
        bounds = (cb[:-1] + cb[1:]) / 2.0
        return torch.bucketize(y, bounds).to(torch.uint8)

    @staticmethod
    def _dequant_mse(idx: torch.Tensor, rot: torch.Tensor, cb: torch.Tensor) -> torch.Tensor:
        y_hat = cb[idx.long()]
        return y_hat @ rot

    def fit(
        self,
        k_per_layer: dict[int, torch.Tensor],
        v_per_layer: dict[int, torch.Tensor],
        target_ratio: float,
        dtype_bytes: int = 2,
        *,
        q_per_layer: dict[int, torch.Tensor] | None = None,
    ) -> TurboQuantState:
        first = next(iter(k_per_layer.values()))
        n_kv, T, d_h = first.shape
        device = first.device
        bits = self._pin_bits if self._pin_bits is not None else _bits_for_ratio(target_ratio)

        rot_k = _haar_rotation(d_h, self.seed).to(device=device, dtype=torch.float32)
        rot_v = _haar_rotation(d_h, self.seed + 1).to(device=device, dtype=torch.float32)
        proj_k = _qjl_projection(d_h, self.seed + 2).to(device=device, dtype=torch.float32)
        cb_k = lloyd_max_codebook(d_h, bits - 1).to(device=device, dtype=torch.float32)
        cb_v = lloyd_max_codebook(d_h, bits).to(device=device, dtype=torch.float32)

        eps = torch.finfo(torch.float32).tiny
        layers: dict[int, _LayerPack] = {}
        for layer_idx in sorted(k_per_layer):
            k = k_per_layer[layer_idx].detach().to(torch.float32).reshape(-1, d_h)
            v = v_per_layer[layer_idx].detach().to(torch.float32).reshape(-1, d_h)

            k_norm = k.norm(dim=1)
            k_u = k / k_norm.clamp_min(eps).unsqueeze(1)
            k_idx = self._quant_mse(k_u, rot_k, cb_k)
            r = k_u - self._dequant_mse(k_idx, rot_k, cb_k)
            k_qjl = (r @ proj_k.T >= 0).to(torch.uint8)
            k_gamma = r.norm(dim=1)

            v_norm = v.norm(dim=1)
            v_u = v / v_norm.clamp_min(eps).unsqueeze(1)
            v_idx = self._quant_mse(v_u, rot_v, cb_v)

            layers[layer_idx] = _LayerPack(
                k_idx=k_idx,
                k_qjl=k_qjl,
                k_norm=k_norm.to(torch.float16),
                k_gamma=k_gamma.to(torch.float16),
                v_idx=v_idx,
                v_norm=v_norm.to(torch.float16),
                shape=(n_kv, T, d_h),
            )

        n_layers = len(k_per_layer)
        n_vec = n_kv * T

        k_bytes = (n_vec * d_h * bits + 7) // 8 + 2 * n_vec * dtype_bytes
        v_bytes = (n_vec * d_h * bits + 7) // 8 + n_vec * dtype_bytes
        persistent = n_layers * (k_bytes + v_bytes)
        original = 2 * n_layers * n_vec * d_h * dtype_bytes

        return TurboQuantState(
            layers=layers,
            rot_k=rot_k,
            rot_v=rot_v,
            proj_k=proj_k,
            cb_k=cb_k,
            cb_v=cb_v,
            bits=bits,
            n_kv=n_kv,
            T=T,
            d_h=d_h,
            persistent_bytes=int(persistent),
            original_bytes=int(original),
        )

    def reconstruct(
        self, state: TurboQuantState, layer_idx: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if layer_idx in state.recon:
            return state.recon[layer_idx]
        pack = state.layers[layer_idx]
        d = state.d_h

        u_mse = self._dequant_mse(pack.k_idx, state.rot_k, state.cb_k)
        signs = pack.k_qjl.to(torch.float32) * 2.0 - 1.0
        u_qjl = (math.sqrt(math.pi / 2.0) / d) * (signs @ state.proj_k)
        gamma = pack.k_gamma.to(torch.float32).unsqueeze(1)
        k_u = u_mse + gamma * u_qjl
        k_hat = (pack.k_norm.to(torch.float32).unsqueeze(1) * k_u).reshape(pack.shape)

        v_u = self._dequant_mse(pack.v_idx, state.rot_v, state.cb_v)
        v_hat = (pack.v_norm.to(torch.float32).unsqueeze(1) * v_u).reshape(pack.shape)

        state.recon[layer_idx] = (k_hat, v_hat)
        return k_hat, v_hat

    def persistent_bytes(self, state: TurboQuantState) -> int:
        return state.persistent_bytes

    def original_bytes(self, state: TurboQuantState) -> int:
        return state.original_bytes


def _make() -> TurboQuantCompressor:
    return TurboQuantCompressor()


if "turboquant" not in METHODS:
    register("turboquant")(_make)
