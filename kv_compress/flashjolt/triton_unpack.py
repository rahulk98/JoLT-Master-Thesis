from __future__ import annotations

import logging

import torch

from . import reference as _reference

logger = logging.getLogger(__name__)

VALID_UNPACK_BITS = (2, 4, 8)

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except ImportError:
    TRITON_AVAILABLE = False


if TRITON_AVAILABLE:
    @triton.jit
    def _decode_lane(packed_ptr, idx, mask, bits: tl.constexpr, vpb: tl.constexpr):
        if bits == 8:
            byte_val = tl.load(packed_ptr + idx, mask=mask, other=0).to(tl.int32)
            signed = tl.where(byte_val >= 128, byte_val - 256, byte_val)
        else:
            byte_idx = idx // vpb
            sub_pos = idx % vpb
            shift = bits * sub_pos
            field_mask = (1 << bits) - 1
            offset = 1 << (bits - 1)
            byte_val = tl.load(packed_ptr + byte_idx, mask=mask, other=0).to(tl.int32)
            field = (byte_val >> shift) & field_mask
            signed = field - offset
        return tl.where(mask, signed, 0)

    @triton.jit
    def _unpack_block_kernel(
        packed_ptr,
        out_ptr,
        start,
        n,
        bits: tl.constexpr,
        vpb: tl.constexpr,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        local_offset = tl.arange(0, BLOCK_SIZE)
        out_pos = pid * BLOCK_SIZE + local_offset
        mask = out_pos < n
        idx = start + out_pos
        signed = _decode_lane(packed_ptr, idx, mask, bits, vpb)
        tl.store(out_ptr + out_pos, signed.to(tl.int8), mask=mask)


def _validate_bits(bits: int) -> None:
    if bits not in VALID_UNPACK_BITS:
        raise ValueError(f"bits must be one of {VALID_UNPACK_BITS}, got {bits}")


def unpack_block_triton(
    packed: torch.Tensor, bits: int, total_numel: int, start: int, end: int
) -> torch.Tensor:
    _validate_bits(bits)
    if not TRITON_AVAILABLE:
        raise RuntimeError("unpack_block_triton() needs triton")
    if not torch.cuda.is_available() or not packed.is_cuda:
        raise RuntimeError(
            f"unpack_block_triton() requires `packed` on a CUDA device, "
            f"got packed.device={packed.device}"
        )

    packed = packed.contiguous()

    end = min(end, total_numel)
    n = max(end - start, 0)
    out = torch.empty(n, dtype=torch.int8, device=packed.device)
    if n == 0:
        return out

    if end > (1 << 31) - 1:
        raise ValueError(
            f"unpack_block_triton: end={end} exceeds 2**31-1; the kernel's "
            "index arithmetic is int32 and overflows past this bound. "
            "Split the request into smaller blocks."
        )

    vpb = 1 if bits == 8 else 8 // bits
    BLOCK_SIZE = 1024
    grid = (triton.cdiv(n, BLOCK_SIZE),)
    _unpack_block_kernel[grid](
        packed, out, start, n, bits=bits, vpb=vpb, BLOCK_SIZE=BLOCK_SIZE
    )
    return out


unpack_block_cpu = _reference.unpack_block


def select_backend(device: torch.device | str) -> str:
    device = torch.device(device)
    if TRITON_AVAILABLE and torch.cuda.is_available() and device.type == "cuda":
        return "triton"
    return "cpu"


def unpack_block(
    packed: torch.Tensor, bits: int, total_numel: int, start: int, end: int
) -> torch.Tensor:
    backend = select_backend(packed.device)
    logger.info(
        "unpack_block dispatch: backend=%s device=%s bits=%s total_numel=%s start=%s end=%s",
        backend, packed.device, bits, total_numel, start, end,
    )
    if backend == "triton":
        return unpack_block_triton(packed, bits, total_numel, start, end)
    return unpack_block_cpu(packed, bits, total_numel, start, end)
