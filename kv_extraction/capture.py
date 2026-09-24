from __future__ import annotations

import torch

from kv_compress.integration.pre_rope_capture import PreRoPECapture


def capture_prefill_kv(
    model,
    input_ids: torch.LongTensor,
    capture_q: bool = False,
) -> tuple[
    dict[int, torch.Tensor],
    dict[int, torch.Tensor],
    torch.Tensor,
    torch.Tensor,
    dict[int, torch.Tensor] | None,
]:
    device = next(model.parameters()).device
    input_ids = input_ids.to(device)

    capture = PreRoPECapture(model)
    capture.attach()

    k_per_layer: dict[int, torch.Tensor] = {}
    v_per_layer: dict[int, torch.Tensor] = {}
    q_per_layer: dict[int, torch.Tensor] = {}

    n_kv = capture.num_kv_heads
    d_h = capture.head_dim
    n_q = model.config.num_attention_heads
    v_hooks: list = []
    q_hooks: list = []

    def make_v_hook(layer_idx: int):
        def hook_fn(_module, _inputs, output: torch.Tensor):
            bsz, seq_len, _ = output.shape
            t = output.view(bsz, seq_len, n_kv, d_h).transpose(1, 2).detach()
            v_per_layer[layer_idx] = t

        return hook_fn

    def make_q_hook(layer_idx: int):
        def hook_fn(_module, _inputs, output: torch.Tensor):
            bsz, seq_len, _ = output.shape
            t = output.view(bsz, seq_len, n_q, d_h).transpose(1, 2).detach()
            q_per_layer[layer_idx] = t

        return hook_fn

    for i, attn in enumerate(capture.attn_layers):
        v_hooks.append(attn.v_proj.register_forward_hook(make_v_hook(i)))
        if capture_q:
            q_hooks.append(attn.q_proj.register_forward_hook(make_q_hook(i)))

    try:
        with torch.no_grad():
            model(input_ids=input_ids, use_cache=False)
        cos, sin = capture.get_cos_sin()
        for i in range(len(capture.attn_layers)):
            k_per_layer[i] = capture.pop_pre_rope_k(i)
    finally:
        for h in v_hooks + q_hooks:
            h.remove()
        capture.detach()

    k32 = {i: k.squeeze(0).to(torch.float32) for i, k in k_per_layer.items()}
    v32 = {i: v.squeeze(0).to(torch.float32) for i, v in v_per_layer.items()}
    q32 = (
        {i: q.squeeze(0).to(torch.float32) for i, q in q_per_layer.items()}
        if capture_q
        else None
    )
    return k32, v32, cos.detach(), sin.detach(), q32
