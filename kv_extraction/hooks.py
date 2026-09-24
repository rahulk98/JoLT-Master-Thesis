from __future__ import annotations

import importlib

import torch
from transformers import PreTrainedModel


def _get_attention_layers(model: PreTrainedModel) -> list:
    return [layer.self_attn for layer in model.model.layers]


def _extract_from_cache(cache, layer_idx: int, tensor_idx: int) -> torch.Tensor | None:
    try:
        return cache[layer_idx][tensor_idx].squeeze(0).detach()
    except Exception:
        pass
    try:
        store = cache.key_cache if tensor_idx == 0 else cache.value_cache
        return store[layer_idx].squeeze(0).detach()
    except Exception:
        pass
    return None


class KVExtractor:
    def __init__(self, model: PreTrainedModel):
        self.model = model
        self.attn_layers = _get_attention_layers(model)
        self.num_kv_heads = model.config.num_key_value_heads
        self.head_dim = model.config.head_dim
        self._k_pre_rope: dict[int, torch.Tensor] = {}
        self._v: dict[int, torch.Tensor] = {}
        self._k_post_rope_calls: list[torch.Tensor] = []
        self._hooks: list[torch.utils.hooks.RemovableHook] = []
        self._rope_patch: tuple | None = None

    def _make_proj_hook(self, store: dict, layer_idx: int):
        def hook_fn(module, input, output):
            bsz, seq_len, _ = output.shape
            t = output.view(bsz, seq_len, self.num_kv_heads, self.head_dim)
            store[layer_idx] = t.transpose(1, 2).squeeze(0).detach()
        return hook_fn

    def _install_rope_patch(self) -> None:
        module_name = type(self.model).__module__
        try:
            mod = importlib.import_module(module_name)
            original = getattr(mod, "apply_rotary_pos_emb")
        except (ImportError, AttributeError):
            self._rope_patch = None
            return

        captured = self._k_post_rope_calls

        def wrapped(q, k, cos, sin, *args, **kwargs):
            q_rot, k_rot = original(q, k, cos, sin, *args, **kwargs)
            captured.append(k_rot.detach())
            return q_rot, k_rot

        mod.apply_rotary_pos_emb = wrapped
        self._rope_patch = (mod, original)

    def _remove_rope_patch(self) -> None:
        if self._rope_patch is not None:
            mod, original = self._rope_patch
            mod.apply_rotary_pos_emb = original
            self._rope_patch = None

    def install_hooks(self) -> None:
        self.remove_hooks()
        for i, attn in enumerate(self.attn_layers):
            self._hooks.append(
                attn.k_proj.register_forward_hook(self._make_proj_hook(self._k_pre_rope, i))
            )
            self._hooks.append(
                attn.v_proj.register_forward_hook(self._make_proj_hook(self._v, i))
            )
        self._install_rope_patch()

    def remove_hooks(self) -> None:
        for handle in self._hooks:
            handle.remove()
        self._hooks.clear()
        self._remove_rope_patch()

    @torch.no_grad()
    def extract(self, input_ids: torch.Tensor) -> dict[int, dict[str, torch.Tensor]]:
        self._k_pre_rope.clear()
        self._v.clear()
        self._k_post_rope_calls.clear()

        outputs = self.model(input_ids, use_cache=True)
        cache = outputs.past_key_values

        n_layers = len(self.attn_layers)
        rope_calls = self._k_post_rope_calls
        use_patch = len(rope_calls) == n_layers

        result: dict[int, dict[str, torch.Tensor]] = {}
        for layer_idx in range(n_layers):
            if use_patch:
                k_post = rope_calls[layer_idx].squeeze(0)
            else:
                k_post = _extract_from_cache(cache, layer_idx, 0)
            result[layer_idx] = {
                "k_pre_rope": self._k_pre_rope[layer_idx].half(),
                "k_post_rope": k_post.half() if k_post is not None else None,
                "v": self._v[layer_idx].half(),
            }

        self._k_pre_rope.clear()
        self._v.clear()
        self._k_post_rope_calls.clear()
        return result


def capture_single_sequence(
    model_path: str,
    seq_len: int,
    device: str,
) -> dict[int, dict[str, torch.Tensor]]:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from .data import load_wikitext2_sequences

    print(f"Loading {model_path} ...")
    tok = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        attn_implementation="eager",
        device_map=device,
    )
    model.eval()
    chunks = load_wikitext2_sequences(tok, seq_len, num_samples=1)
    input_ids = chunks[0].to(device)
    print(f"Input shape: {tuple(input_ids.shape)}")

    extractor = KVExtractor(model)
    extractor.install_hooks()
    layers = extractor.extract(input_ids)
    extractor.remove_hooks()
    del model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
    return layers
