from __future__ import annotations

import torch

from kv_compress.integration.pre_rope_capture import PreRoPECapture, apply_rope_to_k

try:
    from transformers.cache_utils import Cache as _HFCache
except Exception:
    _HFCache = object

from .contract import Compressor


class BaselineCache(_HFCache):
    def __init__(
        self,
        compressor: Compressor,
        target_ratio: float,
        model=None,
        attach: bool = True,
        dtype_bytes: int = 2,
    ):
        try:
            super().__init__(layers=[])
        except TypeError:
            super().__init__()

        self.compressor = compressor
        self.target_ratio = float(target_ratio)
        self.dtype_bytes = int(dtype_bytes)
        self.model = model

        self._needs_pre_rope = compressor.k_space == "pre_rope"
        self._needs_q = bool(getattr(compressor, "needs_q", False))
        self._capture: PreRoPECapture | None = None
        if model is not None and attach and self._needs_pre_rope:
            self._capture = PreRoPECapture(model)
            self._capture.attach()

        self._q_hooks: list = []
        self._prefill_q: dict[int, torch.Tensor] = {}
        self._prefill_q_snapshot: dict[int, torch.Tensor] = {}
        if model is not None and attach and self._needs_q:
            self._attach_q_hooks(model)

        self._phase: str = "fresh"
        self._num_layers: int | None = None
        self._prefill_seen: set[int] = set()
        self._prefill_k: dict[int, torch.Tensor] = {}
        self._prefill_v: dict[int, torch.Tensor] = {}
        self._prefill_seq_len: int = 0
        self._prefill_cos: torch.Tensor | None = None
        self._prefill_sin: torch.Tensor | None = None

        self._state = None
        self._recon_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

        self._tail_k: dict[int, torch.Tensor] = {}
        self._tail_v: dict[int, torch.Tensor] = {}

        self.last_compression_ratio: float | None = None
        self.last_compressed_bytes: int | None = None
        self.last_original_bytes: int | None = None

        self.last_q_cap: int | None = None

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: dict | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if key_states.shape[0] != 1:
            raise NotImplementedError(
                "BaselineCache supports batch size 1 only; "
                f"got batch={key_states.shape[0]}"
            )

        if layer_idx == 0:
            self._recon_cache.clear()
            if self._state is not None:
                self.compressor.begin_forward(self._state)
            if self._phase == "prefill_stashed" and 0 in self._prefill_seen:
                self._compress_prefill()

        if self._phase in ("fresh", "prefill_stashed"):
            return self._handle_prefill_layer(key_states, value_states, layer_idx)
        return self._handle_decode_layer(key_states, value_states, layer_idx)

    def get_seq_length(self, layer_idx: int = 0) -> int:
        if self._phase == "fresh":
            return 0
        tail_len = self._tail_k[layer_idx].shape[-2] if layer_idx in self._tail_k else 0
        return self._prefill_seq_len + tail_len

    def get_max_length(self) -> int | None:
        return None

    def get_max_cache_shape(self, layer_idx: int = 0) -> int:
        return -1

    def get_mask_sizes(self, query_length: int, layer_idx: int) -> tuple[int, int]:
        return self.get_seq_length(layer_idx) + query_length, 0

    def early_initialization(self, *args, **kwargs) -> None:
        return

    def __len__(self) -> int:
        return self._num_layers or 0

    def reorder_cache(self, beam_idx: torch.LongTensor) -> None:
        raise NotImplementedError("BaselineCache does not support beam search")

    def reset(self) -> None:
        if self._capture is not None:
            self._capture.begin_forward()
        self._phase = "fresh"
        self._num_layers = None
        self._prefill_seen.clear()
        self._prefill_k.clear()
        self._prefill_v.clear()
        self._prefill_q.clear()
        self._prefill_q_snapshot.clear()
        self._prefill_seq_len = 0
        self._prefill_cos = None
        self._prefill_sin = None
        self._state = None
        self._recon_cache.clear()
        self._tail_k.clear()
        self._tail_v.clear()
        self.last_compression_ratio = None
        self.last_compressed_bytes = None
        self.last_original_bytes = None
        self.last_q_cap = None

    def _attach_q_hooks(self, model) -> None:
        attn_layers = [layer.self_attn for layer in model.model.layers]
        n_q = model.config.num_attention_heads
        d_h = getattr(model.config, "head_dim", None) or (
            model.config.hidden_size // n_q
        )

        def make_hook(layer_idx: int):
            def hook_fn(_m, _i, output: torch.Tensor):
                bsz, seq_len, _ = output.shape
                t = output.view(bsz, seq_len, n_q, d_h).transpose(1, 2).detach()
                self._prefill_q[layer_idx] = t

            return hook_fn

        for i, attn in enumerate(attn_layers):
            self._q_hooks.append(attn.q_proj.register_forward_hook(make_hook(i)))

    def detach(self) -> None:
        if self._capture is not None:
            self._capture.detach()
            self._capture = None
        for h in self._q_hooks:
            h.remove()
        self._q_hooks.clear()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.detach()

    def compression_stats(self) -> dict:
        base = {"method": self.compressor.name, "phase": self._phase}
        if self._phase != "compressed":
            return base
        return {
            **base,
            "compression_ratio": self.last_compression_ratio,
            "compressed_bytes": self.last_compressed_bytes,
            "original_bytes": self.last_original_bytes,
            "prefill_seq_len": self._prefill_seq_len,
        }

    def _handle_prefill_layer(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if self._needs_pre_rope:
            if self._capture is not None:
                try:
                    k_for_stash = self._capture.pop_pre_rope_k(layer_idx)
                except KeyError as exc:
                    raise RuntimeError(
                        f"pre-RoPE K not captured for layer {layer_idx}; "
                        "make sure BaselineCache was constructed with the "
                        "model before generate()"
                    ) from exc
            else:
                k_for_stash = key_states
        else:
            k_for_stash = key_states

        self._prefill_k[layer_idx] = k_for_stash.detach()
        self._prefill_v[layer_idx] = value_states.detach()

        if self._needs_q and layer_idx in self._prefill_q:
            self._prefill_q_snapshot[layer_idx] = self._prefill_q[layer_idx]
        self._prefill_seen.add(layer_idx)
        self._prefill_seq_len = key_states.shape[-2]
        self._phase = "prefill_stashed"

        if self._num_layers is None or layer_idx + 1 > self._num_layers:
            self._num_layers = layer_idx + 1

        if (
            self._needs_pre_rope
            and self._capture is not None
            and self._prefill_cos is None
            and layer_idx == 0
        ):
            try:
                cos, sin = self._capture.get_cos_sin()
                self._prefill_cos = cos.detach()
                self._prefill_sin = sin.detach()
            except RuntimeError:
                pass

        return key_states, value_states

    def _compress_prefill(self) -> None:
        if self._phase != "prefill_stashed":
            return
        if self._needs_pre_rope and (self._prefill_cos is None or self._prefill_sin is None):
            raise RuntimeError("prefill cos/sin not captured; cannot re-RoPE pre-RoPE K")

        k_per = {
            i: self._prefill_k[i].squeeze(0).to(torch.float32)
            for i in sorted(self._prefill_k)
        }
        v_per = {
            i: self._prefill_v[i].squeeze(0).to(torch.float32)
            for i in sorted(self._prefill_v)
        }
        q_per: dict[int, torch.Tensor] | None = None
        if self._needs_q and self._prefill_q_snapshot:
            q_per = {
                i: self._prefill_q_snapshot[i].squeeze(0).to(torch.float32)
                for i in sorted(self._prefill_q_snapshot)
            }

        self._state = self.compressor.fit(
            k_per,
            v_per,
            target_ratio=self.target_ratio,
            dtype_bytes=self.dtype_bytes,
            q_per_layer=q_per,
        )

        self.last_original_bytes = int(self.compressor.original_bytes(self._state))
        self.last_compressed_bytes = int(self.compressor.persistent_bytes(self._state))
        self.last_q_cap = getattr(self._state, "q_cap", None)
        self.last_compression_ratio = (
            float(self.last_original_bytes) / float(self.last_compressed_bytes)
            if self.last_compressed_bytes > 0
            else float("inf")
        )

        self._prefill_k.clear()
        self._prefill_v.clear()
        self._prefill_q.clear()
        self._prefill_q_snapshot.clear()
        self._phase = "compressed"

    def _handle_decode_layer(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if layer_idx not in self._tail_k:
            self._tail_k[layer_idx] = key_states.detach()
            self._tail_v[layer_idx] = value_states.detach()
        else:
            self._tail_k[layer_idx] = torch.cat(
                [self._tail_k[layer_idx], key_states.detach()], dim=-2
            )
            self._tail_v[layer_idx] = torch.cat(
                [self._tail_v[layer_idx], value_states.detach()], dim=-2
            )

        k_hat, v_hat = self._reconstruct_layer(layer_idx, key_states.dtype, key_states.device)

        k_hat = k_hat.unsqueeze(0).to(key_states.dtype)
        v_hat = v_hat.unsqueeze(0).to(key_states.dtype)

        if self._needs_pre_rope:
            k_hat = apply_rope_to_k(
                k_hat,
                self._prefill_cos.to(key_states.dtype).to(key_states.device),
                self._prefill_sin.to(key_states.dtype).to(key_states.device),
            )

        k_full = torch.cat([k_hat, self._tail_k[layer_idx]], dim=-2)
        v_full = torch.cat([v_hat, self._tail_v[layer_idx]], dim=-2)
        return k_full, v_full

    def _reconstruct_layer(
        self,
        layer_idx: int,
        target_dtype: torch.dtype,
        target_device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if layer_idx not in self._recon_cache:
            k_hat, v_hat = self.compressor.reconstruct(self._state, layer_idx)
            self._recon_cache[layer_idx] = (k_hat, v_hat)
        return self._recon_cache[layer_idx]
