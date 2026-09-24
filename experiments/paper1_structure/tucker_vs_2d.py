from __future__ import annotations

import argparse
import json
import warnings
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import torch

from kv_compress.allocation import BudgetSpec, LagrangianRankAllocator, mem_original
from kv_compress.decompositions import Tucker4D
from kv_compress.grouping import parse_grouping_id
from kv_compress.pipeline import stack_groups
from kv_extraction.capture import capture_prefill_kv
from kv_extraction.data import load_wikitext2_sequences
from kv_extraction.models import DTYPE_MAP
from kv_methods import get_compressor
from kv_methods.contract import Compressor
from kv_methods.evaluation import reconstruction_error

from .jsonl_resume import existing_done_cells

REPO_ROOT = Path(__file__).resolve().parents[2]


warnings.filterwarnings("ignore", category=DeprecationWarning)

DTYPE_BYTES = 2

DEFAULT_RATIOS = (1.9, 2.0, 3.0, 3.8, 4.0, 5.1, 9.8)
DEFAULT_SEEDS = (0, 1, 2)
DEFAULT_METHODS = ("tucker_full_3d", "tucker_full_4d", "xkv", "palu_glrp")


@dataclass
class TuckerFull3DState:
    layer_idxs: list[int]
    approx_k: dict
    approx_v: dict
    ranks_k: dict
    ranks_v: dict
    persistent_bytes: int
    original_bytes: int


class TuckerFull3DCompressor(Compressor):
    k_space = "pre_rope"
    needs_q = False
    name = "tucker_full_3d"

    def fit(
        self,
        k_per_layer: dict[int, torch.Tensor],
        v_per_layer: dict[int, torch.Tensor],
        target_ratio: float,
        dtype_bytes: int = 2,
        *,
        q_per_layer: dict[int, torch.Tensor] | None = None,
    ) -> TuckerFull3DState:
        idxs = sorted(k_per_layer)
        k_groups = [k_per_layer[i] for i in idxs]
        v_groups = [v_per_layer[i] for i in idxs]

        decomp = Tucker4D()
        allocator = LagrangianRankAllocator(active_modes=(0, 1, 2))
        budget = BudgetSpec(mode="ratio", value=float(target_ratio), dtype_bytes=int(dtype_bytes))
        ranks_k, ranks_v = allocator.allocate_joint(k_groups, v_groups, budget, decomp)

        approx_k: dict = {}
        approx_v: dict = {}
        ranks_k_map: dict = {}
        ranks_v_map: dict = {}
        compressed_bytes = 0
        original_bytes = 0
        for slot, layer_idx in enumerate(idxs):
            ak = decomp.fit(k_groups[slot], ranks_k[slot])
            av = decomp.fit(v_groups[slot], ranks_v[slot])
            approx_k[layer_idx] = ak
            approx_v[layer_idx] = av
            ranks_k_map[layer_idx] = list(ranks_k[slot])
            ranks_v_map[layer_idx] = list(ranks_v[slot])
            compressed_bytes += ak.footprint_bytes(dtype_bytes) + av.footprint_bytes(dtype_bytes)
            original_bytes += mem_original(tuple(k_groups[slot].shape), dtype_bytes)
            original_bytes += mem_original(tuple(v_groups[slot].shape), dtype_bytes)

        return TuckerFull3DState(
            layer_idxs=idxs,
            approx_k=approx_k,
            approx_v=approx_v,
            ranks_k=ranks_k_map,
            ranks_v=ranks_v_map,
            persistent_bytes=int(compressed_bytes),
            original_bytes=int(original_bytes),
        )

    def begin_forward(self, state: TuckerFull3DState) -> None:
        return

    def reconstruct(self, state: TuckerFull3DState, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return state.approx_k[layer_idx].reconstruct(), state.approx_v[layer_idx].reconstruct()

    def persistent_bytes(self, state: TuckerFull3DState) -> int:
        return state.persistent_bytes

    def original_bytes(self, state: TuckerFull3DState) -> int:
        return state.original_bytes


@dataclass
class TuckerFull4DState:
    groups: list[list[int]]
    layer_to_group_slot: dict[int, tuple[int, int]]
    approx_k: list
    approx_v: list
    ranks_k: list
    ranks_v: list
    persistent_bytes: int
    original_bytes: int
    recon_k: dict[int, torch.Tensor] = field(default_factory=dict)
    recon_v: dict[int, torch.Tensor] = field(default_factory=dict)


class TuckerFull4DCompressor(Compressor):
    k_space = "pre_rope"
    needs_q = False
    name = "tucker_full_4d"

    def __init__(self, grouping: str = "adaptive", alignment_source: str = "k_only"):
        self.grouping = grouping
        self.alignment_source = alignment_source

    def fit(
        self,
        k_per_layer: dict[int, torch.Tensor],
        v_per_layer: dict[int, torch.Tensor],
        target_ratio: float,
        dtype_bytes: int = 2,
        *,
        q_per_layer: dict[int, torch.Tensor] | None = None,
    ) -> TuckerFull4DState:
        layers_kv = {i: {"k": k_per_layer[i], "v": v_per_layer[i]} for i in k_per_layer}
        grouper = parse_grouping_id(self.grouping, alignment_source=self.alignment_source)
        groups = grouper.assign(layers_kv)
        k_stacks = stack_groups(layers_kv, groups, "k")
        v_stacks = stack_groups(layers_kv, groups, "v")

        decomp = Tucker4D()
        allocator = LagrangianRankAllocator(active_modes=(0, 1, 2, 3))
        budget = BudgetSpec(mode="ratio", value=float(target_ratio), dtype_bytes=int(dtype_bytes))
        ranks_k, ranks_v = allocator.allocate_joint(k_stacks, v_stacks, budget, decomp)

        approx_k: list = []
        approx_v: list = []
        layer_to_group_slot: dict[int, tuple[int, int]] = {}
        compressed_bytes = 0
        for g_idx, group in enumerate(groups):
            ak = decomp.fit(k_stacks[g_idx], ranks_k[g_idx])
            av = decomp.fit(v_stacks[g_idx], ranks_v[g_idx])
            approx_k.append(ak)
            approx_v.append(av)
            compressed_bytes += ak.footprint_bytes(dtype_bytes) + av.footprint_bytes(dtype_bytes)
            for slot, layer_idx in enumerate(group):
                layer_to_group_slot[layer_idx] = (g_idx, slot)

        original_bytes = sum(
            mem_original(tuple(k_per_layer[i].shape), dtype_bytes)
            + mem_original(tuple(v_per_layer[i].shape), dtype_bytes)
            for i in k_per_layer
        )

        return TuckerFull4DState(
            groups=groups,
            layer_to_group_slot=layer_to_group_slot,
            approx_k=approx_k,
            approx_v=approx_v,
            ranks_k=[list(r) for r in ranks_k],
            ranks_v=[list(r) for r in ranks_v],
            persistent_bytes=int(compressed_bytes),
            original_bytes=int(original_bytes),
        )

    def begin_forward(self, state: TuckerFull4DState) -> None:
        return

    def reconstruct(self, state: TuckerFull4DState, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        g_idx, slot = state.layer_to_group_slot[layer_idx]
        if g_idx not in state.recon_k:
            state.recon_k[g_idx] = state.approx_k[g_idx].reconstruct()
            state.recon_v[g_idx] = state.approx_v[g_idx].reconstruct()
        return state.recon_k[g_idx][slot], state.recon_v[g_idx][slot]

    def persistent_bytes(self, state: TuckerFull4DState) -> int:
        return state.persistent_bytes

    def original_bytes(self, state: TuckerFull4DState) -> int:
        return state.original_bytes


def make_compressor(name: str, tucker4d_grouping: str, tucker4d_alignment: str) -> Compressor:
    if name == "tucker_full_3d":
        return TuckerFull3DCompressor()
    if name == "tucker_full_4d":
        return TuckerFull4DCompressor(grouping=tucker4d_grouping, alignment_source=tucker4d_alignment)
    if name in ("xkv", "palu_glrp"):
        return get_compressor(name)
    raise ValueError(f"unknown method {name!r}")


def method_provenance(name: str, tucker4d_grouping: str, tucker4d_alignment: str) -> dict:
    if name == "tucker_full_3d":
        return {"active_modes": [0, 1, 2], "grouping": "none (per-layer, group size 1)",
                "allocator": "LagrangianRankAllocator (residual-free, no JL bits)"}
    if name == "tucker_full_4d":
        return {"active_modes": [0, 1, 2, 3], "grouping": tucker4d_grouping,
                "alignment_source": tucker4d_alignment,
                "allocator": "LagrangianRankAllocator (residual-free, no JL bits)"}
    if name == "xkv":
        return {"impl": "baselines/xkv/impl.py:XKVCompressor", "layer_group_size": 4,
                "kv_rank_ratio": 1.5, "quant_bits": None}
    if name == "palu_glrp":
        return {"impl": "baselines/palu/impl.py:PaluGLRDCompressor", "group_size": 4}
    return {}


def run_cell(
    method_name: str,
    compressor: Compressor,
    k_per_layer: dict[int, torch.Tensor],
    v_per_layer: dict[int, torch.Tensor],
    target_ratio: float,
    base_row: dict,
) -> list[dict]:
    result = reconstruction_error(compressor, k_per_layer, v_per_layer, target_ratio, DTYPE_BYTES)
    layer_idxs = sorted(k_per_layer)
    cell_common = {
        **base_row,
        "target_ratio": float(target_ratio),
        "achieved_ratio": float(result.achieved_ratio),
        "persistent_bytes": int(result.persistent_bytes),
        "original_bytes": int(result.original_bytes),
        "status": "ok",
        "error": None,
    }
    rows = [
        {**cell_common, "layer": int(layer_idx),
         "rel_err_k": float(result.rel_err_k_per_layer[slot]),
         "rel_err_v": float(result.rel_err_v_per_layer[slot])}
        for slot, layer_idx in enumerate(layer_idxs)
    ]

    rows.append({**cell_common, "layer": "aggregate",
                 "rel_err_k": float(result.rel_err_k_mean),
                 "rel_err_v": float(result.rel_err_v_mean)})
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="models/mistral-7b-v0.3")
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    ap.add_argument("--ratios", type=float, nargs="+", default=list(DEFAULT_RATIOS))
    ap.add_argument("--methods", nargs="+", default=list(DEFAULT_METHODS), choices=list(DEFAULT_METHODS))
    ap.add_argument("--tucker4d-grouping", default="adaptive",
                     help='Layer-grouping id for the full-4D Tucker L_group axis, e.g. '
                          '"adaptive" or "fixed:4". Default: adaptive.')
    ap.add_argument("--tucker4d-alignment", choices=["k_only", "v_only", "joint"], default="k_only")
    ap.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--output", type=Path, default=None)
    ap.add_argument("--no-skip-existing", action="store_true")
    args = ap.parse_args()

    if args.output is None:
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        model_name = Path(str(args.model).rstrip("/")).name
        args.output = (
            REPO_ROOT / "outputs"
            / f"faithful_tucker_vs_2d_{model_name}_{ts}.jsonl"
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    done = set() if args.no_skip_existing else existing_done_cells(args.output)

    print(
        f"model={args.model} seq_len={args.seq_len} seeds={args.seeds} "
        f"ratios={args.ratios} methods={args.methods} output={args.output} "
        f"existing_cells={len(done)}",
        flush=True,
    )

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=DTYPE_MAP[args.dtype], device_map=args.device,
    )
    model.eval()
    model_name = Path(str(args.model).rstrip("/")).name
    n_layers = model.config.num_hidden_layers
    n_kv = model.config.num_key_value_heads
    d_h = getattr(model.config, "head_dim", None) or (model.config.hidden_size // model.config.num_attention_heads)

    n_chunks = max(args.seeds) + 1
    chunks = load_wikitext2_sequences(tokenizer, args.seq_len, num_samples=n_chunks)

    meta = {
        "schema_version": 1,
        "script": "faithful_tucker_vs_2d.py",
        "torch_version": torch.__version__,
        "cuda_device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "model": model_name,
        "model_path": str(args.model),
        "dtype": args.dtype,
        "dtype_bytes": DTYPE_BYTES,
        "T": args.seq_len,
        "n_layers_total": n_layers,
        "n_kv": n_kv,
        "d_h": d_h,
        "k_space": "pre_rope",
    }

    with args.output.open("a") as out_f:
        for seed in args.seeds:
            if seed >= len(chunks):
                raise SystemExit(f"seed {seed} out of range: only {len(chunks)} chunks at seq_len={args.seq_len}")
            input_ids = chunks[seed].to(next(model.parameters()).device)

            print(f"\n=== seed={seed}: capturing prefill K/V ===", flush=True)
            k_per_layer, v_per_layer, _cos, _sin, _q = capture_prefill_kv(model, input_ids, capture_q=False)
            assert len(k_per_layer) == n_layers, f"expected {n_layers} layers, got {len(k_per_layer)}"

            for method_name in args.methods:
                for ratio in args.ratios:
                    key = (method_name, round(float(ratio), 4), int(seed))
                    if key in done:
                        continue
                    timestamp_utc = datetime.now(timezone.utc).isoformat()
                    base_row = {
                        **meta,
                        "timestamp_utc": timestamp_utc,
                        "seed": int(seed),
                        "method": method_name,
                        "provenance": method_provenance(method_name, args.tucker4d_grouping, args.tucker4d_alignment),
                    }
                    try:
                        compressor = make_compressor(method_name, args.tucker4d_grouping, args.tucker4d_alignment)
                        rows = run_cell(method_name, compressor, k_per_layer, v_per_layer, ratio, base_row)
                        for row in rows:
                            out_f.write(json.dumps(row) + "\n")
                        out_f.flush()
                        agg = rows[-1]
                        print(
                            f"seed{seed} {method_name:<14} R={ratio:>4.1f}  "
                            f"achieved={agg['achieved_ratio']:.3f}x  "
                            f"errK={agg['rel_err_k']:.4f} errV={agg['rel_err_v']:.4f}",
                            flush=True,
                        )
                    except Exception as exc:
                        err_row = {
                            **base_row, "target_ratio": float(ratio), "layer": "aggregate",
                            "achieved_ratio": None, "persistent_bytes": None, "original_bytes": None,
                            "rel_err_k": None, "rel_err_v": None,
                            "status": "error", "error": f"{type(exc).__name__}: {exc}",
                        }
                        out_f.write(json.dumps(err_row) + "\n")
                        out_f.flush()
                        print(f"seed{seed} {method_name:<14} R={ratio:>4.1f}  ERROR {err_row['error']}", flush=True)

            del k_per_layer, v_per_layer
            if str(args.device).startswith("cuda"):
                torch.cuda.empty_cache()

    print("FAITHFUL_TUCKER_VS_2D_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
