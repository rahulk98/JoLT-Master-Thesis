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
from kv_methods.contract import Compressor

from .jsonl_resume import existing_done_cells

REPO_ROOT = Path(__file__).resolve().parents[2]

warnings.filterwarnings("ignore", category=DeprecationWarning)

DTYPE_BYTES = 2

DEFAULT_RATIOS = (2.0, 3.0, 4.0)
DEFAULT_SEEDS = (0, 1, 2)
DEFAULT_GROUPING = "fixed:4"

ARMS: dict[str, tuple[int, "callable"] | None] = {
    "t4d_free": None,
    "t4d_rL3": (0, lambda n_kv: 3),
    "t4d_rL2": (0, lambda n_kv: 2),
    "t4d_rh_half": (1, lambda n_kv: max(1, n_kv // 2)),
    "t4d_rh_quarter": (1, lambda n_kv: max(1, n_kv // 4)),
}
DEFAULT_METHODS = tuple(ARMS)


class ForcedRankTucker4D(Tucker4D):
    def __init__(self, forced_mode: int | None, forced_rank: int | None):
        super().__init__()
        self.forced_mode = forced_mode
        self.forced_rank = forced_rank

    def max_ranks(self, shape: tuple[int, ...]) -> tuple[int, ...]:
        base = list(super().max_ranks(shape))
        if self.forced_mode is not None:
            base[self.forced_mode] = min(int(self.forced_rank), base[self.forced_mode])
        return tuple(base)


def active_modes_for(forced_mode: int | None) -> tuple[int, ...]:
    all_modes = (0, 1, 2, 3)
    if forced_mode is None:
        return all_modes
    return tuple(m for m in all_modes if m != forced_mode)


def _tail_energies(X: torch.Tensor, ranks: tuple[int, ...]) -> list[float]:
    X64 = X.to(torch.float64)
    nrm = torch.linalg.vector_norm(X64)
    out = []
    for m in range(X.ndim):
        unf = X64.movedim(m, 0).reshape(X.shape[m], -1)
        s = torch.linalg.svdvals(unf)
        out.append(float(((s[ranks[m]:] ** 2).sum()) ** 0.5 / nrm))
    return out


@dataclass
class ModeRankAblationState:
    groups: list[list[int]]
    layer_to_group_slot: dict[int, tuple[int, int]]
    approx_k: list
    approx_v: list
    ranks_k: list
    ranks_v: list
    persistent_bytes: int
    original_bytes: int
    frob_norm_k: dict[int, float]
    frob_norm_v: dict[int, float]
    tail_k: list
    tail_v: list
    recon_k: dict[int, torch.Tensor] = field(default_factory=dict)
    recon_v: dict[int, torch.Tensor] = field(default_factory=dict)


class ModeRankAblationCompressor(Compressor):
    k_space = "pre_rope"
    needs_q = False

    def __init__(self, arm_name: str, n_kv: int, grouping: str, alignment_source: str = "k_only"):
        if arm_name not in ARMS:
            raise ValueError(f"unknown arm {arm_name!r}; choices: {list(ARMS)}")
        spec = ARMS[arm_name]
        self.arm_name = arm_name
        self.name = arm_name
        self.grouping = grouping
        self.alignment_source = alignment_source
        self.forced_mode = spec[0] if spec is not None else None
        self.forced_rank = int(spec[1](n_kv)) if spec is not None else None

    def fit(
        self,
        k_per_layer: dict[int, torch.Tensor],
        v_per_layer: dict[int, torch.Tensor],
        target_ratio: float,
        dtype_bytes: int = 2,
        *,
        q_per_layer: dict[int, torch.Tensor] | None = None,
    ) -> ModeRankAblationState:
        layers_kv = {i: {"k": k_per_layer[i], "v": v_per_layer[i]} for i in k_per_layer}
        grouper = parse_grouping_id(self.grouping, alignment_source=self.alignment_source)
        groups = grouper.assign(layers_kv)
        k_stacks = stack_groups(layers_kv, groups, "k")
        v_stacks = stack_groups(layers_kv, groups, "v")

        decomp = ForcedRankTucker4D(self.forced_mode, self.forced_rank)
        allocator = LagrangianRankAllocator(active_modes=active_modes_for(self.forced_mode))
        budget = BudgetSpec(mode="ratio", value=float(target_ratio), dtype_bytes=int(dtype_bytes))
        ranks_k, ranks_v = allocator.allocate_joint(k_stacks, v_stacks, budget, decomp)

        tail_k = [_tail_energies(k_stacks[g], ranks_k[g]) for g in range(len(groups))]
        tail_v = [_tail_energies(v_stacks[g], ranks_v[g]) for g in range(len(groups))]
        frob_norm_k = {i: float(torch.linalg.vector_norm(k_per_layer[i].to(torch.float32))) for i in k_per_layer}
        frob_norm_v = {i: float(torch.linalg.vector_norm(v_per_layer[i].to(torch.float32))) for i in v_per_layer}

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

        return ModeRankAblationState(
            groups=groups,
            layer_to_group_slot=layer_to_group_slot,
            approx_k=approx_k,
            approx_v=approx_v,
            ranks_k=[list(r) for r in ranks_k],
            ranks_v=[list(r) for r in ranks_v],
            persistent_bytes=int(compressed_bytes),
            original_bytes=int(original_bytes),
            frob_norm_k=frob_norm_k,
            frob_norm_v=frob_norm_v,
            tail_k=tail_k,
            tail_v=tail_v,
        )

    def begin_forward(self, state: ModeRankAblationState) -> None:
        return

    def reconstruct(self, state: ModeRankAblationState, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        g_idx, slot = state.layer_to_group_slot[layer_idx]
        if g_idx not in state.recon_k:
            state.recon_k[g_idx] = state.approx_k[g_idx].reconstruct()
            state.recon_v[g_idx] = state.approx_v[g_idx].reconstruct()
        return state.recon_k[g_idx][slot], state.recon_v[g_idx][slot]

    def persistent_bytes(self, state: ModeRankAblationState) -> int:
        return state.persistent_bytes

    def original_bytes(self, state: ModeRankAblationState) -> int:
        return state.original_bytes


def make_compressor(arm_name: str, n_kv: int, grouping: str, alignment_source: str) -> Compressor:
    return ModeRankAblationCompressor(arm_name, n_kv, grouping, alignment_source)


def method_provenance(arm_name: str, n_kv: int, grouping: str, alignment_source: str) -> dict:
    spec = ARMS[arm_name]
    forced_mode = spec[0] if spec is not None else None
    forced_rank = int(spec[1](n_kv)) if spec is not None else None
    return {
        "active_modes": list(active_modes_for(forced_mode)),
        "grouping": grouping,
        "alignment_source": alignment_source,
        "allocator": "LagrangianRankAllocator (residual-free, no JL bits)",
        "forced_mode": forced_mode,
        "forced_mode_name": {0: "layer", 1: "head"}.get(forced_mode),
        "forced_rank": forced_rank,
    }


def run_cell(
    method_name: str,
    compressor: ModeRankAblationCompressor,
    k_per_layer: dict[int, torch.Tensor],
    v_per_layer: dict[int, torch.Tensor],
    target_ratio: float,
    base_row: dict,
) -> list[dict]:
    state = compressor.fit(k_per_layer, v_per_layer, target_ratio, DTYPE_BYTES)
    layer_idxs = sorted(k_per_layer)
    errs_k: list[float] = []
    errs_v: list[float] = []
    for layer_idx in layer_idxs:
        k_hat, v_hat = compressor.reconstruct(state, layer_idx)
        k, v = k_per_layer[layer_idx], v_per_layer[layer_idx]
        errs_k.append(float((k - k_hat.to(k.dtype).to(k.device)).norm() / k.norm()))
        errs_v.append(float((v - v_hat.to(v.dtype).to(v.device)).norm() / v.norm()))

    persistent_bytes = compressor.persistent_bytes(state)
    original_bytes = compressor.original_bytes(state)
    cell_common = {
        **base_row,
        "target_ratio": float(target_ratio),
        "achieved_ratio": float(original_bytes) / float(max(1, persistent_bytes)),
        "persistent_bytes": int(persistent_bytes),
        "original_bytes": int(original_bytes),
        "status": "ok",
        "error": None,
    }
    rows = [
        {**cell_common, "layer": int(layer_idx),
         "rel_err_k": errs_k[slot], "rel_err_v": errs_v[slot]}
        for slot, layer_idx in enumerate(layer_idxs)
    ]
    rows.append({
        **cell_common, "layer": "aggregate",
        "rel_err_k": sum(errs_k) / len(errs_k),
        "rel_err_v": sum(errs_v) / len(errs_v),
        "ranks_k": state.ranks_k,
        "ranks_v": state.ranks_v,
        "groups": state.groups,
        "frob_norm_k": state.frob_norm_k,
        "frob_norm_v": state.frob_norm_v,
        "tail_k": state.tail_k,
        "tail_v": state.tail_v,
    })
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/mistral-7b-v0.3")
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    ap.add_argument("--ratios", type=float, nargs="+", default=list(DEFAULT_RATIOS))
    ap.add_argument("--methods", nargs="+", default=list(DEFAULT_METHODS), choices=list(DEFAULT_METHODS))
    ap.add_argument("--grouping", default=DEFAULT_GROUPING,
                    help='layer-grouping id for the Tucker-4D group axis, e.g. "fixed:4" or "adaptive"')
    ap.add_argument("--tucker4d-alignment", choices=["k_only", "v_only", "joint"], default="k_only")
    ap.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--output", type=Path, default=None)
    ap.add_argument("--no-skip-existing", action="store_true")
    args = ap.parse_args()

    if args.output is None:
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        model_name = Path(str(args.model).rstrip("/")).name
        args.output = REPO_ROOT / "outputs" / f"s4_mode_rank_ablation_{model_name}_{ts}.jsonl"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    done = set() if args.no_skip_existing else existing_done_cells(args.output)

    print(
        f"[s4-ablation] model={args.model} seq_len={args.seq_len} seeds={args.seeds} "
        f"ratios={args.ratios} methods={args.methods} grouping={args.grouping} "
        f"output={args.output} existing_cells={len(done)}",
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
        "schema_version": 2,
        "script": "s4_mode_rank_ablation.py",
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

            print(f"\n[s4-ablation] === seed={seed}: capturing prefill K/V ===", flush=True)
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
                        "provenance": method_provenance(method_name, n_kv, args.grouping, args.tucker4d_alignment),
                    }
                    try:
                        compressor = make_compressor(method_name, n_kv, args.grouping, args.tucker4d_alignment)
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

    print("S4_MODE_RANK_ABLATION_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
