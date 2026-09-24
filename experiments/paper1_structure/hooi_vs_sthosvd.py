from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import tensorly as tl
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from kv_compress.allocation import BudgetSpec, LagrangianRankAllocator
from kv_compress.decompositions.tucker4d import Tucker4D, _st_hosvd
from kv_extraction.data import load_wikitext2_sequences
from kv_extraction.hooks import KVExtractor

tl.set_backend("pytorch")


def rel_err(X: torch.Tensor, core: torch.Tensor, factors: list[torch.Tensor]) -> float:
    return float(torch.norm(X - tl.tucker_to_tensor((core, factors))) / torch.norm(X))


def hooi(X: torch.Tensor, ranks: tuple[int, ...], factors: list[torch.Tensor], n_iter: int):
    factors = list(factors)
    for _ in range(n_iter):
        for n in range(X.ndim):
            Y = tl.tenalg.multi_mode_dot(X, factors, transpose=True, skip=n)
            U, _, _ = torch.linalg.svd(tl.unfold(Y, n), full_matrices=False)
            factors[n] = U[:, :ranks[n]]
    core = tl.tenalg.multi_mode_dot(X, factors, transpose=True)
    return core, factors


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--ratios", type=float, nargs="+", default=[2.0, 3.0, 4.0, 5.0])
    ap.add_argument("--layers", type=int, nargs="+", default=None, help="default: all layers")
    ap.add_argument("--hooi-iters", type=int, default=10)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float16, attn_implementation="eager", device_map=args.device,
    )
    model.eval()
    layers = args.layers if args.layers is not None else list(range(model.config.num_hidden_layers))
    chunks = load_wikitext2_sequences(tokenizer, args.seq_len, num_samples=max(args.seeds) + 1)

    decomp = Tucker4D()
    allocator = LagrangianRankAllocator(active_modes=(0, 1, 2))
    max_abs = 0.0
    n_rows = 0
    with args.output.open("a") as out:
        for seed in args.seeds:
            extractor = KVExtractor(model)
            extractor.install_hooks()
            try:
                kv = extractor.extract(chunks[seed].to(args.device))
            finally:
                extractor.remove_hooks()
            for layer in layers:
                for side, key in (("k", "k_pre_rope"), ("v", "v")):
                    X = kv[layer][key].float()
                    for ratio in args.ratios:
                        ranks = allocator.allocate([X], BudgetSpec(mode="ratio", value=ratio, dtype_bytes=2), decomp)[0]
                        core, factors = _st_hosvd(X, ranks)
                        e_st = rel_err(X, core, factors)
                        core_h, factors_h = hooi(X, ranks, factors, args.hooi_iters)
                        e_hooi = rel_err(X, core_h, factors_h)
                        row = {"seed": seed, "layer": layer, "side": side, "target_ratio": ratio,
                               "ranks": list(ranks), "err_sthosvd": e_st, "err_hooi": e_hooi,
                               "hooi_iters": args.hooi_iters, "delta": e_hooi - e_st}
                        out.write(json.dumps(row) + "\n")
                        max_abs = max(max_abs, abs(e_hooi - e_st))
                        n_rows += 1
                out.flush()
                print(f"seed {seed} layer {layer} done  max |err_hooi - err_sthosvd| so far {max_abs:.3e}", flush=True)
    print(f"rows {n_rows}  max |err_hooi - err_sthosvd| = {max_abs:.3e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
