from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from experiments.paper1_structure.decomp_formats import compress, rank_for_ratio
from kv_compress.allocation import BudgetSpec, LagrangianRankAllocator
from kv_compress.decompositions.tucker4d import Tucker4D
from kv_extraction.data import load_wikitext2_sequences
from kv_extraction.hooks import KVExtractor


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--ratios", type=float, nargs="+", default=[2.0, 3.0, 4.0, 5.0])
    ap.add_argument("--layers", type=int, nargs="+", default=None)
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
    header = {"header": True, "model": Path(args.model.rstrip("/")).name,
              "torch": torch.__version__, "device": args.device,
              "seq_len": args.seq_len, "seeds": args.seeds, "ratios": args.ratios}
    with args.output.open("a") as out:
        out.write(json.dumps(header) + "\n")
        for seed in args.seeds:
            extractor = KVExtractor(model)
            extractor.install_hooks()
            try:
                kv = extractor.extract(chunks[seed].to(args.device))
            finally:
                extractor.remove_hooks()
            for layer in layers:
                for side, key in (("k", "k_pre_rope"), ("v", "v")):
                    X = kv[layer][key].float().cpu()
                    n_h, T, d_h = X.shape
                    norm = torch.norm(X)
                    for ratio in args.ratios:
                        t0 = time.time()
                        fixed = rank_for_ratio("tucker", ratio, n_h, T, d_h)
                        free = allocator.allocate([X], BudgetSpec(mode="ratio", value=ratio, dtype_bytes=2), decomp)[0]
                        e_fixed, p_fixed, _ = compress("tucker", X, fixed, norm)
                        e_free, p_free, _ = compress("tucker", X, free, norm)
                        row = {"seed": seed, "layer": layer, "side": side, "target_ratio": ratio,
                               "n_h": n_h, "T": T, "d_h": d_h,
                               "rank_fixed": list(fixed), "err_fixed": e_fixed, "ratio_fixed": n_h * T * d_h / p_fixed,
                               "rank_free": list(free), "err_free": e_free, "ratio_free": n_h * T * d_h / p_free,
                               "secs": time.time() - t0}
                        out.write(json.dumps(row) + "\n")
                        out.flush()
                print(f"seed {seed} layer {layer} done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
