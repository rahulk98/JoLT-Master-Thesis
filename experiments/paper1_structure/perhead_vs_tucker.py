from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

from kv_extraction.capture import capture_prefill_kv
from kv_extraction.corpora import load_mixed_chunks
from kv_extraction.models import DTYPE_MAP, load_model_and_tokenizer, seed_everything
from kv_methods import get_compressor
from kv_methods.evaluation import reconstruction_error

METHODS = ("tucker_only", "per_head_svd")


def _mean(xs: list[float]) -> float:
    return sum(xs) / max(1, len(xs))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    ap.add_argument("--ctx-lens", type=int, nargs="+", default=[1024])
    ap.add_argument("--ratios", type=float, nargs="+", default=[2.0, 3.0, 4.0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--n-recon-chunks", type=int, default=50)
    ap.add_argument("--n-chunk-pool", type=int, default=150,
                    help="size of the mixed WikiText-2/C4 pool the recon chunks are drawn from")
    ap.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)

    model, tokenizer = load_model_and_tokenizer(args.model, DTYPE_MAP[args.dtype])
    model_name = Path(str(args.model).rstrip("/")).name
    device = next(model.parameters()).device

    with args.output.open("a") as out_f:
        for seed in args.seeds:
            seed_everything(int(seed))
            for ctx in args.ctx_lens:
                chunks = load_mixed_chunks(tokenizer, chunk_len=ctx, n_total=max(args.n_chunk_pool, args.n_recon_chunks, 1))
                if int(seed) != 0:
                    random.Random(int(seed)).shuffle(chunks)
                chunks = chunks[:max(1, args.n_recon_chunks)]
                acc = {(m, r): {"k": [], "v": [], "ratio": [], "p": [], "o": []}
                       for m in args.methods for r in args.ratios}
                for i, chunk in enumerate(chunks):
                    k, v, _cos, _sin, _q = capture_prefill_kv(model, chunk.input_ids.to(device), capture_q=False)
                    for method_name in args.methods:
                        for ratio in args.ratios:
                            res = reconstruction_error(get_compressor(method_name), k, v, target_ratio=ratio)
                            a = acc[(method_name, ratio)]
                            a["k"].append(res.rel_err_k_mean)
                            a["v"].append(res.rel_err_v_mean)
                            a["ratio"].append(res.achieved_ratio)
                            a["p"].append(float(res.persistent_bytes))
                            a["o"].append(float(res.original_bytes))
                    del k, v
                    print(f"seed={seed} ctx={ctx} chunk {i + 1}/{len(chunks)} {chunk.source}/{chunk.index}", flush=True)
                for (method_name, ratio), a in acc.items():
                    row = {
                        "method": method_name,
                        "model": model_name,
                        "ctx_len": int(ctx),
                        "ratio_target": float(ratio),
                        "ratio_achieved_mean": _mean(a["ratio"]),
                        "rel_err_k_mean": _mean(a["k"]),
                        "rel_err_v_mean": _mean(a["v"]),
                        "persistent_bytes_mean": _mean(a["p"]),
                        "original_bytes_mean": _mean(a["o"]),
                        "n_recon_chunks_used": len(a["k"]),
                        "seed": int(seed),
                        "status": "ok",
                        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    }
                    out_f.write(json.dumps(row) + "\n")
                    out_f.flush()
                    print(f"seed={seed} ctx={ctx} {method_name} R={ratio:.1f} "
                          f"errK={row['rel_err_k_mean']:.4f} errV={row['rel_err_v_mean']:.4f}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
