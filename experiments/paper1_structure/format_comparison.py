from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from experiments.paper1_structure.decomp_formats import CP_INIT, compress, rank_for_ratio
from kv_extraction.data import load_wikitext2_sequences
from kv_extraction.hooks import KVExtractor

METHODS = ("tucker", "cp", "tt", "tsvd")


def _existing_ok_keys(path: Path) -> set[tuple]:
    keys: set[tuple] = set()
    if not path.exists():
        return keys
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("status") != "ok":
                continue

            is_cp = r["method"] == "cp"
            if is_cp:
                cp_budget = r.get("cp_n_iter_max")
                cp_tol = r.get("cp_tol")
                cp_tol = 1e-6 if cp_tol is None else cp_tol
                rstate = r.get("random_state")
                rstate = int(r["seed"]) if rstate is None else rstate

                cp_init = r.get("cp_init")
                cp_init = "svd" if cp_init is None else cp_init
            else:
                cp_budget = cp_tol = rstate = cp_init = None
            keys.add((
                str(r.get("model")), int(r.get("T", -1)),
                int(r["seed"]), int(r["layer"]), r["method"],
                round(float(r["target_ratio"]), 4), cp_budget, cp_tol, rstate, cp_init,
            ))
    return keys


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/mistral-7b-v0.3")
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--ratios", type=float, nargs="+", default=[1.0, 2.0, 3.0, 4.0, 5.0])
    ap.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    ap.add_argument("--layers", type=int, nargs="+", default=None, help="default: all layers")
    ap.add_argument("--cp-n-iter-max", type=int, default=300)
    ap.add_argument("--cp-tol", type=float, default=1e-6, help="CP/ALS convergence tolerance")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--no-skip-existing", action="store_true")
    args = ap.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    done = set() if args.no_skip_existing else _existing_ok_keys(args.output)
    model_name = Path(str(args.model).rstrip("/")).name

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.float16, attn_implementation="eager", device_map=args.device,
    )
    model.eval()
    n_layers = model.config.num_hidden_layers
    layers = args.layers if args.layers is not None else list(range(n_layers))

    n_chunks = max(args.seeds) + 1
    chunks = load_wikitext2_sequences(tokenizer, args.seq_len, num_samples=n_chunks)

    with args.output.open("a") as out:
        for seed in args.seeds:
            if seed >= len(chunks):
                raise SystemExit(f"seed {seed} out of range: only {len(chunks)} chunks at seq_len={args.seq_len}")
            input_ids = chunks[seed].to(args.device)
            extractor = KVExtractor(model)
            extractor.install_hooks()
            try:
                kv = extractor.extract(input_ids)
            finally:
                extractor.remove_hooks()

            for layer in layers:
                K = kv[layer]["k_pre_rope"].float()
                V = kv[layer]["v"].float()
                n_h, T, d_h = K.shape
                original = n_h * T * d_h
                k_norm = torch.norm(K)
                v_norm = torch.norm(V)
                for method in args.methods:
                    for ratio in args.ratios:
                        is_cp = method == "cp"
                        cp_budget = args.cp_n_iter_max if is_cp else None
                        cp_tol = args.cp_tol if is_cp else None
                        rstate = int(seed) if is_cp else None
                        cp_init = CP_INIT if is_cp else None
                        key = (model_name, T, int(seed), int(layer), method,
                               round(float(ratio), 4), cp_budget, cp_tol, rstate, cp_init)
                        if key in done:
                            continue
                        row = {
                            "model": model_name, "seed": int(seed), "layer": int(layer),
                            "n_h": n_h, "T": T, "d_h": d_h,
                            "method": method, "target_ratio": float(ratio),
                            "cp_n_iter_max": cp_budget, "cp_tol": cp_tol, "random_state": rstate,
                            "cp_init": cp_init,
                        }
                        try:
                            rank = rank_for_ratio(method, ratio, n_h, T, d_h)
                            k_err, k_comp, k_info = compress(method, K, rank, k_norm,
                                                             cp_n_iter_max=args.cp_n_iter_max,
                                                             cp_tol=args.cp_tol, random_state=int(seed))
                            v_err, v_comp, v_info = compress(method, V, rank, v_norm,
                                                             cp_n_iter_max=args.cp_n_iter_max,
                                                             cp_tol=args.cp_tol, random_state=int(seed))
                            row.update({
                                "rank": rank,
                                "k_error": k_err, "v_error": v_err,
                                "k_compressed": k_comp, "v_compressed": v_comp,
                                "k_ratio": original / k_comp, "v_ratio": original / v_comp,
                                "cp_n_iter_k": k_info.get("cp_n_iter"), "cp_converged_k": k_info.get("cp_converged"),
                                "cp_n_iter_v": v_info.get("cp_n_iter"), "cp_converged_v": v_info.get("cp_converged"),
                                "status": "ok", "error": None,
                            })
                        except Exception as exc:
                            row.update({"status": "error", "error": f"{type(exc).__name__}: {exc}"})
                        out.write(json.dumps(row) + "\n")
                        out.flush()
                        s = f"seed{seed} L{layer:>2} {method:>6} r{ratio:>4.1f}"
                        if row["status"] == "ok":
                            print(f"{s}  K {row['k_ratio']:5.2f}x err={row['k_error']:.4f} | "
                                  f"V {row['v_ratio']:5.2f}x err={row['v_error']:.4f}", flush=True)
                        else:
                            print(f"{s}  ERROR {row['error']}", flush=True)
            del kv
            if str(args.device).startswith("cuda"):
                torch.cuda.empty_cache()

    print("EXP3_ALL_LAYERS_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
