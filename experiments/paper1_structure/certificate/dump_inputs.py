from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from kv_extraction.capture import capture_prefill_kv
from kv_extraction.corpora import load_mixed_chunks
from kv_extraction.models import DTYPE_MAP

REPO_ROOT = Path(__file__).resolve().parents[3]


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="local model directory")
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--n-seqs", type=int, default=4)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    model_name = Path(str(args.model).rstrip("/")).name

    out_dir = args.out_dir or (REPO_ROOT / "outputs" / "theory_inputs" / model_name / f"seq{args.seq_len}")
    if out_dir.exists() and any(out_dir.glob("sample_*.pt")):
        print(f"FATAL: {out_dir} already has sample files; refusing to overwrite.", file=sys.stderr)
        return 1
    out_dir.mkdir(parents=True, exist_ok=True)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"Loading tokenizer/model {args.model} ({args.dtype}, {args.device}) ...")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=DTYPE_MAP[args.dtype], device_map=args.device,
    )
    model.eval()
    n_layers = model.config.num_hidden_layers
    n_kv = model.config.num_key_value_heads
    d_h = getattr(model.config, "head_dim", None) or (model.config.hidden_size // model.config.num_attention_heads)

    chunks = load_mixed_chunks(tokenizer, chunk_len=args.seq_len, n_total=args.n_seqs, wikitext_fraction=0.5)

    manifest = {
        "model": model_name,
        "model_path": str(args.model),
        "dtype": args.dtype,
        "torch_version": torch.__version__,
        "layers": n_layers,
        "n_kv": n_kv,
        "d_h": d_h,
        "T": args.seq_len,
        "kind": "pre_rope_k_and_v",
        "samples": [],
    }

    for i, chunk in enumerate(chunks):
        input_ids = chunk.input_ids.to(args.device)
        with torch.no_grad():
            k_per_layer, v_per_layer, _cos, _sin, _q = capture_prefill_kv(model, input_ids, capture_q=False)
        assert len(k_per_layer) == n_layers, f"expected {n_layers} layers, got {len(k_per_layer)}"
        shape = tuple(k_per_layer[0].shape)
        assert shape == (n_kv, args.seq_len, d_h), f"unexpected per-layer shape {shape}"

        layers = {
            idx: {"k": k_per_layer[idx].to(torch.float16).cpu(), "v": v_per_layer[idx].to(torch.float16).cpu()}
            for idx in range(n_layers)
        }
        path = out_dir / f"sample_{i:02d}.pt"
        torch.save(
            {"layers": layers, "source": chunk.source, "chunk_index": chunk.index, "T": args.seq_len},
            path,
        )
        print(f"  [{chunk.source:9s} #{chunk.index}] -> {path.name}  K/V shape {shape} x {n_layers} layers")
        manifest["samples"].append({
            "sample": i, "source": chunk.source, "chunk_index": chunk.index,
            "path": path.name, "shape": list(shape),
        })
        del k_per_layer, v_per_layer
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"\nDone. {len(manifest['samples'])} samples written under {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
