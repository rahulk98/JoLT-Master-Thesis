from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

from experiments.paper1_structure.certificate.kv_data import ROOT as OUT_DIR
from kv_extraction.corpora import load_mixed_chunks
from kv_extraction.hooks import KVExtractor

CONTEXTS = (512, 1024, 2048)
N_SEQS = 8
LAYERS = (3, 9, 15, 21, 27)


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="local model directory")
    ap.add_argument("--contexts", type=int, nargs="+", default=list(CONTEXTS))
    ap.add_argument("--n-seqs", type=int, default=N_SEQS)
    ap.add_argument("--layers", type=int, nargs="+", default=list(LAYERS))
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--smoke", action="store_true",
                    help="T=128, 1 sequence, saved under seq128/ as a pipeline check")
    return ap.parse_args()


def load_model(source: str, device: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    print(f"Loading tokenizer {source} ...")
    tok = AutoTokenizer.from_pretrained(source)
    print(f"Loading model {source} (fp16, {device}) ...")
    t0 = time.time()
    model = AutoModelForCausalLM.from_pretrained(source, dtype=torch.float16)
    model.to(device)
    model.eval()
    print(f"Model loaded in {time.time() - t0:.1f}s")
    return tok, model


def main() -> int:
    args = parse_args()
    contexts = [128] if args.smoke else args.contexts
    n_seqs = 1 if args.smoke else args.n_seqs
    keep_layers = args.layers
    device = args.device
    out_root = args.out_dir

    tok, model = load_model(args.model, device)
    n_layers_model = model.config.num_hidden_layers
    bad = [l for l in keep_layers if not (0 <= l < n_layers_model)]
    if bad:
        print(f"FATAL: layers {bad} out of range for {n_layers_model}-layer model.")
        return 1

    extractor = KVExtractor(model)
    extractor.install_hooks()
    extractor._remove_rope_patch()

    manifest: list[dict] = []
    for T in contexts:
        print(f"\n--- context T={T} ---")
        chunks = load_mixed_chunks(tok, chunk_len=T, n_total=n_seqs, wikitext_fraction=0.5)
        if len(chunks) < n_seqs:
            print(f"WARNING: only {len(chunks)} chunks available at T={T} (requested {n_seqs}).")
        out_dir = out_root / f"seq{T}"
        out_dir.mkdir(parents=True, exist_ok=True)
        for i, chunk in enumerate(chunks):
            t0 = time.time()
            input_ids = chunk.input_ids.to(device)
            with torch.no_grad():
                layers = extractor.extract(input_ids)
            saved = {
                idx: {
                    "k": layers[idx]["k_pre_rope"].to("cpu"),
                    "v": layers[idx]["v"].to("cpu"),
                }
                for idx in keep_layers
            }
            del layers
            if device.startswith("cuda"):
                torch.cuda.empty_cache()
            path = out_dir / f"sample_{i:02d}.pt"
            torch.save(
                {"layers": saved, "source": chunk.source, "chunk_index": chunk.index, "T": T},
                path,
            )
            shape = tuple(saved[keep_layers[0]]["k"].shape)
            dt = time.time() - t0
            print(f"  [{chunk.source:9s} #{chunk.index}] -> {path.name}  "
                  f"K/V shape {shape} x {len(keep_layers)} layers  ({dt:.1f}s)")
            manifest.append({
                "T": T, "sample": i, "source": chunk.source,
                "chunk_index": chunk.index, "path": str(path.relative_to(out_root)),
                "layers": list(keep_layers), "shape": list(shape),
            })

    extractor.remove_hooks()
    (out_root / "manifest.json").write_text(json.dumps({
        "model": Path(str(args.model).rstrip("/")).name, "device": device, "dtype": "float16",
        "kind": "pre_rope_k_and_v", "samples": manifest,
    }, indent=2))
    print(f"\nDone. {len(manifest)} samples written under {out_root}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
