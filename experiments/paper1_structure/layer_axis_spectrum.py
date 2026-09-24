from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch

from kv_compress.grouping import parse_grouping_id
from kv_extraction.capture import capture_prefill_kv
from kv_extraction.corpora import _concat_text
from kv_extraction.models import DTYPE_MAP


def gpu_and_version_info() -> dict[str, Any]:
    info: dict[str, Any] = {
        "pytorch_version": torch.__version__,
        "cuda_version": None,
        "gpu_model": None,
    }
    if torch.cuda.is_available():
        try:
            info["cuda_version"] = torch.version.cuda
            info["gpu_model"] = torch.cuda.get_device_name(0)
        except Exception:
            pass
    return info


def chunk_tokens(ids: torch.Tensor, chunk_len: int, n_chunks: int) -> list[tuple[int, torch.Tensor]]:
    out = []
    for i in range(n_chunks):
        out.append((i, ids[i * chunk_len : (i + 1) * chunk_len]))
    return out


def load_validation_chunks(tokenizer, chunk_len: int, n_chunks: int) -> list[tuple[int, torch.Tensor]]:
    from datasets import load_dataset

    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="validation")
    text = _concat_text(ds, text_field="text")
    ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids[0]
    max_available = ids.shape[0] // chunk_len
    if n_chunks > max_available:
        raise ValueError(f"requested {n_chunks} chunks of {chunk_len} tokens, only {max_available} available")
    return chunk_tokens(ids, chunk_len, n_chunks)


def unfold_mode0(x: torch.Tensor) -> torch.Tensor:
    return x.reshape(x.shape[0], -1)


def singular_values_via_gram(m: torch.Tensor) -> torch.Tensor:
    m64 = m.to(torch.float64)
    gram = m64 @ m64.T
    sv = torch.linalg.svdvals(gram).clamp(min=0.0).sqrt()
    return sv.to(torch.float32)


def spectral_stats(sigma: torch.Tensor) -> dict:
    sigma_list = sigma.tolist()
    n = len(sigma_list)
    sigma_1 = sigma_list[0]
    sigma_min = sigma_list[-1]
    ratio_1_min = 1.0 if n <= 1 else sigma_1 / sigma_min
    energy = [s * s for s in sigma_list]
    total = sum(energy)

    def energy_topk(k: int) -> float:
        k = min(k, n)
        return sum(energy[:k]) / total if total > 0 else 1.0

    def r_for_pct(pct: float) -> int:
        threshold = (pct / 100.0) ** 2
        for r in range(1, n + 1):
            tail = sum(energy[r:])
            if total == 0 or (tail / total) <= threshold:
                return r
        return n

    return {
        "sigma": sigma_list,
        "sigma_1": sigma_1,
        "sigma_min": sigma_min,
        "ratio_1_min": ratio_1_min,
        "energy_top8": energy_topk(8),
        "energy_top16": energy_topk(16),
        "r_for_10pct": r_for_pct(10.0),
        "r_for_20pct": r_for_pct(20.0),
    }


def _summary_block(draws: list[dict]) -> dict:
    out = {}
    for tensor in ("K", "V"):
        for field in ("ratio_1_min", "energy_top8", "energy_top16"):
            vals = [d[tensor]["layer_axis"][field] for d in draws]
            out[f"{tensor}_{field}"] = {
                "min": min(vals),
                "max": max(vals),
                "mean": sum(vals) / len(vals),
            }
    return out


def load_jsonl_reference(jsonl_path: Path) -> dict:
    if not jsonl_path.exists():
        raise FileNotFoundError(
            f"reference file not found: {jsonl_path}; omit --reference to skip it"
        )
    ref = {}
    with jsonl_path.open() as f:
        for line in f:
            r = json.loads(line)
            if r.get("layer") == 15 and r.get("mode") == "heads":
                ref[(r["draw_index"], r["tensor"])] = r["dynamic_range"]
    return ref


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--n-draws", type=int, default=5)
    p.add_argument("--T", type=int, default=1024)
    p.add_argument("--output", default=None)
    p.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="bf16")
    p.add_argument("--reference", default=None, help="path to an optional dynamic-range reference jsonl")
    p.add_argument("--grouping", default="adaptive", help='"adaptive" (k_only) or "fixed:N"')
    args = p.parse_args()

    out_dir = Path("outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.output is None:
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        model_name = Path(str(args.model).rstrip("/")).name
        output_path = out_dir / f"layer_axis_spectrum_{model_name}_{ts}Z.json"
    else:
        output_path = Path(args.output)
    if output_path.exists():
        raise FileExistsError(f"output already exists: {output_path}")

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=DTYPE_MAP[args.dtype],
        device_map="cuda" if torch.cuda.is_available() else "cpu",
    )
    model.eval()

    chunks = load_validation_chunks(tokenizer, args.T, args.n_draws)

    if args.reference is not None:
        jsonl_ref = load_jsonl_reference(Path(args.reference))
    else:
        jsonl_ref = {}

    draws_out = []
    for draw_index, ids in chunks:
        input_ids = ids.unsqueeze(0)
        k_per_layer, v_per_layer, _, _, _ = capture_prefill_kv(model, input_ids)

        n_layers = len(k_per_layer)
        n_kv, T, d_h = k_per_layer[0].shape

        draw_entry = {"chunk_index": draw_index}

        for tensor_name, per_layer in (("K", k_per_layer), ("V", v_per_layer)):
            stacked = torch.stack([per_layer[i].cpu() for i in sorted(per_layer)], dim=0)

            layer_axis_stats = spectral_stats(
                singular_values_via_gram(unfold_mode0(stacked))
            )

            layer15 = per_layer[15].cpu()
            head_axis_stats = spectral_stats(singular_values_via_gram(unfold_mode0(layer15)))
            head_axis_stats["jsonl_reference_dynamic_range"] = jsonl_ref.get(
                (draw_index, "K_pre_rope" if tensor_name == "K" else "V")
            )

            groups = parse_grouping_id(args.grouping, alignment_source="k_only").assign(
                {i: {"k": k_per_layer[i], "v": v_per_layer[i]} for i in k_per_layer}
            )
            groups_out = []
            for g in groups:
                g_stack = torch.stack([per_layer[i].cpu() for i in g], dim=0)
                if len(g) >= 2:
                    stats = spectral_stats(singular_values_via_gram(unfold_mode0(g_stack)))
                    groups_out.append({
                        "group": g,
                        "layers": g,
                        "n_layers": len(g),
                        "sigma": stats["sigma"],
                        "ratio_1_min": stats["ratio_1_min"],
                        "energy_top8": stats["energy_top8"],
                        "energy_top16": stats["energy_top16"],
                    })
                else:
                    groups_out.append({
                        "group": g,
                        "layers": g,
                        "n_layers": len(g),
                        "sigma": [1.0],
                        "ratio_1_min": 1.0,
                        "energy_top8": 1.0,
                        "energy_top16": 1.0,
                    })

            draw_entry[tensor_name] = {
                "layer_axis": layer_axis_stats,
                "head_axis_layer15": head_axis_stats,
                "groups": groups_out,
            }

        draws_out.append(draw_entry)

    metadata = {
        "model": args.model,
        **gpu_and_version_info(),
        "T": args.T,
        "n_layers": n_layers,
        "n_kv": n_kv,
        "d_h": d_h,
        "chunk_source": "wikitext2_validation_nonoverlap",
        "grouping": args.grouping,
        "dtype_for_svd": "float32/float64_gram",
        "unfolding_definition": "layer_axis: (L, n_kv*T*d_h) mode-0 unfold; head_axis_layer15: (n_kv, T*d_h) mode-0 unfold of layer 15",
        "energy_share_definition": "energy_topk = sum(sigma_i^2, i<k) / sum(sigma_i^2); r_for_Xpct = smallest r with relative Frobenius truncation error sqrt(tail energy / total) <= X/100",
    }

    result = {
        "metadata": metadata,
        "draws": draws_out,
        "summary": _summary_block(draws_out),
    }

    with output_path.open("w") as f:
        json.dump(result, f, indent=2)

    print(json.dumps(result["summary"], indent=2))
    print(f"wrote {output_path}")


if __name__ == "__main__":
    main()
