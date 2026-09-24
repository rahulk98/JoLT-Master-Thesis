from __future__ import annotations

import argparse
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path

import torch

from experiments.paper1_structure.layer_axis_spectrum import load_validation_chunks, spectral_stats
from kv_extraction.capture import capture_prefill_kv
from kv_extraction.models import DTYPE_MAP

REPO_ROOT = Path(__file__).resolve().parents[2]

MODES = ("heads", "tokens", "features")
TENSORS = (("K_pre_rope", 0), ("V", 1))
HEAD_RANK_RTOL = 1e-5


def tail_last(sigma: list[float]) -> float:
    total = sum(s * s for s in sigma)
    return (sigma[-1] ** 2 / total) ** 0.5


def mode_rows(x: torch.Tensor, base: dict) -> list[dict]:
    rows = []
    for m, mode in enumerate(MODES):
        unf = x.movedim(m, 0).reshape(x.shape[m], -1)
        sigma = torch.linalg.svdvals(unf)
        st = spectral_stats(sigma)
        rows.append({
            **base, "type": "spectral_mode", "mode": mode, "mode_index": m,
            "unfold_shape": list(unf.shape), "n_singular_values": len(st["sigma"]),
            "sigma_1": st["sigma_1"], "sigma_min": st["sigma_min"], "dynamic_range": st["ratio_1_min"],
            "r_for_10pct": st["r_for_10pct"], "r_for_20pct": st["r_for_20pct"],
            "tail_last": tail_last(st["sigma"]), "sigma": st["sigma"],
        })
    return rows


def head_rank_row(x: torch.Tensor, base: dict) -> dict:
    ranks = []
    for h in range(x.shape[0]):
        s = torch.linalg.svdvals(x[h])
        ranks.append(int((s > s[0] * HEAD_RANK_RTOL).sum()))
    return {**base, "type": "per_head_rank", "rtol": HEAD_RANK_RTOL, "max_rank": min(x.shape[1], x.shape[2]),
            "ranks": ranks}


def summarize(rows: list[dict], layer: int) -> None:
    sel = [r for r in rows if r.get("type") == "spectral_mode" and r["layer"] == layer]
    n_draws = len({r["draw_index"] for r in sel})
    print(f"layer {layer}, {n_draws} draws: median over draws, (min - max) where a range is shown")
    print(f"{'tensor':>10} {'mode':>9} {'dyn. range median (min - max)':>34} {'r10':>5} {'r20':>5} "
          f"{'L_k(n_k-1) min - max':>24}")
    for tensor, _ in TENSORS:
        for mode in MODES:
            cell = [r for r in sel if r["tensor"] == tensor and r["mode"] == mode]
            if not cell:
                continue
            dr = [r["dynamic_range"] for r in cell]
            tl = [r.get("tail_last", tail_last(r["sigma"])) for r in cell]
            n_k = cell[0]["n_singular_values"]
            print(f"{tensor:>10} {mode:>9} {statistics.median(dr):>12.4g} ({min(dr):.4g} - {max(dr):.4g})"
                  f" {statistics.median(r['r_for_10pct'] for r in cell):>5}"
                  f" {statistics.median(r['r_for_20pct'] for r in cell):>5}"
                  f" {min(tl):>11.3g} - {max(tl):.3g}   /{n_k}")
    ranks = [r for r in rows if r.get("type") == "per_head_rank"]
    if ranks:
        full = sum(1 for r in ranks for q in r["ranks"] if q == r["max_rank"])
        total = sum(len(r["ranks"]) for r in ranks)
        short = sorted({(r["layer"], r["tensor"], min(r["ranks"])) for r in ranks if min(r["ranks"]) < r["max_rank"]})
        print(f"per-head slices at full numerical rank (rtol {HEAD_RANK_RTOL:g}): {full}/{total}; below full: {short}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="local model directory")
    ap.add_argument("--n-draws", type=int, default=5)
    ap.add_argument("--T", type=int, default=1024)
    ap.add_argument("--dtype", choices=["bf16", "fp16", "fp32"], default="fp32")
    ap.add_argument("--layers", type=int, nargs="+", default=None, help="default: all layers")
    ap.add_argument("--table-layer", type=int, default=15)
    ap.add_argument("--output", type=Path, default=None)
    ap.add_argument("--from-jsonl", type=Path, default=None, help="summarize an existing output instead of extracting")
    args = ap.parse_args()

    if args.from_jsonl is not None:
        rows = [json.loads(l) for l in args.from_jsonl.open()]
        summarize(rows, args.table_layer)
        return 0
    if args.model is None:
        raise SystemExit("--model is required unless --from-jsonl is given")

    model_name = Path(str(args.model).rstrip("/")).name
    if args.output is None:
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        args.output = REPO_ROOT / "outputs" / f"spectral_permode_{model_name}_{ts}.jsonl"
    if args.output.exists():
        raise FileExistsError(f"output already exists: {args.output}")
    args.output.parent.mkdir(parents=True, exist_ok=True)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=DTYPE_MAP[args.dtype], device_map=device)
    model.eval()

    rows = []
    with args.output.open("w") as out:
        for draw_index, ids in load_validation_chunks(tokenizer, args.T, args.n_draws):
            kv = capture_prefill_kv(model, ids.unsqueeze(0))
            layers = args.layers if args.layers is not None else sorted(kv[0])
            for layer in layers:
                for tensor, idx in TENSORS:
                    x = kv[idx][layer].to(torch.float32).cpu()
                    n_h, T, d_h = x.shape
                    base = {"model": model_name, "device": device, "draw_index": draw_index,
                            "chunk_source": "wikitext2_validation_nonoverlap", "chunk_index": draw_index,
                            "layer": layer, "n_h": n_h, "T": T, "d_h": d_h, "dtype_for_svd": "float32",
                            "tensor": tensor}
                    new = mode_rows(x, base) + [head_rank_row(x, base)]
                    for r in new:
                        out.write(json.dumps(r) + "\n")
                    rows.extend(new)
            out.flush()
            print(f"draw {draw_index} done", flush=True)
    summarize(rows, args.table_layer)
    print(f"written: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
