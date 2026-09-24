from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

REPO_ROOT = Path(__file__).resolve().parents[3]

RNG = np.random.default_rng(12345)
N_BOOT = 10000
RATIOS = [1.0, 2.0, 3.0, 4.0, 5.0]
MODEL_METHODS = {"mistral": ["tucker", "cp", "tsvd", "tt"], "llama": ["tucker", "tsvd", "tt"]}
MODEL_PAIRS = {
    "mistral": [("tucker", "cp"), ("cp", "tsvd"), ("tsvd", "tt")],
    "llama": [("tucker", "tsvd"), ("tsvd", "tt")],
}
KV_RATIO_ORDER = {"mistral": ["tucker", "tsvd", "tt", "cp"], "llama": ["tucker", "tsvd", "tt"]}


def load_rows(paths):
    rows = []
    for p in paths:
        with open(p) as f:
            rows.extend(json.loads(l) for l in f)
    return rows


def bootstrap_ci_mean(values, n_boot=N_BOOT, alpha=0.05):
    values = np.asarray(values, dtype=float)
    n = len(values)
    idx = RNG.integers(0, n, size=(n_boot, n))
    boot_means = values[idx].mean(axis=1)
    lo, hi = np.percentile(boot_means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(values.mean()), float(values.std(ddof=1)), float(lo), float(hi)


def sign_test(diffs):
    n_pos = sum(1 for d in diffs if d > 0)
    n_neg = sum(1 for d in diffs if d < 0)
    n_ties = sum(1 for d in diffs if d == 0)
    n = n_pos + n_neg
    if n == 0:
        return n_pos, n_neg, n_ties, 1.0
    k = min(n_pos, n_neg)
    p = binomtest(k, n, 0.5, alternative="two-sided").pvalue
    return n_pos, n_neg, n_ties, float(p)


def ok_rows(rows, method):
    return [r for r in rows if r["method"] == method and r["status"] == "ok"]


def format_ranking_analysis(data):
    results = {}
    for model, rows in data.items():
        results[model] = {}
        for tensor_name in ("K", "V"):
            err_key = "k_error" if tensor_name == "K" else "v_error"
            for ratio in RATIOS:
                method_cells = {
                    m: {(r["layer"], r["seed"]): r for r in ok_rows(rows, m) if r["target_ratio"] == ratio}
                    for m in MODEL_METHODS[model]
                }
                for a, b in MODEL_PAIRS[model]:
                    common = sorted(set(method_cells[a]) & set(method_cells[b]))
                    diffs = [method_cells[b][k][err_key] - method_cells[a][k][err_key] for k in common]
                    wins = sum(1 for d in diffs if d > 0)
                    losses = sum(1 for d in diffs if d < 0)
                    ties = sum(1 for d in diffs if d == 0)
                    n = len(diffs)
                    _, _, _, p = sign_test(diffs)
                    results[model][f"{a}<{b}|{tensor_name}|ratio={ratio}"] = {
                        "n_cells": n, "wins": wins, "losses": losses, "ties": ties,
                        "win_rate": wins / n if n else float("nan"), "sign_test_p": p,
                    }
    return results


def dispersion_tables(data):
    out = {}
    for model, rows in data.items():
        out[model] = {}
        for method in MODEL_METHODS[model]:
            for ratio in RATIOS:
                cells = [r for r in ok_rows(rows, method) if r["target_ratio"] == ratio]
                k_mean, k_std, k_lo, k_hi = bootstrap_ci_mean([c["k_error"] for c in cells])
                v_mean, v_std, v_lo, v_hi = bootstrap_ci_mean([c["v_error"] for c in cells])
                out[model][f"{method}|{ratio}"] = {
                    "n": len(cells),
                    "k_mean": k_mean, "k_std": k_std, "k_ci_lo": k_lo, "k_ci_hi": k_hi,
                    "v_mean": v_mean, "v_std": v_std, "v_ci_lo": v_lo, "v_ci_hi": v_hi,
                }
    return out


def kv_ratio_distribution(data):
    all_ratios = []
    per_method = defaultdict(list)
    per_model = defaultdict(list)
    for model, rows in data.items():
        for method in KV_RATIO_ORDER[model]:
            for r in ok_rows(rows, method):
                if r["k_error"] <= 0:
                    continue
                ratio = r["v_error"] / r["k_error"]
                all_ratios.append(ratio)
                per_method[f"{model}:{method}"].append(ratio)
                per_model[model].append(ratio)

    def stats(vals):
        arr = np.array(vals)
        return {
            "n": len(arr), "min": float(arr.min()), "p25": float(np.percentile(arr, 25)),
            "median": float(np.median(arr)), "p75": float(np.percentile(arr, 75)),
            "max": float(arr.max()), "mean": float(arr.mean()),
        }

    return {
        "overall": stats(all_ratios),
        "by_model": {k: stats(v) for k, v in per_model.items()},
        "by_model_method": {k: stats(v) for k, v in per_method.items()},
    }


def aggregate_factor_range(disp):
    factors = {
        f"{model}:{key}": v["v_mean"] / v["k_mean"]
        for model in disp for key, v in disp[model].items()
        if float(key.split("|")[1]) >= 2.0
    }
    lo = min(factors, key=factors.get)
    hi = max(factors, key=factors.get)
    return {"n": len(factors), "min": factors[lo], "argmin": lo, "max": factors[hi], "argmax": hi}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mistral", nargs="+", required=True, help="format_comparison JSONL(s) for Mistral-7B-v0.3")
    ap.add_argument("--llama", nargs="+", required=True, help="format_comparison JSONL(s) for LLaMA-2-13B")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "format_stats")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    data = {"mistral": load_rows(args.mistral), "llama": load_rows(args.llama)}

    print("=== format ranking win rates + sign test ===")
    fr = format_ranking_analysis(data)
    (args.out_dir / "e1_format_ranking.json").write_text(json.dumps(fr, indent=2))
    for model in fr:
        print(f"-- {model} --")
        for k, v in fr[model].items():
            print(f"  {k}: n={v['n_cells']} win_rate={v['win_rate']:.3f} p={v['sign_test_p']:.2e}")

    print("\n=== dispersion ===")
    disp = dispersion_tables(data)
    (args.out_dir / "e1_dispersion.json").write_text(json.dumps(disp, indent=2))
    for model in disp:
        print(f"-- {model} --")
        for k, v in disp[model].items():
            print(f"  {k}: K {v['k_mean']:.4f}+-{v['k_std']:.4f} CI[{v['k_ci_lo']:.4f},{v['k_ci_hi']:.4f}]  "
                  f"V {v['v_mean']:.4f}+-{v['v_std']:.4f} CI[{v['v_ci_lo']:.4f},{v['v_ci_hi']:.4f}]  n={v['n']}")

    print("\n=== K/V ratio distribution ===")
    kv = kv_ratio_distribution(data)
    kv["aggregate_factor_2x_5x"] = aggregate_factor_range(disp)
    (args.out_dir / "e1_kv_ratio.json").write_text(json.dumps(kv, indent=2))
    print("overall:", kv["overall"])
    print("mean V / mean K over model-format-ratio, 2x-5x:", kv["aggregate_factor_2x_5x"])
    for k, v in kv["by_model_method"].items():
        print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
