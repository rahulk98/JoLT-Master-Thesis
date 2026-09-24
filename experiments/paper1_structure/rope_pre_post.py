from __future__ import annotations

import argparse
import json
import warnings
from datetime import datetime, timezone
from pathlib import Path

import torch

from kv_compress.allocation import JointTuckerJLAllocator
from kv_compress.decompositions import Tucker2Partial
from kv_compress.decompositions.tucker4d import Tucker4D
from kv_compress.grouping import parse_grouping_id
from kv_compress.pipeline import evaluate_joint_allocation, normalize_layers, stack_groups
from kv_extraction.hooks import capture_single_sequence

warnings.filterwarnings("ignore", category=DeprecationWarning)

MODELS = {
    "mistral-7b-v0.3": "models/mistral-7b-v0.3",
    "llama-2-13b": "models/llama-2-13b",
}
DTYPE_BYTES = 2


def extract_layers(
    model_id: str,
    seq_len: int,
    device: str,
) -> tuple[dict, dict]:
    model_path = MODELS[model_id]
    layers = capture_single_sequence(model_path, seq_len, device)
    k_pre0 = layers[0]["k_pre_rope"]
    k_post0 = layers[0]["k_post_rope"]
    v0 = layers[0]["v"]
    print(
        f"Extracted {len(layers)} layers; "
        f"K_pre0 {tuple(k_pre0.shape)}, "
        f"K_post0 {tuple(k_post0.shape) if k_post0 is not None else 'None'}, "
        f"V0 {tuple(v0.shape)}"
    )
    meta = {
        "model": model_id,
        "model_path": model_path,
        "seq_len": seq_len,
        "n_layers": len(layers),
        "k_pre_shape": list(k_pre0.shape),
        "k_post_shape": list(k_post0.shape) if k_post0 is not None else None,
        "v_shape": list(v0.shape),
    }
    return layers, meta


def per_mode_singular_values(X: torch.Tensor) -> dict:
    spec = Tucker4D().hosvd_singular_values(X)
    return {f"mode_{m}": spec[m].detach().cpu().tolist() for m in (2, 3)}


def build_spectra(groups_pre, k_groups_pre, k_groups_post, v_groups_pre) -> dict:
    groups = [
        {
            "group_index": g,
            "layers": list(groups_pre[g]),
            "k_pre": per_mode_singular_values(k_groups_pre[g]),
            "k_post": per_mode_singular_values(k_groups_post[g]),
            "v": per_mode_singular_values(v_groups_pre[g]),
        }
        for g in range(len(groups_pre))
    ]
    group0 = {k: groups[0][k] for k in ("k_pre", "k_post", "v")}
    return {"spectra_group0": group0, "spectra_groups": groups}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=list(MODELS), default="mistral-7b-v0.3")
    ap.add_argument("--seq-len", type=int, default=1024)
    ap.add_argument("--ratios", type=float, nargs="+", default=[2.0, 3.0, 4.0, 6.0, 8.0])
    ap.add_argument(
        "--grouping",
        default="adaptive",
        help='Grouping id, e.g. "adaptive", "fixed:1", "fixed:4". Default: adaptive.',
    )
    ap.add_argument(
        "--alignment-source",
        choices=["k_only", "v_only", "joint"],
        default="k_only",
    )
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default=None)
    ap.add_argument(
        "--freeze-allocation",
        action="store_true",
        help="reuse the pre-RoPE rank and bit allocation for the post-RoPE pass",
    )
    ap.add_argument(
        "--no-residual",
        action="store_true",
        help="force bits=0 (pure low-rank, no JL residual)",
    )
    ap.add_argument(
        "--v-err-tol",
        type=float,
        default=1e-3,
        help="Sanity-check tolerance for |rel_err_v(pre) - rel_err_v(post)|.",
    )
    args = ap.parse_args()

    device = args.device
    layers, meta = extract_layers(args.model, args.seq_len, device)

    if layers[0].get("k_post_rope") is None:
        raise RuntimeError(
            "k_post_rope is None; the installed transformers version does not "
            "expose post-RoPE K via past_key_values. "
            "Cannot run RoPE pre/post comparison."
        )

    layers_pre = normalize_layers(layers, "pre_rope")
    layers_post = normalize_layers(layers, "post_rope")

    grouper = parse_grouping_id(args.grouping, alignment_source=args.alignment_source)
    groups_pre = grouper.assign(layers_pre)
    groups_post = grouper.assign(layers_post)
    if [list(g) for g in groups_pre] != [list(g) for g in groups_post]:
        if args.freeze_allocation:
            raise SystemExit("--freeze-allocation requires identical groups across passes; use --alignment-source v_only")
        print(
            "WARNING: grouping differs across pre/post passes; "
            "k_only alignment may pick different boundaries. "
            "Consider --alignment-source v_only to fix grouping."
        )
    k_groups_pre = stack_groups(layers_pre, groups_pre, "k")
    v_groups_pre = stack_groups(layers_pre, groups_pre, "v")
    k_groups_post = stack_groups(layers_post, groups_post, "k")
    v_groups_post = stack_groups(layers_post, groups_post, "v")
    print(
        f"grouping={args.grouping}  alignment={args.alignment_source}  "
        f"n_groups_pre={len(groups_pre)}  n_groups_post={len(groups_post)}  "
        f"k_pre0={tuple(k_groups_pre[0].shape)}  "
        f"k_post0={tuple(k_groups_post[0].shape)}"
    )

    spectra_payload = build_spectra(groups_pre, k_groups_pre, k_groups_post, v_groups_pre)
    spectra = spectra_payload["spectra_group0"]
    spectra_groups = spectra_payload["spectra_groups"]

    rows: list[dict] = []
    for target in args.ratios:
        frozen_allocation = None
        for k_kind, k_groups, v_groups in (
            ("pre_rope", k_groups_pre, v_groups_pre),
            ("post_rope", k_groups_post, v_groups_post),
        ):
            decomp = Tucker2Partial()
            alloc = JointTuckerJLAllocator(
                active_modes=(2, 3),
                force_bits=0 if args.no_residual else None,
            )
            row = {
                "label": f"{args.model}|{k_kind}",
                "k_kind": k_kind,
                **evaluate_joint_allocation(
                    decomp, alloc, k_groups, v_groups, target, DTYPE_BYTES,
                    frozen_allocation=frozen_allocation,
                ),
            }
            rows.append(row)
            if args.freeze_allocation and k_kind == "pre_rope":
                frozen_allocation = (row["ranks_k"], row["ranks_v"], row["bits_k"], row["bits_v"])
            rk0 = row["ranks_k"][0] if row["ranks_k"] else None
            rv0 = row["ranks_v"][0] if row["ranks_v"] else None
            bk0 = row["bits_k"][0] if row["bits_k"] else "-"
            bv0 = row["bits_v"][0] if row["bits_v"] else "-"
            print(
                f"  target={target:>4.1f}x  {k_kind:<10s}  "
                f"actual={row['achieved']:>5.2f}x  "
                f"errK={row['rel_err_k']:.4f} errV={row['rel_err_v']:.4f}  "
                f"tuckB={row['tucker_bytes']:>11d}  "
                f"residB={row['resid_bytes']:>11d}  "
                f"bk0={bk0} bv0={bv0}  "
                f"rk0={rk0} rv0={rv0}  "
                f"t={row['alloc_time_s']:.2f}s"
            )

    v_check_failures: list[dict] = []
    by_target: dict[float, dict[str, dict]] = {}
    for r in rows:
        by_target.setdefault(r["target"], {})[r["k_kind"]] = r
    for target, pair in by_target.items():
        if "pre_rope" in pair and "post_rope" in pair:
            dv = abs(pair["pre_rope"]["rel_err_v"] - pair["post_rope"]["rel_err_v"])
            if dv > args.v_err_tol:
                v_check_failures.append(
                    {"target": target, "delta_v": dv,
                     "pre": pair["pre_rope"]["rel_err_v"],
                     "post": pair["post_rope"]["rel_err_v"]}
                )

    print("\n=== summary (rel_err_k by target x k_kind) ===")
    print(f"{'target':>6} {'pre_errK':>10} {'post_errK':>10} {'gap':>8} {'gap%':>7} "
          f"{'pre_errV':>10} {'post_errV':>10}")
    for target, pair in sorted(by_target.items()):
        if "pre_rope" in pair and "post_rope" in pair:
            pre = pair["pre_rope"]
            post = pair["post_rope"]
            gap = post["rel_err_k"] - pre["rel_err_k"]
            gap_pct = 100.0 * gap / pre["rel_err_k"]
            print(f"{target:>6.1f} {pre['rel_err_k']:>10.4f} "
                  f"{post['rel_err_k']:>10.4f} {gap:>8.4f} {gap_pct:>+6.0f}% "
                  f"{pre['rel_err_v']:>10.4f} {post['rel_err_v']:>10.4f}")

    if v_check_failures:
        print(f"\nWARNING: V-error sanity check failed at "
              f"{len(v_check_failures)} ratio(s) (tol={args.v_err_tol}):")
        for f in v_check_failures:
            print(f"  target={f['target']:.1f}  "
                  f"pre={f['pre']:.6f}  post={f['post']:.6f}  "
                  f"delta={f['delta_v']:.6f}")
    else:
        print(f"\nV-error sanity check passed (tol={args.v_err_tol}) on all ratios.")

    if args.out is None:
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        out_path = Path("outputs") / f"rope_pre_post_{args.model}_{ts}.json"
    else:
        out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "schema_version": 1,
        "script": "compare_rope_pre_post.py",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "device": str(device),
        "torch_version": torch.__version__,
        "cuda_device_name": (
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        ),
        "args": vars(args),
        "model_meta": meta,
        "grouping": {
            "id": args.grouping,
            "alignment_source": args.alignment_source,
            "n_groups_pre": len(groups_pre),
            "n_groups_post": len(groups_post),
            "group_indices_pre": [list(g) for g in groups_pre],
            "group_indices_post": [list(g) for g in groups_post],
            "k_pre0_group_shape": list(k_groups_pre[0].shape),
            "k_post0_group_shape": list(k_groups_post[0].shape),
        },
        "targets": list(args.ratios),
        "dtype_bytes": DTYPE_BYTES,
        "rows": rows,
        "spectra_group0": spectra,
        "spectra_groups": spectra_groups,
        "v_err_sanity": {
            "tolerance": args.v_err_tol,
            "failures": v_check_failures,
            "passed": len(v_check_failures) == 0,
        },
    }
    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"\nResults written to {out_path}")


if __name__ == "__main__":
    main()
