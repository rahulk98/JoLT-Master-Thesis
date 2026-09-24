from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from math import prod
from pathlib import Path

import torch

from experiments.paper1_structure.certificate.kv_data import ROOT as DEFAULT_DATA_DIR
from experiments.paper1_structure.certificate.kv_data import load, mode_sigmas

REPO_ROOT = Path(__file__).resolve().parents[3]

RATIOS = (2.0, 3.0, 4.0, 5.0)


def gamma_head(sigs, n, B):
    n0, n1, n2 = n
    cum1 = torch.cat([torch.zeros(1, dtype=torch.float64), (sigs[1] ** 2).cumsum(0)])
    cum2 = torch.cat([torch.zeros(1, dtype=torch.float64), (sigs[2] ** 2).cumsum(0)])
    best = 0.0
    npts = 0
    for s in range(1, n0):
        for r2 in range(1, n2 + 1):
            A = s * r2 + n1
            C0 = n0 * s + n2 * r2
            hi = (B - C0) // A
            lo = (B - C0 - n0) / (A + r2)
            r1lo = max(1, int(lo) + 1)
            r1hi = min(n1, int(hi))
            if r1hi < r1lo:
                continue
            r1 = torch.arange(r1lo, r1hi + 1, dtype=torch.float64)
            npts += r1.numel()
            Sr = s * r1 * r2 + n0 * s + n1 * r1 + n2 * r2
            slack = B - Sr
            delta_k = r1 * r2 + n0
            pt = torch.ceil((delta_k - slack) / (n1 + (s + 1) * r2)).long()
            r1i = r1.long()
            ok_t = pt < r1i
            ct = torch.full_like(r1, float("inf"))
            if ok_t.any():
                a, b = r1i[ok_t], pt[ok_t]
                ct[ok_t] = cum1[a] - cum1[a - b]
            pf = torch.ceil((delta_k - slack) / (n2 + (s + 1) * r1)).long()
            cf = torch.full_like(r1, float("inf"))
            ok_f = pf < r2
            if ok_f.any():
                b = pf[ok_f]
                cf[ok_f] = cum2[r2] - cum2[r2 - b]
            assert int(pt.min()) >= 1 and int(pf.min()) >= 1, "p_min must be >= 1 on the k-tight set"
            c = torch.minimum(ct, cf)
            mx = float(c.max())
            if mx > best:
                best = mx
    return best, npts


def gamma_layer(sigs, n, B):
    n0, n1, n2, n3 = n
    cum1 = torch.cat([torch.zeros(1, dtype=torch.float64), (sigs[1] ** 2).cumsum(0)])
    cum2 = torch.cat([torch.zeros(1, dtype=torch.float64), (sigs[2] ** 2).cumsum(0)])
    cum3 = torch.cat([torch.zeros(1, dtype=torch.float64), (sigs[3] ** 2).cumsum(0)])
    best = 0.0
    npts = 0
    for r0 in range(1, n0):
        for r1 in range(1, n1 + 1):
            for r3 in range(1, n3 + 1):
                A = r0 * r1 * r3 + n2
                C0 = n0 * r0 + n1 * r1 + n3 * r3
                hi = (B - C0) // A
                lo = (B - C0 - n0) / (A + r1 * r3)
                r2lo = max(1, int(lo) + 1)
                r2hi = min(n2, int(hi))
                if r2hi < r2lo:
                    continue
                r2 = torch.arange(r2lo, r2hi + 1, dtype=torch.float64)
                npts += r2.numel()
                Sr = A * r2 + C0
                slack = B - Sr
                delta_0 = r1 * r2 * r3 + n0
                r2i = r2.long()

                p1 = torch.ceil((delta_0 - slack) / (n1 + (r0 + 1) * r2 * r3)).long()
                p2 = torch.ceil((delta_0 - slack) / (n2 + (r0 + 1) * r1 * r3)).long()
                p3 = torch.ceil((delta_0 - slack) / (n3 + (r0 + 1) * r1 * r2)).long()
                assert int(p1.min()) >= 1 and int(p2.min()) >= 1 and int(p3.min()) >= 1, \
                    "p_min must be >= 1 on the k-tight set"

                c1 = torch.full_like(r2, float("inf"))
                ok1 = p1 < r1
                if ok1.any():
                    idx = r1 - p1[ok1]
                    c1[ok1] = cum1[r1] - cum1[idx]

                c2 = torch.full_like(r2, float("inf"))
                ok2 = p2 < r2i
                if ok2.any():
                    a, b = r2i[ok2], p2[ok2]
                    c2[ok2] = cum2[a] - cum2[a - b]

                c3 = torch.full_like(r2, float("inf"))
                ok3 = p3 < r3
                if ok3.any():
                    idx = r3 - p3[ok3]
                    c3[ok3] = cum3[r3] - cum3[idx]

                c = torch.minimum(torch.minimum(c1, c2), c3)
                mx = float(c.max())
                if mx > best:
                    best = mx
    return best, npts


def make_groups(layers_present: list[int], requested: list[int], group_size: int) -> list[list[int]]:
    layers = [l for l in requested if l in layers_present] if requested else sorted(layers_present)
    n_full = len(layers) - (len(layers) % group_size)
    if n_full < len(layers):
        print(f"NOTE: dropping {len(layers) - n_full} trailing layer(s) not filling a group of {group_size}: "
              f"{layers[n_full:]}")
    groups = [layers[i:i + group_size] for i in range(0, n_full, group_size)]
    non_adjacent = [g for g in groups if g[-1] - g[0] != len(g) - 1]
    if non_adjacent:
        print(f"WARNING: {len(non_adjacent)} group(s) are non-adjacent (explicit --layers list given): "
              f"{non_adjacent}")
    return groups


class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)

    def flush(self):
        for st in self.streams:
            st.flush()


def summarize(rows: list[dict], label: str, cell_key: str) -> None:
    N = len(rows)
    print(f"cells: {N}   feasible-set points scanned per cell: "
          f"min {min(r['npts'] for r in rows)}, max {max(r['npts'] for r in rows)}")
    print(f"uniform hypothesis {label} holds: {sum(r['ok'] for r in rows)}/{N}")
    m = torch.tensor([r["marg"] for r in rows])
    print(f"margin sigma^2 / Gamma: min {m.min():.2f}  median {m.median():.2f}  max {m.max():.2f}")
    print()
    print(f"{'ratio':>6} {'cells':>6} {'min sigma^2':>12} {'max Gamma':>11} "
          f"{'min margin':>11} {'median margin':>14} {'holds':>7}")
    for C in RATIOS:
        sub = [r for r in rows if r["C"] == C]
        if not sub:
            continue
        mm = torch.tensor([r["marg"] for r in sub])
        print(f"{C:>5.0f}x {len(sub):>6} {min(r['ben'] for r in sub):>12.4f} "
              f"{max(r['gam'] for r in sub):>11.5f} {mm.min():>11.2f} {mm.median():>14.2f} "
              f"{sum(r['ok'] for r in sub)}/{len(sub):<5}")
    print()
    for side in ("k", "v"):
        sub = [r for r in rows if r["side"] == side]
        if not sub:
            continue
        mm = torch.tensor([r["marg"] for r in sub])
        print(f"  {side.upper()}: min margin {mm.min():.2f}  median {mm.median():.2f}  "
              f"max Gamma {max(r['gam'] for r in sub):.5f}")


def run_head(args, data_root: Path) -> list[dict]:
    print("=" * 94)
    print("C1 (uniform, slack-exact)  Gamma_k(B) over the k-tight feasible set, head mode, "
          f"{args.model_name}")
    print("              hypothesis: sigma_{1,n_h}^2 > Gamma_1(B)")
    print("=" * 94)
    rows = []
    for sample in range(args.samples):
        loaded = load(1024, sample, root=data_root)
        layers = [l for l in args.layers if l in loaded] if args.layers else sorted(loaded)
        for lyr in layers:
            sl = loaded[lyr]
            for side in ("k", "v"):
                X = sl[side]
                n = tuple(X.shape)
                sigs = mode_sigmas(X)
                ben = float(sigs[0][n[0] - 1] ** 2)
                for C in RATIOS:
                    B = int(prod(n) / C)
                    g, npts = gamma_head(sigs, n, B)
                    rows.append(dict(sample=sample, layer=lyr, side=side, C=C,
                                     ben=ben, gam=g, npts=npts,
                                     ok=ben > g, marg=ben / g if g > 0 else float("inf")))
    summarize(rows, "sigma_{1,n_h}^2 > Gamma_1(B)", "layer")
    return rows


def run_layer(args, data_root: Path) -> list[dict]:
    print("=" * 94)
    print("C1 (uniform, slack-exact)  Gamma_k(B) over the k-tight feasible set, layer mode, "
          f"{args.model_name}  (group_size={args.group_size})")
    print("              hypothesis: sigma_{0,L_g}^2 > Gamma_0(B)")
    print("=" * 94)
    rows = []
    for sample in range(args.samples):
        loaded = load(1024, sample, root=data_root)
        groups = make_groups(sorted(loaded), args.layers, args.group_size)
        for g_idx, group in enumerate(groups):
            for side in ("k", "v"):
                X = torch.stack([loaded[l][side] for l in group], dim=0)
                n = tuple(X.shape)
                sigs = mode_sigmas(X)
                ben = float(sigs[0][n[0] - 1] ** 2)
                for C in RATIOS:
                    B = int(prod(n) / C)
                    g, npts = gamma_layer(sigs, n, B)
                    rows.append(dict(sample=sample, group=group, side=side, C=C,
                                     ben=ben, gam=g, npts=npts,
                                     ok=ben > g, marg=ben / g if g > 0 else float("inf")))
                    print(f"  sample {sample} group {group} side {side} C={C:.0f}x done "
                          f"(npts={npts}, ok={ben > g})", flush=True)
    summarize(rows, "sigma_{0,L_g}^2 > Gamma_0(B)", "group")
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    ap.add_argument("--layers", type=int, nargs="+", default=[3, 9, 15, 21, 27])
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--mode", choices=["head", "layer"], default="head")
    ap.add_argument("--group-size", type=int, default=4)
    ap.add_argument("--model-name", default="mistral-7b-v0.3")
    ap.add_argument("--output", type=Path, default=None)
    args = ap.parse_args()

    if args.output is None:
        today = date.today().strftime("%Y%m%d")
        args.output = REPO_ROOT / "outputs" / f"check_pinning_uniform_{args.model_name}_{args.mode}_{today}.txt"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    jsonl_path = args.output.with_suffix(".jsonl")

    with args.output.open("w") as txt_f:
        tee = Tee(sys.stdout, txt_f)
        old_stdout = sys.stdout
        sys.stdout = tee
        try:
            print(f"model={args.model_name} mode={args.mode} data_dir={args.data_dir} "
                  f"date={date.today().isoformat()}")
            if args.mode == "head":
                rows = run_head(args, args.data_dir)
            else:
                rows = run_layer(args, args.data_dir)
        finally:
            sys.stdout = old_stdout

    with jsonl_path.open("w") as jf:
        jf.write(json.dumps({
            "header": True, "model": args.model_name, "mode": args.mode,
            "data_dir": str(args.data_dir), "date": date.today().isoformat(),
        }) + "\n")
        for r in rows:
            row = dict(r)
            row["layer_or_group"] = row.pop("layer") if "layer" in row else row.pop("group")
            jf.write(json.dumps(row) + "\n")

    print(f"\nwritten: {args.output}\nwritten: {jsonl_path}")


if __name__ == "__main__":
    main()
