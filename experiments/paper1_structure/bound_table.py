from __future__ import annotations

import argparse
import json
from math import sqrt

ARMS = [
    ("t4d_rL3", 0, "layer", 3),
    ("t4d_rL2", 0, "layer", 2),
    ("t4d_rh_half", 1, "head", 4),
    ("t4d_rh_quarter", 1, "head", 2),
]


def cells(rows, method, target):
    out = {}
    for r in rows:
        if r["method"] != method or abs(r["target_ratio"] - target) > 1e-9:
            continue
        out.setdefault(r["seed"], {"per": {}})
        if r["layer"] == "aggregate":
            out[r["seed"]]["agg"] = r
        else:
            out[r["seed"]]["per"][int(r["layer"])] = r
    return out


def arm_stats(rows, method, forced_mode, target):
    per_cell = []
    for seed, c in sorted(cells(rows, method, target).items()):
        agg = c["agg"]
        for side in ("k", "v"):
            tails = agg[f"tail_{side}"]
            frob = agg[f"frob_norm_{side}"]
            for g, group in enumerate(agg["groups"]):
                L = tails[g][forced_mode]
                num = sum(float(frob[str(l)]) ** 2 * c["per"][l][f"rel_err_{side}"] ** 2 for l in group)
                den = sum(float(frob[str(l)]) ** 2 for l in group)
                E = sqrt(num / den)
                delta = sum(tails[g][m] ** 2 for m in range(4) if m != forced_mode)
                per_cell.append({
                    "seed": seed, "side": side, "group": g, "L": L, "E": E,
                    "ratio": E / L, "delta": delta,
                    "upper": sqrt(1.0 + delta / L**2),
                })
    return per_cell


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jsonl", required=True)
    ap.add_argument("--target", type=float, default=2.0)
    a = ap.parse_args()
    rows = [json.loads(l) for l in open(a.jsonl)]

    print(f"source: {a.jsonl}")
    print(f"target ratio: {a.target}x   rows: {len(rows)}")
    print()
    hdr = f"{'mode':>6} {'r_k':>4} | {'K L_k':>7} {'K E_grp':>8} {'K Ratio':>8} | {'V L_k':>7} {'V E_grp':>8} {'V Ratio':>8}"
    print(hdr)
    print("-" * len(hdr))
    detail = []
    for method, fm, label, rk in ARMS:
        pc = arm_stats(rows, method, fm, a.target)
        row = [label, rk]
        for side in ("k", "v"):
            s = [c for c in pc if c["side"] == side]
            mL = sum(c["L"] for c in s) / len(s)
            mE = sum(c["E"] for c in s) / len(s)
            mR = sum(c["ratio"] for c in s) / len(s)
            row += [mL, mE, mR]
            detail.append((method, label, rk, side, s, mL, mE, mR))
        print(f"{row[0]:>6} {row[1]:>4} | {row[2]:>7.3f} {row[3]:>8.3f} {row[4]:>8.2f} | "
              f"{row[5]:>7.3f} {row[6]:>8.3f} {row[7]:>8.2f}")
    print()
    print(f"{'arm':>16} {'side':>4} {'cells':>5} {'mean-of-ratios':>15} {'ratio-of-means':>15} "
          f"{'min ratio':>10} {'max ratio':>10} {'mean delta_k':>13} {'viol':>5}")
    for method, label, rk, side, s, mL, mE, mR in detail:
        viol = sum(1 for c in s if not (1.0 - 1e-6 <= c["ratio"] <= c["upper"] + 1e-6))
        print(f"{method:>16} {side.upper():>4} {len(s):>5} {mR:>15.4f} {mE/mL:>15.4f} "
              f"{min(c['ratio'] for c in s):>10.4f} {max(c['ratio'] for c in s):>10.4f} "
              f"{sum(c['delta'] for c in s)/len(s):>13.6f} {viol:>5}")


if __name__ == "__main__":
    main()
