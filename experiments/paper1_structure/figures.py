from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[2]

plt.rcParams.update({
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.labelsize": 9,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "figure.dpi": 150,
    "pdf.fonttype": 42,
})

COLORS = {
    "tucker": "#1b6ca8",
    "cp": "#e07b39",
    "tsvd": "#4e9d5c",
    "tt": "#a4478c",
    "k_pre": "#1b6ca8",
    "k_post": "#c0392b",
    "v": "#4e9d5c",
}


def fig_spectral_decay(mistral_json: Path, llama_json: Path, figdir: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.6))
    for col, (name, path) in enumerate([("Mistral-7B-v0.3 (GQA)", mistral_json),
                                        ("LLaMA-2-13B (MHA)", llama_json)]):
        d = json.load(open(path))
        sg = d["spectra_group0"]
        print(f"{name}: group 0 layers {d['grouping']['group_indices_pre'][0]}")
        for row, (mode_key, mode_label, xlabel) in enumerate([
            ("mode_2", "token mode (T=1024)", "singular value index (token mode)"),
            ("mode_3", "feature mode (d_h=128)", "singular value index (feature mode)"),
        ]):
            ax = axes[row, col]
            for tensor_key, label, style in [
                ("k_pre", "K pre-RoPE", dict(color=COLORS["k_pre"], linestyle="-")),
                ("k_post", "K post-RoPE", dict(color=COLORS["k_post"], linestyle="--")),
                ("v", "V", dict(color=COLORS["v"], linestyle="-")),
            ]:
                sigmas = np.array(sg[tensor_key][mode_key])
                sigmas_norm = sigmas / sigmas[0]
                ax.semilogy(np.arange(1, len(sigmas) + 1), sigmas_norm, label=label, linewidth=1.3, **style)
            ax.set_title(f"{name}\n{mode_label}" if row == 0 else mode_label, fontsize=8.5)
            ax.grid(True, which="both", alpha=0.25, linewidth=0.5)
            ax.set_xlim(1, 1024 if mode_key == "mode_2" else 128)
            ax.set_xlabel(xlabel, fontsize=8.5)
            if col == 0:
                ax.set_ylabel("$\\sigma_i / \\sigma_1$")
            if row == 0 and col == 1:
                ax.legend(loc="upper right", framealpha=0.9)
    fig.tight_layout()
    fig.savefig(figdir / "spectral_decay_group0.pdf")
    plt.close(fig)
    print("wrote", figdir / "spectral_decay_group0.pdf")


def fig_format_pareto(dispersion_json: Path, figdir: Path) -> None:
    disp = json.load(open(dispersion_json))

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.0), sharex=True)
    methods_by_model = {
        "mistral": ["tucker", "cp", "tsvd", "tt"],
        "llama": ["tucker", "tsvd", "tt"],
    }
    labels = {"tucker": "Tucker", "cp": "CP", "tsvd": "t-SVD", "tt": "TT"}
    model_titles = {"mistral": "Mistral-7B-v0.3 (GQA)", "llama": "LLaMA-2-13B (MHA)"}

    for col, model in enumerate(["mistral", "llama"]):
        for row, tensor in enumerate(["k", "v"]):
            ax = axes[row, col]
            for method in methods_by_model[model]:
                ratios, means = [], []
                for ratio in [1.0, 2.0, 3.0, 4.0, 5.0]:
                    key = f"{method}|{ratio}"
                    if key not in disp[model]:
                        continue
                    ratios.append(ratio)
                    means.append(disp[model][key][f"{tensor}_mean"])
                ax.plot(np.array(ratios), np.array(means), marker="o", markersize=3, linewidth=1.4,
                        color=COLORS[method], label=labels[method])
            ax.set_title(f"{model_titles[model]}: {tensor.upper()} error" if row == 0 else f"{tensor.upper()} error",
                         fontsize=8.5)
            ax.grid(True, alpha=0.25, linewidth=0.5)
            if row == 1:
                ax.set_xlabel("compression ratio (x)")
            if col == 0:
                ax.set_ylabel("relative Frobenius error")
            if row == 0 and col == 0:
                ax.legend(loc="upper left", framealpha=0.9)
    fig.tight_layout()
    fig.savefig(figdir / "format_pareto_ci.pdf")
    plt.close(fig)
    print("wrote", figdir / "format_pareto_ci.pdf")


def energy_share(sigmas, k=8):
    sq = np.array(sigmas, dtype=float) ** 2
    return float(sq[:k].sum() / sq.sum())


def group_shares(path: Path, key: str, mode_key: str) -> np.ndarray:
    return np.array([100 * energy_share(g[key][mode_key]) for g in json.load(open(path))["spectra_groups"]])


def fig_rope_energy_share_single(path: Path, figdir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))
    for mode_key, mode_label, ax in [("mode_2", "token mode (T=1024)", axes[0]),
                                     ("mode_3", "feature mode (d_h=128)", axes[1])]:
        for xi, (key, color) in enumerate([("k_pre", COLORS["k_pre"]), ("k_post", COLORS["k_post"])]):
            v = group_shares(path, key, mode_key)
            m = v.mean()
            ax.bar(xi, m, 0.5, yerr=[[m - v.min()], [v.max() - m]], capsize=4, color=color,
                   error_kw=dict(linewidth=0.8))
            ax.text(xi + 0.3, m, f"{m:.1f}", ha="left", va="bottom", fontsize=7.5)
            print(f"top-8 share {mode_key} {key}: mean {m:.1f} min {v.min():.1f} max {v.max():.1f} groups {len(v)}")
        ax.set_xticks([0, 1])
        ax.set_xticklabels(["pre-RoPE K", "post-RoPE K"])
        ax.set_xlim(-0.46, 1.9)
        ax.set_ylim(0, 110)
        ax.set_title(mode_label, fontsize=9)
        ax.grid(True, axis="y", alpha=0.25, linewidth=0.5)
        if ax is axes[0]:
            ax.set_ylabel("top-8 singular value energy share (%)")
    fig.tight_layout()
    fig.savefig(figdir / "rope_energy_share.pdf")
    plt.close(fig)
    print("wrote", figdir / "rope_energy_share.pdf")


def fig_rope_energy_share(mistral_json: Path, llama_json: Path, figdir: Path) -> None:
    models = [("Mistral\n(GQA)", mistral_json), ("LLaMA\n(MHA)", llama_json)]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))
    mode_specs = [("mode_2", "token mode (T=1024)", axes[0]), ("mode_3", "feature mode (d_h=128)", axes[1])]
    bar_width = 0.35
    for mode_key, mode_label, ax in mode_specs:
        x = np.arange(len(models))
        for offset, key, label, color in [(-bar_width / 2, "k_pre", "pre-RoPE K", COLORS["k_pre"]),
                                          (bar_width / 2, "k_post", "post-RoPE K", COLORS["k_post"])]:
            vals = [group_shares(path, key, mode_key) for _, path in models]
            means = [v.mean() for v in vals]
            err = [[v.mean() - v.min() for v in vals], [v.max() - v.mean() for v in vals]]
            ax.bar(x + offset, means, bar_width, yerr=err, capsize=3, label=label, color=color,
                   error_kw=dict(linewidth=0.8))
            for xi, m, v in zip(x, means, vals):
                ax.text(xi + offset, v.max() + 2.0, f"{m:.1f}", ha="center", fontsize=7.5)
            for (name, _), m, v in zip(models, means, vals):
                print(f"top-8 share {mode_key} {key} {name.split()[0]}: mean {m:.1f} min {v.min():.1f} "
                      f"max {v.max():.1f} groups {len(v)}")
        ax.set_xticks(x)
        ax.set_xticklabels([m[0] for m in models])
        ax.set_ylim(0, 110)
        ax.set_title(mode_label, fontsize=9)
        ax.grid(True, axis="y", alpha=0.25, linewidth=0.5)
        if ax is axes[0]:
            ax.set_ylabel("top-8 singular value energy share (%)")
            ax.legend(loc="lower left", framealpha=0.9, fontsize=7)
    fig.tight_layout()
    fig.savefig(figdir / "rope_energy_share.pdf")
    plt.close(fig)
    print("wrote", figdir / "rope_energy_share.pdf")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spectral-decay", nargs=2, type=Path, metavar=("MISTRAL_JSON", "LLAMA_JSON"),
                    help="rope_pre_post.py outputs with --alignment-source v_only (adaptive grouping)")
    ap.add_argument("--format-pareto", type=Path, metavar="DISPERSION_JSON",
                    help="e1_dispersion.json from analysis/format_stats.py")
    ap.add_argument("--rope-energy", nargs="+", type=Path, metavar="JSON",
                    help="rope_pre_post.py outputs with --grouping fixed:4 --freeze-allocation --no-residual; "
                         "one file draws that model alone (the paper figure, Mistral), two files draw Mistral and LLaMA")
    ap.add_argument("--out-dir", type=Path, default=REPO_ROOT / "outputs" / "figures")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    if args.spectral_decay:
        fig_spectral_decay(*args.spectral_decay, args.out_dir)
    if args.format_pareto:
        fig_format_pareto(args.format_pareto, args.out_dir)
    if args.rope_energy:
        if len(args.rope_energy) == 1:
            fig_rope_energy_share_single(args.rope_energy[0], args.out_dir)
        elif len(args.rope_energy) == 2:
            fig_rope_energy_share(*args.rope_energy, args.out_dir)
        else:
            ap.error("--rope-energy takes one or two JSON files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
