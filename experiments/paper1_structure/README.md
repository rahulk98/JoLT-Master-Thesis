# Paper 1: Tensor Decomposition of Transformer Key-Value Caches: Spectral Structure and Format Comparison

arXiv: https://arxiv.org/abs/2609.28029

Measures the singular-value spectra of each mode of the KV cache tensor on Mistral-7B-v0.3 and LLaMA-2-13B, and compares Tucker, CP, TT and t-SVD at matched storage. Also covers 2D unfoldings against Tucker, the head and layer rank pinning (with a spectral certificate), the key/value asymmetry, and the effect of RoPE on key compression.

See the root README for install, model download and general GPU notes. All commands below have the form `python -m experiments.paper1_structure.<module>` and use sequence length 1024.

## Command to table and figure map

| Module | Paper item |
|---|---|
| `spectral_modes` | Table 1 (per-mode spectra, Mistral layer 15) |
| `layer_axis_spectrum` | Four-mode spectra statement in the abstract (layer and head axes) |
| `format_comparison` | Table 2 (formats, Mistral), Table 3 (formats, LLaMA-2) |
| `analysis.format_stats` | Section 4 per-layer and per-seed ordering, Section 6.1 value/key error ratio, input to Figure 2 |
| `figures --format-pareto` | Figure 2 (format error against ratio) |
| `tucker_free_ranks` | Section 4 statement on the ranks chosen by the free three-mode allocator |
| `hooi_vs_sthosvd` | Section 2.3 statement that HOOI does not change the ST-HOSVD error |
| `perhead_vs_tucker` | Table 4 (Tucker against per-head SVD) |
| `tucker_vs_2d` | Table 5 (K/V split: Palu, xKV, Tucker-3D, Tucker-4D) |
| `mode_rank_ablation` | Table 6 (head and layer rank ablation) |
| `bound_table` | Table 7 (tail-energy bound against measured group error) |
| `certificate.*` | Section 5.4 numerical verification of the pinning certificate |
| `weight_spectra` | Section 6.1 statement on the W_K and W_V spectra |
| `rope_pre_post` | Table 8 (RoPE penalty), Section 7 frozen-allocation control, inputs to Figures 1 and 3 |
| `figures --spectral-decay` | Figure 1 (normalized token-mode and feature-mode spectra) |
| `figures --rope-energy` | Figure 3 (top-8 energy share before and after RoPE) |

## Order of stages

Most experiments are independent. These chains must run in order:

1. `format_comparison` on both models, then `analysis.format_stats`, then `figures --format-pareto`.
2. `rope_pre_post` on both models, then `figures --spectral-decay` or `figures --rope-energy`.
3. `mode_rank_ablation` on Mistral, then `bound_table`.
4. `certificate.extract_layer_slices` or `certificate.dump_inputs`, then `certificate.check_pinning`.

## Per-mode spectra (Table 1)

```bash
python -m experiments.paper1_structure.spectral_modes --model models/mistral-7b-v0.3
python -m experiments.paper1_structure.spectral_modes --from-jsonl outputs/spectral_permode_mistral-7b-v0.3_<timestamp>.jsonl
```

Output: `outputs/spectral_permode_<model>_<timestamp>.jsonl`.

## Layer-axis and head-axis spectra (abstract)

`--grouping` selects adaptive groups or fixed groups (`fixed:4`). Run on both models.

```bash
python -m experiments.paper1_structure.layer_axis_spectrum --model models/mistral-7b-v0.3
python -m experiments.paper1_structure.layer_axis_spectrum --model models/mistral-7b-v0.3 --grouping fixed:4
python -m experiments.paper1_structure.layer_axis_spectrum --model models/llama-2-13b
python -m experiments.paper1_structure.layer_axis_spectrum --model models/llama-2-13b --grouping fixed:4
```

Output: `outputs/layer_axis_spectrum_<model>_<timestamp>Z.json`.

## Format comparison (Tables 2 and 3, Figure 2)

Fits Tucker, CP, TT and t-SVD to the pre-RoPE keys and values of every layer at ratios 1 to 5, seeds 0 1 2. CP is omitted on LLaMA-2 because the matched-storage CP rank does not fit in A100 memory.

```bash
python -m experiments.paper1_structure.format_comparison \
  --model models/mistral-7b-v0.3 --output outputs/formats_mistral.jsonl
python -m experiments.paper1_structure.format_comparison \
  --model models/llama-2-13b --methods tucker tsvd tt --output outputs/formats_llama.jsonl
python -m experiments.paper1_structure.analysis.format_stats \
  --mistral outputs/formats_mistral.jsonl --llama outputs/formats_llama.jsonl
python -m experiments.paper1_structure.figures \
  --format-pareto outputs/format_stats/e1_dispersion.json
```

Output: `outputs/figures/format_pareto_ci.pdf`.

## Free three-mode Tucker ranks (Section 4)

Refits the Tucker column of Table 2 on the same fp16 caches, both with the format sweep's rank rule and with the Lagrangian allocator free to choose all three ranks, at the same per-tensor budget. Ratios 2 to 5, seeds 0 1 2, every layer, Mistral only.

```bash
python -m experiments.paper1_structure.tucker_free_ranks \
  --model models/mistral-7b-v0.3 --device cuda:0 --output outputs/tucker_free_ranks_mistral.jsonl
```

## HOOI against ST-HOSVD (Section 2.3)

```bash
python -m experiments.paper1_structure.hooi_vs_sthosvd \
  --model models/mistral-7b-v0.3 --output outputs/hooi_vs_sthosvd_mistral.jsonl
```

## Tucker against per-head SVD (Table 4)

Ratios 2, 3 and 4, context 1024, seeds 0 1 2, 50 reconstruction chunks per seed from a 150-chunk mixed WikiText-2/C4 pool.

```bash
python -m experiments.paper1_structure.perhead_vs_tucker \
  --model models/mistral-7b-v0.3 --output outputs/perhead_vs_tucker_mistral.jsonl
```

## K/V split: 2D unfoldings against Tucker (Table 5)

Fixed groups of four layers, ratios 2, 3 and 4, seeds 0 1 2, on both models.

```bash
python -m experiments.paper1_structure.tucker_vs_2d \
  --model models/mistral-7b-v0.3 --tucker4d-grouping fixed:4 --ratios 2 3 4 \
  --output outputs/tucker_vs_2d_mistral.jsonl
python -m experiments.paper1_structure.tucker_vs_2d \
  --model models/llama-2-13b --tucker4d-grouping fixed:4 --ratios 2 3 4 \
  --output outputs/tucker_vs_2d_llama.jsonl
```

## Head and layer rank ablation (Tables 6 and 7)

Fixed groups of four layers, allocator free (`t4d_free`) or with one small rank forced (`t4d_rL3`, `t4d_rL2`, `t4d_rh_half`, `t4d_rh_quarter`), ratios 2, 3 and 4, seeds 0 1 2.

```bash
python -m experiments.paper1_structure.mode_rank_ablation --model models/mistral-7b-v0.3
python -m experiments.paper1_structure.mode_rank_ablation --model models/llama-2-13b
```

Output: `outputs/s4_mode_rank_ablation_<model>_<timestamp>.jsonl`.

```bash
python -m experiments.paper1_structure.bound_table \
  --jsonl outputs/s4_mode_rank_ablation_mistral-7b-v0.3_<timestamp>.jsonl --target 2.0
```

## Pinning certificate (Section 5.4)

`check_pinning` needs slices on disk first. Mistral head mode (160 configurations: four draws, layers 3 9 15 21 27, keys and values, four ratios), written by `extract_layer_slices` to `outputs/certificate_slices/`.

```bash
python -m experiments.paper1_structure.certificate.extract_layer_slices \
  --model models/mistral-7b-v0.3 --device cuda:0
python -m experiments.paper1_structure.certificate.check_pinning --mode head
```

LLaMA-2 head mode and the grouped-layer mode on both models use four-sequence dumps from `dump_inputs`, written to `outputs/theory_inputs/<model>/seq1024/`.

```bash
python -m experiments.paper1_structure.certificate.dump_inputs --model models/llama-2-13b --n-seqs 4
python -m experiments.paper1_structure.certificate.dump_inputs --model models/mistral-7b-v0.3 --n-seqs 4
python -m experiments.paper1_structure.certificate.check_pinning --mode head \
  --data-dir outputs/theory_inputs/llama-2-13b --layers 3 9 15 21 27 33 39 --model-name llama-2-13b
python -m experiments.paper1_structure.certificate.check_pinning --mode layer --group-size 4 \
  --data-dir outputs/theory_inputs/mistral-7b-v0.3 --layers $(seq 0 31) --model-name mistral-7b-v0.3
python -m experiments.paper1_structure.certificate.check_pinning --mode layer --group-size 4 \
  --data-dir outputs/theory_inputs/llama-2-13b --layers $(seq 0 39) --model-name llama-2-13b
```

Output: `outputs/check_pinning_uniform_<model>_<mode>_<date>.txt` with a `.jsonl` next to it.

## Projection weight spectra (Section 6.1)

Reads the k_proj, v_proj and q_proj weight spectra of every layer from the safetensors shards without running the model. Run on both models.

```bash
python -m experiments.paper1_structure.weight_spectra models/mistral-7b-v0.3
python -m experiments.paper1_structure.weight_spectra models/llama-2-13b
```

Output: `outputs/wkv_weight_spectra_<model>_<timestamp>Z.json`.

## RoPE and key compression (Table 8, Figures 1 and 3)

`rope_pre_post` captures keys before and after RoPE from one WikiText-2 validation sequence and compresses both with partial Tucker on the token and feature modes at ratios 2, 3, 4, 6 and 8. `--no-residual` fixes every bit width at 0. `--freeze-allocation` reuses the pre-RoPE ranks and bits for the post-RoPE pass. `--model` takes the short name.

```bash
python -m experiments.paper1_structure.rope_pre_post \
  --model mistral-7b-v0.3 --alignment-source v_only --out outputs/rope_mistral.json
python -m experiments.paper1_structure.rope_pre_post \
  --model llama-2-13b --alignment-source v_only --out outputs/rope_llama.json
python -m experiments.paper1_structure.figures \
  --spectral-decay outputs/rope_mistral.json outputs/rope_llama.json
```

Frozen-allocation control (Section 7), Mistral only:

```bash
python -m experiments.paper1_structure.rope_pre_post \
  --model mistral-7b-v0.3 --alignment-source v_only --freeze-allocation \
  --out outputs/rope_mistral_frozen.json
```

Figure 3 rerun: fixed groups of four layers (8 groups on Mistral, 10 on LLaMA-2), frozen allocation, no residual.

```bash
python -m experiments.paper1_structure.rope_pre_post \
  --model mistral-7b-v0.3 --grouping fixed:4 --freeze-allocation --no-residual \
  --out outputs/rope_fixed4_mistral.json
python -m experiments.paper1_structure.rope_pre_post \
  --model llama-2-13b --grouping fixed:4 --freeze-allocation --no-residual \
  --out outputs/rope_fixed4_llama.json
python -m experiments.paper1_structure.figures \
  --rope-energy outputs/rope_fixed4_mistral.json
```

Figures go to `outputs/figures/` (`spectral_decay_group0.pdf`, `rope_energy_share.pdf`). `--out-dir` changes the location.
