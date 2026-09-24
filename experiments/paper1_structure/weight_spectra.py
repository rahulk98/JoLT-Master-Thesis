import argparse
import hashlib
import json
import math
import statistics
from datetime import UTC, datetime
from pathlib import Path

import torch
from safetensors import safe_open


def matrix_stats(matrix):
    values = torch.linalg.svdvals(matrix.float()).tolist()
    squared = [value * value for value in values]
    total = sum(squared)
    probabilities = [value / total for value in squared] if total else [0.0] * len(values)
    entropy = -sum(value * math.log(value) for value in probabilities if value)
    cumulative = 0.0
    ranks = {}
    for index, value in enumerate(squared, start=1):
        cumulative += value
        for threshold in (0.9, 0.99):
            if threshold not in ranks and cumulative >= threshold * total:
                ranks[threshold] = index
    return {
        "singular_values": values,
        "sigma_1_over_sigma_min": values[0] / values[-1] if values[-1] else None,
        "sigma_1_over_sigma_median": values[0] / values[len(values) // 2] if values[len(values) // 2] else None,
        "effective_rank": math.exp(entropy),
        "rank_90_energy": ranks.get(0.9, 0),
        "rank_99_energy": ranks.get(0.99, 0),
    }


def load_weights(model_dir, layer, projection, index):
    name = f"model.layers.{layer}.self_attn.{projection}.weight"
    shard = model_dir / index["weight_map"][name]
    with safe_open(shard, framework="pt", device="cpu") as handle:
        weight = handle.get_tensor(name)
    return weight, str(weight.dtype)


def projection_stats(weight, heads):
    block_rows = weight.shape[0] // heads
    return {
        "full": matrix_stats(weight),
        "heads": [matrix_stats(weight[start : start + block_rows]) for start in range(0, weight.shape[0], block_rows)],
    }


def head_means(stats, field):
    values = [head[field] for head in stats["heads"] if head[field] is not None]
    return sum(values) / len(values) if values else None


def config_metadata(config):
    values = {key: config[key] for key in ("hidden_size", "num_hidden_layers", "num_attention_heads", "num_key_value_heads")}
    values["head_dim"] = config.get("head_dim", config["hidden_size"] // config["num_attention_heads"])
    return values


def print_summary(layers):
    print("layer K_full_ratio V_full_ratio K_full_r90 V_full_r90 K_head_ratio V_head_ratio K_head_r90 V_head_r90")
    ratios = {"full_ratio": [], "full_r90": [], "head_ratio": [], "head_r90": []}
    full = {"K_full_ratio": [], "V_full_ratio": [], "K_full_r90": [], "V_full_r90": []}
    for layer in layers:
        key, value = layer["k_proj"], layer["v_proj"]
        kfr, vfr = key["full"]["sigma_1_over_sigma_min"], value["full"]["sigma_1_over_sigma_min"]
        khr = head_means(key, "sigma_1_over_sigma_min")
        vhr = head_means(value, "sigma_1_over_sigma_min")
        kf90, vf90 = key["full"]["rank_90_energy"], value["full"]["rank_90_energy"]
        kh90, vh90 = head_means(key, "rank_90_energy"), head_means(value, "rank_90_energy")
        print(f"{layer['layer']:02d} {kfr:.6g} {vfr:.6g} {kf90} {vf90} {khr:.6g} {vhr:.6g} {kh90:.3f} {vh90:.3f}")
        for name, value in zip(full, (kfr, vfr, kf90, vf90)):
            full[name].append(value)
        ratios["full_ratio"].append(vfr / kfr)
        ratios["full_r90"].append(vf90 / kf90)
        ratios["head_ratio"].append(vhr / khr)
        ratios["head_r90"].append(vh90 / kh90)
    print("median over layers " + " ".join(f"{name}={statistics.median(values):.6g}" for name, values in full.items()))
    print("median V/K " + " ".join(f"{name}={torch.tensor(values).median().item():.6g}" for name, values in ratios.items()))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    config = json.loads((args.model_dir / "config.json").read_text())
    index = json.loads((args.model_dir / "model.safetensors.index.json").read_text())
    layers = []
    dtype_loaded = None
    for layer in range(config["num_hidden_layers"]):
        row = {"layer": layer}
        for projection, heads in (("k_proj", config["num_key_value_heads"]), ("v_proj", config["num_key_value_heads"]), ("q_proj", config["num_attention_heads"])):
            weight, dtype_loaded = load_weights(args.model_dir, layer, projection, index)
            row[projection] = projection_stats(weight, heads)
            del weight
        layers.append(row)
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
    model_name = args.model_dir.resolve().name
    output = args.output_dir / f"wkv_weight_spectra_{model_name}_{timestamp}Z.json"
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    script_md5 = hashlib.md5(Path(__file__).read_bytes()).hexdigest()
    payload = {"metadata": {"model_path": str(args.model_dir), "dtype_loaded": dtype_loaded, "timestamp_utc": f"{timestamp}Z", "torch_version": torch.__version__, "script_md5": script_md5, "config": config_metadata(config)}, "layers": layers}
    output.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    print_summary(layers)
    print(output)


if __name__ == "__main__":
    main()
