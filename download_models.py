import argparse
import os

from dotenv import find_dotenv, load_dotenv
from huggingface_hub import snapshot_download

load_dotenv(find_dotenv(usecwd=True))
HF_TOKEN = os.environ.get("HF_TOKEN")

MODELS = {
    "mistral-7b-v0.3": "mistralai/Mistral-7B-v0.3",
    "llama-2-13b": "meta-llama/Llama-2-13b-hf",
    "llama-3.1-8b": "meta-llama/Llama-3.1-8B",
    "qwen2.5-14b": "Qwen/Qwen2.5-14B",
    "OLMoE-1B-7B-0924": "allenai/OLMoE-1B-7B-0924",
}


def download(model_id: str, name: str) -> None:
    print(f"Downloading {name} ({model_id})...")
    path = snapshot_download(
        model_id,
        local_dir=f"models/{name}",
        ignore_patterns=["*.msgpack", "*.h5", "consolidated.*", "original/*", "*.bin", "pytorch_model*"],
        token=HF_TOKEN,
    )
    print(f"  Saved to {path}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--models", nargs="+", choices=list(MODELS), default=list(MODELS))
    args = p.parse_args()
    for name in args.models:
        download(MODELS[name], name)
    print("Done.")


if __name__ == "__main__":
    main()
