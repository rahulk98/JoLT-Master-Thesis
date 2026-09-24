from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch

DTYPE_MAP = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def model_name(model_path: str) -> str:
    return Path(model_path.rstrip("/")).name


def load_model_and_tokenizer(model_path: str, dtype: torch.dtype):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=dtype,
        device_map="cuda" if torch.cuda.is_available() else "cpu",
    )
    model.eval()
    return model, tokenizer
