from __future__ import annotations

import torch
from datasets import load_dataset
from transformers import PreTrainedTokenizer


DATASET_PROVENANCE: dict = {
    "path": "wikitext", "name": "wikitext-2-raw-v1", "split": "validation", "revision": None,
}


def load_wikitext2_sequences(
    tokenizer: PreTrainedTokenizer,
    seq_length: int,
    num_samples: int,
) -> list[torch.Tensor]:
    dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="validation")
    text = "\n\n".join(row for row in dataset["text"] if row.strip())

    token_ids = tokenizer.encode(text, add_special_tokens=False)
    total_tokens = len(token_ids)

    chunks = []
    for start in range(0, total_tokens - seq_length + 1, seq_length):
        chunk = torch.tensor(token_ids[start : start + seq_length], dtype=torch.long)
        chunks.append(chunk.unsqueeze(0))
        if len(chunks) == num_samples:
            break

    if len(chunks) < num_samples:
        print(
            f"Warning: WikiText-2 validation only provides {len(chunks)} "
            f"non-overlapping chunks of length {seq_length} "
            f"(requested {num_samples})."
        )

    return chunks
