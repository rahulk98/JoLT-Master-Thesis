from __future__ import annotations

import hashlib
from dataclasses import dataclass

import torch


@dataclass
class Chunk:
    input_ids: torch.LongTensor
    source: str
    index: int


DATASET_PROVENANCE: dict[str, dict] = {
    "wikitext2": {"path": "wikitext", "name": "wikitext-2-raw-v1", "split": "test", "revision": None},
    "c4": {"path": "allenai/c4", "name": "en", "split": "validation", "revision": None},
}


def input_ids_checksum(ids: torch.Tensor) -> str:
    flat = ids.to(torch.int64).detach().cpu().contiguous()
    return hashlib.sha256(flat.numpy().tobytes()).hexdigest()


def _concat_text(samples, text_field: str) -> str:
    parts = []
    for s in samples:
        t = s[text_field]
        if t and t.strip():
            parts.append(t)
    return "\n\n".join(parts)


def load_wikitext2_chunks(
    tokenizer,
    chunk_len: int,
    max_chunks: int | None = None,
    revision: str | None = None,
) -> list[Chunk]:
    from datasets import load_dataset

    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test", revision=revision)
    text = _concat_text(ds, text_field="text")
    ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids[0]
    n_chunks = ids.shape[0] // chunk_len
    if max_chunks is not None:
        n_chunks = min(n_chunks, max_chunks)
    chunks = []
    for i in range(n_chunks):
        sl = ids[i * chunk_len : (i + 1) * chunk_len].unsqueeze(0)
        chunks.append(Chunk(input_ids=sl, source="wikitext2", index=i))
    return chunks


def load_c4_chunks(
    tokenizer,
    chunk_len: int,
    max_chunks: int,
    raw_text_budget_mb: int = 32,
    revision: str | None = None,
) -> list[Chunk]:
    from datasets import load_dataset

    ds = load_dataset("allenai/c4", "en", split="validation", streaming=True, revision=revision)
    budget_bytes = raw_text_budget_mb * 1024 * 1024
    pieces: list[str] = []
    used = 0
    for sample in ds:
        t = sample["text"]
        if not t:
            continue
        pieces.append(t)
        used += len(t.encode("utf-8"))
        if used >= budget_bytes:
            break
    text = "\n\n".join(pieces)
    ids = tokenizer(text, return_tensors="pt", add_special_tokens=False).input_ids[0]
    n_chunks = min(ids.shape[0] // chunk_len, max_chunks)
    chunks = []
    for i in range(n_chunks):
        sl = ids[i * chunk_len : (i + 1) * chunk_len].unsqueeze(0)
        chunks.append(Chunk(input_ids=sl, source="c4", index=i))
    return chunks


def _wt_c4_split(n_total: int, wikitext_fraction: float) -> tuple[int, int]:
    n_wt = int(round(n_total * wikitext_fraction))
    return n_wt, n_total - n_wt


def load_mixed_chunks(
    tokenizer,
    chunk_len: int,
    n_total: int,
    wikitext_fraction: float = 0.5,
    c4_raw_text_budget_mb: int = 64,
) -> list[Chunk]:
    n_wt, n_c4 = _wt_c4_split(n_total, wikitext_fraction)
    wt = load_wikitext2_chunks(tokenizer, chunk_len, max_chunks=n_wt)
    if len(wt) < n_wt:
        raise ValueError(
            f"only {len(wt)} of {n_wt} requested WikiText-2 chunks available "
            f"at chunk_len={chunk_len}"
        )
    c4 = load_c4_chunks(
        tokenizer,
        chunk_len,
        max_chunks=n_c4,
        raw_text_budget_mb=c4_raw_text_budget_mb,
    )
    if len(c4) < n_c4:
        raise ValueError(
            f"only {len(c4)} of {n_c4} requested C4 chunks available at "
            f"chunk_len={chunk_len} with c4_raw_text_budget_mb={c4_raw_text_budget_mb}"
        )
    return wt + c4

