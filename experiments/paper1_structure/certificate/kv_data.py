from __future__ import annotations

from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[3] / "outputs" / "certificate_slices"


def load(T: int = 1024, sample: int = 0, root: Path | None = None) -> dict[int, dict[str, torch.Tensor]]:
    root = root if root is not None else ROOT
    d = torch.load(root / f"seq{T}" / f"sample_{sample:02d}.pt", map_location="cpu")
    assert int(d["T"]) == T
    return {int(l): {k: v.to(torch.float64) for k, v in s.items()} for l, s in d["layers"].items()}


def mode_sigmas(X: torch.Tensor) -> list[torch.Tensor]:
    nrm = torch.linalg.vector_norm(X)
    out = []
    for m in range(X.ndim):
        unf = X.movedim(m, 0).reshape(X.shape[m], -1)
        out.append(torch.linalg.svdvals(unf) / nrm)
    return out
