from __future__ import annotations

from typing import Callable


def max_rank_within_budget(
    bytes_for_rank: Callable[[int], int],
    r_max: int,
    budget_bytes: float,
) -> int:
    if r_max < 1:
        return 1
    lo, hi = 1, int(r_max)
    best = 1
    while lo <= hi:
        mid = (lo + hi) // 2
        if bytes_for_rank(mid) <= budget_bytes:
            best = mid
            lo = mid + 1
        else:
            hi = mid - 1
    return best
