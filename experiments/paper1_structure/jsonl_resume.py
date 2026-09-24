from __future__ import annotations

import json
from pathlib import Path


def existing_done_cells(path: Path) -> set[tuple]:
    done: set[tuple] = set()
    if not path.exists():
        return done
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except Exception:
                continue
            if r.get("status") == "ok" and r.get("layer") == "aggregate":
                done.add((str(r.get("method")), round(float(r["target_ratio"]), 4), int(r["seed"])))
    return done
