"""Per-step record of what the agent did, one JSONL file per generated motion."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict

import numpy as np


class TraceWriter:
    def __init__(self, path: "str | Path", meta: "Dict[str, Any] | None" = None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._f = self.path.open("w")
        self._write({"type": "meta", **(meta or {})})

    def log_step(self, step: int, x_old: np.ndarray, x_new: np.ndarray, record: Dict[str, Any], seconds: float) -> None:
        from .core import changed_region

        frames, dims = changed_region(x_old, x_new)
        self._write(
            {
                "type": "step",
                "step": step,
                "seconds": round(seconds, 3),
                "delta_l2": float(np.linalg.norm(x_new - x_old)),
                "state_l2": float(np.linalg.norm(x_old)),
                "frames_changed": frames,
                "dims_changed": dims,
                "agent": record,
            }
        )

    def _write(self, row: Dict[str, Any]) -> None:
        self._f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        self._f.flush()

    def close(self) -> None:
        self._f.close()

    def __enter__(self) -> "TraceWriter":
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()
