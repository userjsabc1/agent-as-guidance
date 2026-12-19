"""Client for baselines/serve.py: call adapter methods on a remote GPU machine."""
from __future__ import annotations

import subprocess
from typing import Any, Sequence

import numpy as np

from baselines.serve import read_frame, write_frame


class RemoteGenerator:
    def __init__(self, command: Sequence[str]):
        """`command` starts the server, e.g. ["ssh", host, "cd proj && python -m baselines.serve intergen ..."]."""
        self.proc = subprocess.Popen(list(command), stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        header, _ = read_frame(self.proc.stdout)
        if not header or not header.get("ready"):
            raise RuntimeError("generator server did not start")
        self.num_steps = header["num_steps"]

    def call(self, method: str, *args: Any) -> Any:
        arrays, enc = [], []
        for a in args:
            if isinstance(a, np.ndarray):
                enc.append({"__array__": len(arrays)})
                arrays.append(a)
            else:
                enc.append(a)
        write_frame(self.proc.stdin, {"method": method, "args": enc, "n": len(arrays)}, arrays)
        header, out = read_frame(self.proc.stdout)
        if header is None:
            raise RuntimeError("generator server closed the connection")
        if not header["ok"]:
            raise RuntimeError(header["error"])
        return out[0] if out else header.get("value")

    def __getattr__(self, name: str):
        if name.startswith("_"):
            raise AttributeError(name)
        return lambda *args: self.call(name, *args)

    def close(self) -> None:
        if self.proc.poll() is None:
            self.proc.stdin.close()
            self.proc.wait(timeout=30)
