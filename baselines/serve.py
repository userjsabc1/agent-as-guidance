"""Serve an adapter over stdin/stdout so the generator can run on a GPU machine
while the agent runs elsewhere:  ssh host 'python -m baselines.serve intergen <repo> <ckpt> <device>'.

Frames: 4-byte big-endian length + JSON header, then per array 8-byte length + .npy bytes.
"""
from __future__ import annotations

import io
import json
import os
import struct
import sys

import numpy as np


def write_frame(f, header, arrays=()):
    h = json.dumps(header).encode()
    f.write(struct.pack(">I", len(h)) + h)
    for a in arrays:
        buf = io.BytesIO()
        np.save(buf, np.asarray(a), allow_pickle=False)
        f.write(struct.pack(">Q", buf.getbuffer().nbytes) + buf.getvalue())
    f.flush()


def read_frame(f):
    raw = f.read(4)
    if len(raw) < 4:
        return None, []
    header = json.loads(f.read(struct.unpack(">I", raw)[0]))
    arrays = []
    for _ in range(header.get("n", 0)):
        (n,) = struct.unpack(">Q", f.read(8))
        arrays.append(np.load(io.BytesIO(f.read(n)), allow_pickle=False))
    return header, arrays


def main():
    # Keep the protocol channel clean: library prints go to stderr.
    out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    inp = sys.stdin.buffer

    kind, args = sys.argv[1], sys.argv[2:]
    if kind != "intergen":
        raise SystemExit("unknown adapter %r" % kind)
    from baselines.intergen import InterGenAdapter

    adapter = InterGenAdapter(args[0], args[1] if len(args) > 1 and args[1] != "-" else None, device=args[2] if len(args) > 2 else "cuda:0")
    write_frame(out, {"ready": True, "num_steps": adapter.num_steps})
    while True:
        header, arrays = read_frame(inp)
        if header is None:
            break
        try:
            call_args = [arrays[a["__array__"]] if isinstance(a, dict) and "__array__" in a else a for a in header["args"]]
            result = getattr(adapter, header["method"])(*call_args)
            if isinstance(result, np.ndarray):
                write_frame(out, {"ok": True, "n": 1}, [result])
            else:
                write_frame(out, {"ok": True, "n": 0, "value": result})
        except Exception as e:  # report and keep serving
            write_frame(out, {"ok": False, "n": 0, "error": repr(e)})


if __name__ == "__main__":
    main()
