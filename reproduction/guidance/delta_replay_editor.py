"""Replays the edits of a recorded run on a new run, without agent calls.

For each step the recorded edit is taken as a per-joint, per-frame local rotation (recorded x_t -> recorded
x_prime) and applied to the state of the new run. With the same settings as the recorded run the states are
identical and the run is reproduced; with another blend weight, edit space or subset of steps the same
decisions act on the states that run produces. The agent would have seen different states in such a run,
so this shows trends, not what a live run would give.

    python delta_replay_editor.py NEW_RUN_DIR RECORDED_RUN_DIR [STEPS] [RANDOM_SEED]
STEPS: comma list out of 1..8, default all. With RANDOM_SEED the control is run instead: every recorded
rotation keeps its joint, frames and angle, but its axis is turned by a random rotation that is fixed per joint
and step (delta -> Q delta Q^-1), so the edit has the same size and smoothness and a meaningless direction.
"""
import sys, json, time
import numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation as R
new, rec = Path(sys.argv[1]), Path(sys.argv[2])
steps = set(int(s) for s in sys.argv[3].split(",")) if len(sys.argv) > 3 and sys.argv[3] else set(range(1, 9))
seed = int(sys.argv[4]) if len(sys.argv) > 4 and sys.argv[4] else None
t0 = time.time()
while time.time() - t0 < 1800 and not (new / "final.npy").exists():
    for ready in sorted(new.glob("step_*/ready")):
        d = ready.parent
        if (d / "reviewed").exists() or not (d / "x_t.npy").exists(): continue
        n = int(d.name.split("_")[1]); a = np.load(d / "x_t.npy"); b = a.copy(); deg = 0.0
        if n in steps:
            ao, bo = np.load(rec / d.name / "x_t.npy"), np.load(rec / d.name / "x_prime.npy")
            ch = np.any(ao["pose_axis_angle"] != bo["pose_axis_angle"], axis=-1); ch[:15] = False; ch[:, 0] = False
            if ch.any():
                delta = R.from_rotvec(ao["pose_axis_angle"][ch]).inv() * R.from_rotvec(bo["pose_axis_angle"][ch])
                if seed is not None:
                    q = R.random(52, random_state=seed * 100 + n)[np.nonzero(ch)[1]]
                    delta = q * delta * q.inv()
                b["pose_axis_angle"][ch] = (R.from_rotvec(a["pose_axis_angle"][ch]) * delta).as_rotvec()
                deg = float(np.degrees(delta.magnitude().max()))
        np.save(d / "x_prime.tmp.npy", b); (d / "x_prime.tmp.npy").replace(d / "x_prime.npy")
        (d / "decision.json").write_text(json.dumps({"action": "delta_replay" if n in steps else "noop", "max_change_deg": round(deg, 2)}))
        (d / "reviewed").touch(); print("replayed", d.name, n in steps, round(deg, 2), flush=True)
    time.sleep(0.3)
