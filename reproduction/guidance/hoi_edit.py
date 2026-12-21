"""One command line for the fixed editing operations of liveflute.py, pyramid_review.py and
grab_bottle_review.py, so an agent can pick an operation and its parameters at each step.

Run inside a step directory (x_t.npy, fk_joints.npy, prompt.txt, ../scene.npz). Frames are 1-based and
inclusive; frames 1-15 are conditioning frames and are never edited. Every operation starts from x_t.npy
and writes the whole edited motion to x_prime.npy, so the last operation run is the one that counts.

    hoi_edit.py inspect
    hoi_edit.py reach     --hand right --start 22 --end 54 --cap 20   # shoulder+elbow IK, palm to nearest surface
    hoi_edit.py grip      --hand right --start 26 --end 66 --cap 16   # damped two-joint CCD to the surface
    hoi_edit.py anchor    --hand right --start 24 --end 98 --cap 27   # keep one grasp point fixed on the object
    hoi_edit.py aim       --hand right --start 26 --end 96 --cap 18   # follow the nearest surface point
    hoi_edit.py gaze      --start 35 --end 115 --cap 22               # turn the head toward the object
    hoi_edit.py reachlook --hand right --start 30 --end 99 --cap 20   # gaze + grip together
    hoi_edit.py smooth    --joints 16,17,18,19,20,21 --start 16 --end 115 --cap 12
    hoi_edit.py keep                                                  # hand x_t back unchanged
    hoi_edit.py check                                                 # before/after numbers once a preview exists
    hoi_edit.py inspect --lookahead                                   # same table for lookahead.npy, when the step has one

--cap is the largest rotation, in degrees, the operation may apply to a joint in a frame.
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FLUTE, PYRAMID, BOTTLE = HERE / "liveflute.py", HERE / "pyramid_review.py", HERE / "grab_bottle_review.py"


def run(cmd):
    r = subprocess.run([sys.executable] + [str(c) for c in cmd], capture_output=True, text=True)
    if r.returncode != 0:
        sys.stderr.write(r.stderr[-1500:])
        raise SystemExit(f"operation failed ({Path(str(cmd[0])).name})")
    return r.stdout


def run_pyramid(step: Path, args):
    """pyramid_review.py parses the action text out of prompt.txt with a fixed phrase; give it a private copy
    of the step with a prompt in that form, then bring x_prime.npy back."""
    import re
    import tempfile
    text = ""
    m = re.search(r"「([^」]+)」", (step / "prompt.txt").read_text(encoding="utf-8")) if (step / "prompt.txt").exists() else None
    if m:
        text = m.group(1)
    with tempfile.TemporaryDirectory(dir=step) as td:
        work = Path(td) / step.name
        work.mkdir()
        shutil.copy(step.parent / "scene.npz", Path(td) / "scene.npz")
        for f in ("x_t.npy", "fk_joints.npy"):
            shutil.copy(step / f, work / f)
        (work / "prompt.txt").write_text(f"输入文本为「{text}」", encoding="utf-8")
        out = run([PYRAMID, work] + list(args))
        if (work / "x_prime.npy").exists():
            shutil.copy(work / "x_prime.npy", step / "x_prime.npy")
    return out


def change_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Geodesic angle, in degrees, between corresponding joint rotations of two motions: [frames, joints]."""
    from scipy.spatial.transform import Rotation as R
    ra, rb = R.from_rotvec(a["pose_axis_angle"].reshape(-1, 3)), R.from_rotvec(b["pose_axis_angle"].reshape(-1, 3))
    return np.degrees((ra.inv() * rb).magnitude()).reshape(len(a), -1)


def gaps(step: Path, joints: np.ndarray, state: np.ndarray):
    """Per frame, distance in cm from the nearest finger joint of each hand to the object surface."""
    from scipy.spatial import cKDTree
    from scipy.spatial.transform import Rotation as R
    scene = np.load(step.parent / "scene.npz")
    v = scene["object_vertices"]
    tree = cKDTree(v)
    rot = R.from_rotvec(state["object_axis_angle"].copy())
    out = []
    for ids in (list(range(22, 37)), list(range(37, 52))):
        local = np.einsum("tji,tkj->tki", rot.as_matrix(), joints[:, ids] - state["object_xyz"][:, None, :])
        out.append(tree.query(local.reshape(-1, 3))[0].reshape(len(state), -1).min(1) * 100)
    return np.stack(out, 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("op", choices=["inspect", "reach", "grip", "anchor", "aim", "gaze", "reachlook", "smooth", "keep", "check"])
    ap.add_argument("--hand", choices=["left", "right"], default="right")
    ap.add_argument("--start", type=int, default=16)
    ap.add_argument("--end", type=int, default=115)
    ap.add_argument("--cap", type=float, default=15.0)
    ap.add_argument("--joints", default="16,17,18,19,20,21")
    ap.add_argument("--note", default="")
    ap.add_argument("--dir", default=".")
    ap.add_argument("--lookahead", action="store_true", help="inspect: report on lookahead.npy instead of x_t.npy")
    a = ap.parse_args()
    step = Path(a.dir).resolve()
    x = np.load(step / "x_t.npy", allow_pickle=False)
    start, end = max(a.start, 16), min(a.end, len(x))

    if a.op == "inspect":
        if a.lookahead:
            if not (step / "lookahead_fk_joints.npy").exists():
                raise SystemExit("this step has no lookahead files")
            print("numbers for lookahead.npy (the motion the remaining steps produce from x_t.npy):")
        j = np.load(step / ("lookahead_fk_joints.npy" if a.lookahead else "fk_joints.npy"))
        g = gaps(step, j, x)
        travel = np.linalg.norm(np.diff(x["object_xyz"], axis=0), axis=1) * 100
        print("frames(1-based) | nearest finger joint to object surface, cm (left / right) | object travel in the block, cm")
        for lo in range(15, len(x), 10):
            hi = min(lo + 10, len(x))
            print(f"{lo + 1:3d}-{hi:3d} | {np.median(g[lo:hi, 0]):6.1f} / {np.median(g[lo:hi, 1]):6.1f} | {travel[lo:hi - 1].sum():6.1f}")
        if not a.lookahead:
            print(run_pyramid(step, ["stats"]).strip())
        return

    if a.op == "check":
        if not (step / "candidate_fk_joints.npy").exists():
            raise SystemExit("no preview yet: create preview_request and wait for preview_done")
        j0, j1 = np.load(step / "fk_joints.npy"), np.load(step / "candidate_fk_joints.npy")
        xp = np.load(step / "x_prime.npy", allow_pickle=False)
        g0, g1 = gaps(step, j0, x), gaps(step, j1, xp)
        print("frames | left hand before -> after, cm | right hand before -> after, cm")
        for lo in range(15, len(x), 10):
            hi = min(lo + 10, len(x))
            print(f"{lo + 1:3d}-{hi:3d} | {np.median(g0[lo:hi, 0]):6.1f} -> {np.median(g1[lo:hi, 0]):6.1f} | {np.median(g0[lo:hi, 1]):6.1f} -> {np.median(g1[lo:hi, 1]):6.1f}")
        d = change_deg(x, xp)
        print(f"largest joint rotation change: {d.max():.1f} deg; frames changed: {int((d.max(1) > 1e-4).sum())}")
        if (step / "candidate_lookahead_fk_joints.npy").exists() and (step / "lookahead_fk_joints.npy").exists():
            l0, l1 = np.load(step / "lookahead.npy"), np.load(step / "candidate_lookahead.npy")
            h0, h1 = gaps(step, np.load(step / "lookahead_fk_joints.npy"), l0), gaps(step, np.load(step / "candidate_lookahead_fk_joints.npy"), l1)
            print("after the remaining steps (lookahead.mp4 -> candidate_lookahead.mp4):")
            print("frames | left hand without -> with this edit, cm | right hand without -> with this edit, cm")
            for lo in range(15, len(x), 10):
                hi = min(lo + 10, len(x))
                print(f"{lo + 1:3d}-{hi:3d} | {np.median(h0[lo:hi, 0]):6.1f} -> {np.median(h1[lo:hi, 0]):6.1f} | {np.median(h0[lo:hi, 1]):6.1f} -> {np.median(h1[lo:hi, 1]):6.1f}")
            dl = change_deg(l0, l1)
            body = [q for q in range(1, 22)]
            print(f"joint rotation change that survives to the end: body joints mean {dl[15:, body].mean():.1f} deg, largest {dl[15:].max():.1f} deg")
        return

    for f in ("x_prime.npy", "reviewed", "preview_request"):
        (step / f).unlink(missing_ok=True)
    note = a.note or a.op
    if a.op == "keep":
        shutil.copy(step / "x_t.npy", step / "x_prime.npy")
    elif a.op == "reach":
        run([FLUTE, step, "ik", a.hand, start - 1, end - 1, a.cap, note])
    elif a.op == "smooth":
        run([FLUTE, step, "smooth", start - 1, end - 1, a.joints, a.cap, note])
    elif a.op in ("grip", "gaze", "reachlook"):
        run_pyramid(step, [a.op, "--start", start, "--end", end, "--cap", a.cap, "--side", a.hand, "--reason", note])
    else:  # anchor, aim
        run([BOTTLE, step, a.op, "--hand", a.hand, "--range", start, end, "--cap", a.cap, "--note", note])
    (step / "reviewed").unlink(missing_ok=True)       # the editor decides when the step is finished, not the tool
    (step / "preview_request").unlink(missing_ok=True)
    xp = np.load(step / "x_prime.npy", allow_pickle=False)
    d = change_deg(x, xp)
    rec = {"action": a.op, "hand": a.hand if a.op in ("reach", "grip", "anchor", "aim", "reachlook") else None,
           "frames_1based": [start, end] if a.op != "keep" else None, "cap_deg": a.cap if a.op != "keep" else None,
           "joints": a.joints if a.op == "smooth" else None, "note": a.note,
           "max_change_deg": round(float(d.max()), 2), "frames_changed": int((d.max(1) > 1e-4).sum())}
    (step / "tool_decision.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2))
    print(f"x_prime.npy written by '{a.op}': largest joint rotation change {rec['max_change_deg']} deg over {rec['frames_changed']} frames")


if __name__ == "__main__":
    main()
