"""Automated realism + interaction panel, guided vs baselines, no learned weights.

These are the proxy metrics a rater's blind scores get checked against: contact /
penetration (did the interaction happen, do bodies overlap) and motion quality
(bone-length consistency, wrist jerk, peak speed, foot skate). Pure geometry, so it
runs locally and needs no evaluator checkpoint. It does NOT replace FID or blind eval;
it is the cheap, reproducible first look.

    python3 scripts/realism_panel.py \
        --item plain:hug_s1   outputs/hug_g_s1/plain.npy \
        --item guided:hug_s1  outputs/hug_g_s1/guided.npy \
        --item final:hug_s1   outputs/hug_f_s1/guided.npy \
        --contact hand torso
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baselines import intergen_tools as tools  # noqa: E402

GROUPS = {"hand": tools.HANDS, "torso": tools.TORSO, "body": tools.BODY, "feet": tools.FEET}


def foot_skate(x, floor=0.05, speed=0.02):
    """Fraction of frames a foot is near the floor yet sliding (proxy for foot skate)."""
    j = tools.joints(x)
    feet = [tools.jid(n) for n in tools.FEET]
    f = j[:, :, feet]  # [T,2,|feet|,3]
    horiz = np.linalg.norm(np.diff(f, axis=0)[..., [0, 2]], axis=-1) * tools.FPS
    near = f[:-1, :, :, 1] < floor
    return float((near & (horiz > speed)).mean())


def panel(x, contact):
    m = tools.metrics(x)
    row = {
        "body_overlap_f": m["body_overlap_frames"],
        "body_min_cm": round(m["body_min"] * 100, 1),
        "forearm_std_cm": round(m["forearm_len_std_cm"], 2),
        "wrist_jerk": round(m["wrist_jerk"], 0),
        "max_speed": round(m["max_speed"], 2),
        "foot_skate": round(foot_skate(x), 3),
    }
    if contact:
        cf, cmin = tools.contact_frames(x, GROUPS[contact[0]], GROUPS[contact[1]])
        row["contact_f"] = cf
        row["contact_min_cm"] = round(cmin * 100, 1)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--item", nargs=2, action="append", metavar=("SETTING:TAG", "PATH"), required=True)
    ap.add_argument("--contact", nargs=2, metavar=("SRC", "DST"), help="e.g. hand torso")
    args = ap.parse_args()

    rows = []
    for st, path in args.item:
        rows.append((st, panel(np.load(path), args.contact)))
    cols = list(rows[0][1].keys())
    print(f"{'setting:tag':18}" + "".join(f"{c:>15}" for c in cols))
    for st, r in rows:
        print(f"{st:18}" + "".join(f"{str(r[c]):>15}" for c in cols))


if __name__ == "__main__":
    main()
