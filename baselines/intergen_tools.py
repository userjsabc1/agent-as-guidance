"""Measurement and editing helpers for InterGen two-person states.

Copied into the agent's workspace as tools.py so it does not have to write these
from scratch.  State layout: float32 [1, T, 2, 262], 30 fps, y up, metres.
Per person and frame: [0:66] 22 joint positions xyz, [66:132] joint velocities
(position difference to the next frame), [132:258] rotations 6D, [258:262] foot contacts.

    python3 tools.py summary [x_t.npy]      # full text report

    import tools
    x = tools.load()                         # x_t.npy
    j = tools.joints(x)                      # [T, 2, 22, 3] view-copy of positions
    tools.pair_distance(x, "r_wrist", "r_wrist")          # [T] distance person0.joint - person1.joint
    tools.shift_joint(x, person=0, joint="r_wrist", start=50, end=97, delta=[0, 0, 0.03])
    tools.pull_together(x, "r_wrist", "r_wrist", start=60, end=110, target=0.08)
    tools.save(x)                            # writes x_t_revised.npy (velocities refreshed)
"""
import sys

import numpy as np

FPS = 30
JOINTS = [
    "pelvis", "l_hip", "r_hip", "spine1", "l_knee", "r_knee", "spine2", "l_ankle", "r_ankle", "spine3",
    "l_foot", "r_foot", "neck", "l_collar", "r_collar", "head", "l_shoulder", "r_shoulder",
    "l_elbow", "r_elbow", "l_wrist", "r_wrist",
]
PARENT = {"l_wrist": "l_elbow", "r_wrist": "r_elbow", "l_foot": "l_ankle", "r_foot": "r_ankle"}
HANDS = ["l_wrist", "r_wrist"]
FEET = ["l_ankle", "r_ankle", "l_foot", "r_foot"]


def jid(name):
    return name if isinstance(name, int) else JOINTS.index(name)


def load(path="x_t.npy"):
    return np.load(path)


def save(x, path="x_t_revised.npy"):
    x = refresh_velocities(np.array(x, dtype=np.float32))
    np.save(path, x)
    return x


def joints(x):
    """[T, 2, 22, 3] joint positions (a copy; use set_joints to write back)."""
    return x[0, :, :, :66].reshape(x.shape[1], 2, 22, 3).copy()


def set_joints(x, j):
    x[0, :, :, :66] = j.reshape(x.shape[1], 2, 66)
    return x


def refresh_velocities(x):
    j = joints(x)
    v = np.zeros_like(j)
    v[:-1] = j[1:] - j[:-1]
    v[-1] = v[-2]
    x[0, :, :, 66:132] = v.reshape(x.shape[1], 2, 66)
    return x


def pair_distance(x, joint0, joint1):
    """[T] distance between person 0's joint0 and person 1's joint1."""
    j = joints(x)
    return np.linalg.norm(j[:, 0, jid(joint0)] - j[:, 1, jid(joint1)], axis=-1)


def _ramp(T, start, end, ramp):
    """Weights 1 inside [start, end], cosine fall-off over `ramp` frames outside."""
    t = np.arange(T, dtype=np.float32)
    w = np.zeros(T, dtype=np.float32)
    w[(t >= start) & (t <= end)] = 1.0
    if ramp > 0:
        up = (t >= start - ramp) & (t < start)
        dn = (t > end) & (t <= end + ramp)
        w[up] = 0.5 - 0.5 * np.cos(np.pi * (t[up] - (start - ramp)) / ramp)
        w[dn] = 0.5 + 0.5 * np.cos(np.pi * (t[dn] - end) / ramp)
    return w


def shift_joint(x, person, joint, start, end, delta, ramp=8, parent_weight=0.5):
    """Add `delta` (xyz, or [T,3]) to one joint over frames [start, end] with a smooth
    ramp; its parent (elbow for a wrist, ankle for a foot) follows by parent_weight."""
    j = joints(x)
    T = j.shape[0]
    w = _ramp(T, start, end, ramp)[:, None]
    d = np.broadcast_to(np.asarray(delta, dtype=np.float32), (T, 3))
    j[:, person, jid(joint)] += w * d
    name = JOINTS[jid(joint)]
    if parent_weight and name in PARENT:
        j[:, person, jid(PARENT[name])] += parent_weight * w * d
    return set_joints(x, j)


def pull_together(x, joint0, joint1, start, end, target=0.08, ramp=8):
    """Move person 0's joint0 and person 1's joint1 symmetrically along the line between
    them so their distance becomes `target` metres over [start, end] (closer or farther)."""
    j = joints(x)
    a, b = j[:, 0, jid(joint0)], j[:, 1, jid(joint1)]
    diff = b - a
    dist = np.linalg.norm(diff, axis=-1, keepdims=True)
    unit = diff / np.maximum(dist, 1e-6)
    move = 0.5 * (dist - target) * unit  # a moves +move, b moves -move
    x = shift_joint(x, 0, joint0, start, end, move, ramp)
    return shift_joint(x, 1, joint1, start, end, -move, ramp)


def _runs(mask):
    out, s = [], None
    for i, m in enumerate(mask):
        if m and s is None:
            s = i
        if not m and s is not None:
            out.append((s, i - 1))
            s = None
    if s is not None:
        out.append((s, len(mask) - 1))
    return out


def summary(x, contact=0.10, overlap=0.04):
    j = joints(x)
    T = j.shape[0]
    lines = ["T=%d frames (%.1f s), 2 persons, y up, metres" % (T, T / FPS)]
    root = np.linalg.norm(j[:, 0, 0, [0, 2]] - j[:, 1, 0, [0, 2]], axis=-1)
    lines.append("pelvis horizontal distance: min %.2f @%d, mean %.2f, max %.2f" % (root.min(), root.argmin(), root.mean(), root.max()))
    d = np.linalg.norm(j[:, 0, :, None] - j[:, 1, None], axis=-1)  # [T, 22, 22]
    flat = d.min(axis=0)
    order = np.argsort(flat, axis=None)[:6]
    lines.append("closest inter-person joint pairs (p0-p1: min dist @frame):")
    for k in order:
        a, b = divmod(int(k), 22)
        lines.append("  %s-%s: %.3f @%d" % (JOINTS[a], JOINTS[b], flat[a, b], d[:, a, b].argmin()))
    lines.append("hand-hand distances (frames under %.2f m = contact):" % contact)
    for a in HANDS:
        for b in HANDS:
            dd = d[:, jid(a), jid(b)]
            lines.append("  p0.%s-p1.%s: min %.3f @%d, contact runs %s" % (a, b, dd.min(), dd.argmin(), _runs(dd < contact)[:4]))
    body = [i for i in range(22) if JOINTS[i] not in HANDS]
    dbody = d[:, body][:, :, body].min(axis=(1, 2))
    lines.append("body-body overlap proxy (non-hand joints under %.2f m): runs %s, min %.3f @%d" % (overlap, _runs(dbody < overlap)[:4], dbody.min(), dbody.argmin()))
    dh = d.min(axis=(1, 2))
    lines.append("any joint pair under %.2f m: runs %s" % (overlap, _runs(dh < overlap)[:6]))
    for p in range(2):
        fy = j[:, p, [jid(f) for f in FEET], 1]
        speed = np.linalg.norm(np.diff(j[:, p], axis=0), axis=-1) * FPS  # [T-1, 22]
        feet_xz = np.linalg.norm(np.diff(j[:, p, [jid(f) for f in FEET]][..., [0, 2]], axis=0), axis=-1) * FPS
        grounded = fy[:-1] < 0.05
        skate = float(feet_xz[grounded].mean()) if grounded.any() else 0.0
        lines.append(
            "person %d: foot height min %.3f (floor penetration frames %d), foot skating %.2f m/s when grounded, "
            "max joint speed %.1f m/s (%s @%d)"
            % (p, fy.min(), int((fy.min(axis=1) < -0.03).sum()), skate, speed.max(), JOINTS[int(speed.max(axis=0).argmax())], int(speed.max(axis=1).argmax()))
        )
    lines.append("timeline every 10 frames: frame | pelvis dist | min hand-hand | closest pair")
    hh = d[:, [20, 21]][:, :, [20, 21]].min(axis=(1, 2))
    for t in range(0, T, 10):
        a, b = divmod(int(d[t].argmin()), 22)
        lines.append("  %3d | %.2f | %.3f | %s-%s %.3f" % (t, root[t], hh[t], JOINTS[a], JOINTS[b], d[t, a, b]))
    return "\n".join(lines)


def metrics(x, contact=0.10, overlap=0.04):
    """Numbers for screening and comparison (not shown to the agent by default)."""
    j = joints(x)
    d = np.linalg.norm(j[:, 0, :, None] - j[:, 1, None], axis=-1)  # [T, 22, 22]
    hh = d[:, [20, 21]][:, :, [20, 21]]
    hmin = hh.min(axis=(1, 2))
    a, b = divmod(int(hh.min(axis=0).argmin()), 2)
    body = [i for i in range(22) if JOINTS[i] not in HANDS]
    dbody = d[:, body][:, :, body].min(axis=(1, 2))
    feet = [jid(f) for f in FEET]
    vel = np.diff(j, axis=0) * FPS  # [T-1, 2, 22, 3]
    jerk = np.diff(j, n=3, axis=0) * FPS**3
    fore = np.stack([np.linalg.norm(j[:, :, jid(w)] - j[:, :, jid(PARENT[w])], axis=-1) for w in HANDS], -1)  # [T, 2, 2]
    return {
        "hand_min": float(hmin.min()),
        "hand_min_frame": int(hmin.argmin()),
        "hand_pair": [HANDS[a], HANDS[b]],
        "hand_contact_frames": int((hmin < contact).sum()),
        "body_overlap_frames": int((dbody < overlap).sum()),
        "body_min": float(dbody.min()),
        "floor_pen_frames": int((j[:, :, feet, 1].min(axis=(1, 2)) < -0.03).sum()),
        "max_speed": float(np.linalg.norm(vel, axis=-1).max()),
        "wrist_jerk": float(np.linalg.norm(jerk[:, :, [20, 21]], axis=-1).mean()),
        "forearm_len_std_cm": float(fore.std(axis=0).max() * 100),
    }


TORSO = ["spine1", "spine2", "spine3", "neck", "l_collar", "r_collar", "l_shoulder", "r_shoulder"]
BODY = [n for n in JOINTS if n not in HANDS + FEET]


def contact_frames(x, src, dst, contact=0.10):
    """Contact between person A's `src` joints and person B's `dst` joints, taking the
    better of the two role assignments (A=0/B=1 or A=1/B=0). Returns (frames, min_dist)."""
    j = joints(x)
    s, d = [jid(n) for n in src], [jid(n) for n in dst]
    best = None
    for a, b in ((0, 1), (1, 0)):
        pa, pb = j[:, a][:, s], j[:, b][:, d]  # [T, |s|, 3], [T, |d|, 3]
        dist = np.linalg.norm(pa[:, :, None] - pb[:, None], axis=-1).min(axis=(1, 2))
        cand = (int((dist < contact).sum()), float(dist.min()))
        if best is None or cand > best:
            best = cand
    return best


if __name__ == "__main__":
    if len(sys.argv) >= 2 and sys.argv[1] == "summary":
        print(summary(load(sys.argv[2] if len(sys.argv) > 2 else "x_t.npy")))
    else:
        print(__doc__)
