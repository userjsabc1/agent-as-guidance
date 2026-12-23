"""Retarget an agent edit onto the trajectory the sampler actually uses.

The sampler keeps root translation, root orientation and the object pose fixed during body
sampling, but an agent that is free to stage the whole scene often moves them. Its arm poses
are then right only for its own object path. This module keeps what the edit means for the
interaction, the pose of each hand relative to the object, and re-solves the arms for the
real object path and the real root:

    wrist*  =  T_object_actual  @  inv(T_object_agent)  @  T_wrist_agent        (per frame, per hand)

A hand is retargeted on the frames where the agent placed it on or near its object; elsewhere
the agent's local joint rotations are kept. Arm and spine rotations are found by gradient
descent through SMPL-X forward kinematics; finger rotations are copied, so the grasp shape
relative to the object is preserved.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

BODY_IDX = list(range(22)) + list(range(25, 55))   # SMPL-X joints -> the pipeline's 52
WRIST = {"left": 20, "right": 21}
HAND_JOINTS = {"left": [20] + list(range(22, 37)), "right": [21] + list(range(37, 52))}
FREE = [3, 6, 9, 13, 14, 16, 17, 18, 19, 20, 21]   # spine, collars, shoulders, elbows, wrists
CTX = 15


def _rodrigues(r: torch.Tensor) -> torch.Tensor:
    theta = r.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    k = r / theta
    K = torch.zeros(r.shape[:-1] + (3, 3), dtype=r.dtype)
    K[..., 0, 1], K[..., 0, 2] = -k[..., 2], k[..., 1]
    K[..., 1, 0], K[..., 1, 2] = k[..., 2], -k[..., 0]
    K[..., 2, 0], K[..., 2, 1] = -k[..., 1], k[..., 0]
    s, c = torch.sin(theta)[..., None], torch.cos(theta)[..., None]
    return torch.eye(3, dtype=r.dtype) + s * K + (1 - c) * (K @ K)


class BodyFK:
    """Joint positions (the pipeline's 52, same convention as fk_joints.npy) and global wrist rotations."""

    def __init__(self, body_models: "str | Path", frames: int = 115):
        import smplx
        self.m = smplx.create(model_path=str(body_models), model_type="smplx", gender="neutral", ext="npz",
                              use_pca=False, flat_hand_mean=True, create_jaw_pose=True, batch_size=frames)
        for p in self.m.parameters():
            p.requires_grad_(False)
        parents = self.m.parents.tolist()
        self.chain = {}
        for side, w in WRIST.items():
            c, j = [], w
            while j >= 0:
                c.append(j)
                j = parents[j]
            self.chain[side] = c[::-1]

    def __call__(self, root_xyz: torch.Tensor, pose: torch.Tensor, offset=None):
        """pose [F, 52, 3] axis-angle -> joints [F, 52, 3], {side: wrist rotation [F, 3, 3]}, offset."""
        F = pose.shape[0]
        flat = pose.reshape(F, -1)
        out = self.m(transl=root_xyz, global_orient=flat[:, :3], body_pose=flat[:, 3:66],
                     left_hand_pose=flat[:, 66:111], right_hand_pose=flat[:, 111:156], return_verts=False)
        j = out.joints[:, BODY_IDX]
        if offset is None:
            offset = (root_xyz[0] - j[0, 0]).detach()
        R = _rodrigues(pose)
        rot = {}
        for side, chain in self.chain.items():
            g = R[:, chain[0]]
            for k in chain[1:]:
                g = g @ R[:, k]
            rot[side] = g
        return j + offset, rot, offset


def _object_frames(a: np.ndarray):
    return _rodrigues(torch.tensor(a["object_axis_angle"], dtype=torch.float32)), torch.tensor(a["object_xyz"], dtype=torch.float32)


def retarget(x_t: np.ndarray, agent: np.ndarray, scene: dict, fk: BodyFK, near: float = 0.06,
             iters: int = 300, lr: float = 0.03) -> "tuple[np.ndarray, dict]":
    """Return a copy of x_t whose joint rotations realise the agent's hand-object relation on x_t's own
    object path and root. `scene` needs object_vertices (object-local). Also returns diagnostics."""
    from scipy.spatial import cKDTree

    F = len(x_t)
    pa = torch.tensor(agent["pose_axis_angle"], dtype=torch.float32)
    with torch.no_grad():
        ja, rot_a, off = fk(torch.tensor(x_t["root_xyz"], dtype=torch.float32), torch.tensor(x_t["pose_axis_angle"], dtype=torch.float32))
        # the agent's own staging: its root, its pose; frame 0 is conditioning, so the offset is shared
        ja, rot_a, _ = fk(torch.tensor(agent["root_xyz"], dtype=torch.float32), pa, offset=off)
    Ra, ta = _object_frames(agent)
    Ro, to = _object_frames(x_t)
    rel = Ro @ Ra.transpose(1, 2)                                   # agent object frame -> actual object frame

    verts = np.asarray(scene["object_vertices"], np.float32)
    verts = verts[:: max(1, len(verts) // 4000)]
    world_a = (Ra.numpy() @ verts.T[None]).transpose(0, 2, 1) + ta.numpy()[:, None]
    weight, targets = {}, {}
    for side, w in WRIST.items():
        d = np.array([cKDTree(world_a[t]).query(ja[t, HAND_JOINTS[side]].numpy())[0].min() for t in range(F)])
        wgt = (d < near).astype(np.float32)
        wgt[:CTX] = 0.0
        weight[side] = torch.tensor(wgt)
        targets[side] = ((rel @ (ja[:, w] - ta)[..., None])[..., 0] + to, rel @ rot_a[side])

    info = {"frames_on_object": {s: int(weight[s].sum()) for s in WRIST}}
    out = x_t.copy()
    out["pose_axis_angle"][CTX:, 1:] = agent["pose_axis_angle"][CTX:, 1:]    # start from the agent's local rotations
    if sum(info["frames_on_object"].values()) == 0:
        info["note"] = "agent's hands are not on its object in any generated frame; local rotations kept"
        return out, info

    base = torch.tensor(out["pose_axis_angle"], dtype=torch.float32)
    delta = torch.zeros(F, len(FREE), 3, requires_grad=True)
    opt = torch.optim.Adam([delta], lr=lr)
    root = torch.tensor(x_t["root_xyz"], dtype=torch.float32)
    mask = torch.zeros(F, 1, 1)
    mask[CTX:] = 1.0
    for it in range(iters):
        pose = base.clone()
        pose[:, FREE] = base[:, FREE] + delta * mask
        j, rot, _ = fk(root, pose, offset=off)
        loss = 0.0
        for side, w in WRIST.items():
            tp, tr = targets[side]
            pos = ((j[:, w] - tp) ** 2).sum(-1)
            ang = ((rot[side] - tr) ** 2).sum((-1, -2))
            loss = loss + (weight[side] * (pos * 100.0 + ang * 0.5)).sum()
        vel = pose[1:, FREE] - pose[:-1, FREE]
        acc = vel[1:] - vel[:-1]
        loss = loss + 2.0 * (acc ** 2).sum() + 0.02 * (delta ** 2).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        pose = base.clone()
        pose[:, FREE] = base[:, FREE] + delta * mask
        j, rot, _ = fk(root, pose, offset=off)
        for side, w in WRIST.items():
            m = weight[side] > 0
            if m.any():
                info[f"{side}_wrist_error_cm"] = round(float((j[m, w] - targets[side][0][m]).norm(dim=-1).mean() * 100), 2)
    out["pose_axis_angle"] = pose.numpy().astype(x_t["pose_axis_angle"].dtype)
    out[:CTX] = x_t[:CTX]
    return out, info


if __name__ == "__main__":
    import json
    import sys
    x_t, agent, scene, body_models, dst = sys.argv[1:6]
    res, info = retarget(np.load(x_t), np.load(agent), dict(np.load(scene)), BodyFK(body_models))
    np.save(dst, res)
    print(json.dumps(info, ensure_ascii=False))
