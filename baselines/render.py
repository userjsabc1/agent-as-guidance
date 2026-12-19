"""Render an InterHuman two-person motion (262-dim x 2 state) to an animated GIF.

Draws the 22-joint SMPL skeleton of both people from a fixed camera, so clips of
different settings look identical except for the motion itself. No SMPL body model
needed; joints come straight from `intergen_tools.joints`.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from . import intergen_tools as tools

# standard SMPL body-22 kinematic tree, indexed into tools.JOINTS order
PARENT22 = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19]
BONES = [(c, p) for c, p in enumerate(PARENT22) if p >= 0]
PERSON_COLOR = ["#1f77b4", "#d62728"]  # person 0 blue, person 1 red


def render_gif(x: np.ndarray, out_path: "str | Path", title: str = "", fps: int = 30,
               stride: int = 2, elev: float = 15.0, azim: float = -70.0,
               hand_markers: bool = True) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    j = tools.joints(x)  # [T, 2, 22, 3]
    T = j.shape[0]
    frames = list(range(0, T, stride))

    # fixed bounds over the whole clip so the camera does not jump
    lo = j.reshape(-1, 3).min(0)
    hi = j.reshape(-1, 3).max(0)
    ctr = (lo + hi) / 2
    rad = float((hi - lo).max()) / 2 + 0.1

    fig = plt.figure(figsize=(4.5, 4.5))
    ax = fig.add_subplot(111, projection="3d")

    def draw(fi):
        ax.clear()
        ax.set_xlim(ctr[0] - rad, ctr[0] + rad)
        ax.set_ylim(ctr[2] - rad, ctr[2] + rad)  # InterHuman: y up, so plot x / z on the floor
        ax.set_zlim(ctr[1] - rad, ctr[1] + rad)
        ax.set_box_aspect((1, 1, 1))
        ax.view_init(elev=elev, azim=azim)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
        f = frames[fi]
        for p in range(2):
            pts = j[f, p]
            for c, pa in BONES:
                ax.plot([pts[c, 0], pts[pa, 0]], [pts[c, 2], pts[pa, 2]], [pts[c, 1], pts[pa, 1]],
                        color=PERSON_COLOR[p], linewidth=2)
            if hand_markers:
                for w in (20, 21):
                    ax.scatter(pts[w, 0], pts[w, 2], pts[w, 1], color=PERSON_COLOR[p], s=18)
        ax.text2D(0.5, 0.97, f"{title}  f{f}", transform=ax.transAxes, ha="center", fontsize=8)
        return []

    anim = FuncAnimation(fig, draw, frames=len(frames), interval=1000 * stride / fps, blit=False)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    anim.save(str(out_path), writer=PillowWriter(fps=fps // stride))
    plt.close(fig)
    return out_path


if __name__ == "__main__":
    import sys
    x = np.load(sys.argv[1])
    out = sys.argv[2] if len(sys.argv) > 2 else "motion.gif"
    render_gif(x, out, title=Path(sys.argv[1]).stem)
    print("wrote", out)
