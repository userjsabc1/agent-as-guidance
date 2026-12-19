"""How much of an x0 edit survives to the final sample, per injection strategy.

No agent involved: a fixed scripted edit (pull the closest hand pair to 8 cm around
the frame where they are closest in the plain sample) stands in for the agent, so the
strategies can be compared exactly and for free. Runs on the GPU machine.

    python -m scripts.washout_ablation --out outputs/washout0 --seeds 3
"""
import argparse
import json
from pathlib import Path

import numpy as np

from agent_guidance import Revision, Schedule, guided_sample_x0
from baselines import intergen_tools as tools
from baselines.intergen import InterGenAdapter

PROMPTS = ["two people high five each other", "two people shake hands", "two people dance together holding hands"]
TARGET, HALF = 0.08, 8

# name -> (schedule, keep_eps, also edit the finished sample)
STRATEGIES = {
    "x0_every5": (Schedule(0.1, 1.0, 5), False, False),  # the pilot setting
    "x0_every1": (Schedule(0.1, 1.0, 1), False, False),
    "x0_late10": (Schedule(0.8, 1.0, 1), False, False),
    "keep_eps_every5": (Schedule(0.1, 1.0, 5), True, False),
    "keep_eps_every1": (Schedule(0.1, 1.0, 1), True, False),
    "keep_eps_late10": (Schedule(0.8, 1.0, 1), True, False),
    "keep_eps_early": (Schedule(0.1, 0.5, 5), True, False),
    "final_only": (None, False, True),
    "x0_every5+final": (Schedule(0.1, 1.0, 5), False, True),
}


class ScriptedPull:
    def __init__(self, gen, pair, frame):
        self.gen, self.pair, self.frame = gen, pair, frame

    def edit(self, view):
        v = tools.pull_together(view.copy(), self.pair[0], self.pair[1], self.frame - HALF, self.frame + HALF, TARGET)
        return tools.refresh_velocities(v)

    def revise(self, ctx):
        return Revision(self.gen.from_agent(self.edit(self.gen.to_agent(ctx.x_t))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="third_party/InterGen")
    ap.add_argument("--ckpt", default="checkpoints/intergen.ckpt")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--frames", type=int, default=210)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    gen = InterGenAdapter(args.repo, args.ckpt, device=args.device)
    n = gen.num_steps
    gains = {s: [round(gen.edit_gain(s, k), 3) for k in (False, True)] for s in (n - 1, 40, 30, 20, 10, 5, 1, 0)}
    print("one-step edit gain [re-derived eps, kept eps] by step:", gains, flush=True)

    rows = []
    for prompt in PROMPTS:
        gen.set_prompt(prompt)
        for seed in range(args.seeds):
            x_T = gen.init_noise(args.frames, seed)
            plain = gen.to_agent(guided_sample_x0(gen.predict_x0, gen.step_from_x0, x_T, n, None, prompt))
            m0 = tools.metrics(plain)
            agent = ScriptedPull(gen, m0["hand_pair"], m0["hand_min_frame"])
            win = slice(max(agent.frame - HALF, 0), agent.frame + HALF + 1)
            d0 = tools.pair_distance(plain, *agent.pair)[win].mean()
            rows.append({"prompt": prompt, "seed": seed, "strategy": "plain", "window_dist": float(d0), "survival": 0.0, "joint_shift_mm": 0.0, **m0})
            for name, (sched, keep_eps, final) in STRATEGIES.items():
                if sched is None:
                    v = plain
                else:
                    v = gen.to_agent(guided_sample_x0(gen.predict_x0, gen.step_from_x0, x_T, n, agent, prompt, schedule=sched, keep_eps=keep_eps))
                if final:
                    v = agent.edit(v)
                d = tools.pair_distance(v, *agent.pair)[win].mean()
                shift = np.linalg.norm(tools.joints(v) - tools.joints(plain), axis=-1)
                rows.append({
                    "prompt": prompt, "seed": seed, "strategy": name, "window_dist": float(d),
                    # 1 = the requested distance was fully reached, 0 = same as plain
                    "survival": float((d0 - d) / max(d0 - TARGET, 1e-6)),
                    "joint_shift_mm": float(shift.mean() * 1000),
                    "outside_window_shift_mm": float(np.delete(shift, np.r_[win], axis=0).mean() * 1000),
                    **tools.metrics(v),
                })
                np.save(out / f"{prompt.split()[2]}_{prompt.split()[3]}_s{seed}_{name}.npy", v)
            print(prompt, seed, "done", flush=True)
    (out / "washout.json").write_text(json.dumps(rows, indent=1))

    cols = ["survival", "window_dist", "hand_contact_frames", "joint_shift_mm", "outside_window_shift_mm", "max_speed", "wrist_jerk", "forearm_len_std_cm", "body_overlap_frames"]
    print("\nmean over %d samples\n%-18s" % (len(PROMPTS) * args.seeds, "strategy") + "".join("%14s" % c[:13] for c in cols))
    for name in ["plain"] + list(STRATEGIES):
        sel = [r for r in rows if r["strategy"] == name]
        print("%-18s" % name + "".join("%14.3f" % np.mean([r.get(c, 0.0) for r in sel]) for c in cols))


if __name__ == "__main__":
    main()
