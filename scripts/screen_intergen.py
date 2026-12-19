"""Plain InterGen sampling over prompts x seeds, with interaction metrics, to pick
samples that actually contain an error worth fixing. Runs on the GPU machine.

    python -m scripts.screen_intergen --out outputs/screen0 --seeds 3
"""
import argparse
import json
from pathlib import Path

import numpy as np

from agent_guidance import guided_sample_x0
from baselines import intergen_tools as tools
from baselines.intergen import InterGenAdapter

# (prompt, required contact as (source joints, target joints), or None)
H, T, F, B = tools.HANDS, tools.TORSO, tools.FEET, tools.BODY
PROMPTS = [
    ("two people high five each other", (H, H)),
    ("two people shake hands", (H, H)),
    ("one person punches the other in the chest", (H, T)),
    ("one person kicks the other person", (F, B)),
    ("two people hug each other", (H, T)),
    ("one person pushes the other person away", (H, T)),
    ("one person helps the other stand up from the ground", (H, H)),
    ("two people dance together holding hands", (H, H)),
]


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
    rows = []
    for pi, (prompt, spec) in enumerate(PROMPTS):
        gen.set_prompt(prompt)
        for seed in range(args.seeds):
            x = guided_sample_x0(gen.predict_x0, gen.step_from_x0, gen.init_noise(args.frames, seed), gen.num_steps, None, prompt)
            v = gen.to_agent(x)
            np.save(out / f"p{pi}_s{seed}.npy", v)
            m = tools.metrics(v)
            errors = []
            cf, cmin = tools.contact_frames(v, *spec) if spec else (None, None)
            m["req_contact_frames"], m["req_contact_min"] = cf, cmin
            if spec and cf < 3:
                errors.append("missing_contact")
            if m["body_overlap_frames"] > 0:
                errors.append("body_overlap")
            if m["floor_pen_frames"] > 0:
                errors.append("floor_penetration")
            rows.append({"prompt": prompt, "prompt_id": pi, "seed": seed, "contact_spec": [list(x) for x in spec] if spec else None, "errors": errors, **m})
            print(pi, seed, errors, "req_min %.3f req_contact %s overlap %d" % (cmin if cmin is not None else -1, cf, m["body_overlap_frames"]), "|", prompt, flush=True)
    (out / "screen.json").write_text(json.dumps(rows, indent=1))
    print("with error:", sum(1 for r in rows if r["errors"]), "/", len(rows))


if __name__ == "__main__":
    main()
