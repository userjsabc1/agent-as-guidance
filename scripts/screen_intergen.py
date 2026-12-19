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

# (prompt, does the instruction require hand contact)
PROMPTS = [
    ("two people high five each other", True),
    ("two people shake hands", True),
    ("one person punches the other in the chest", False),
    ("one person kicks the other person", False),
    ("two people hug each other", False),
    ("one person pushes the other person away", False),
    ("one person helps the other stand up from the ground", True),
    ("two people dance together holding hands", True),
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
    for pi, (prompt, needs_contact) in enumerate(PROMPTS):
        gen.set_prompt(prompt)
        for seed in range(args.seeds):
            x = guided_sample_x0(gen.predict_x0, gen.step_from_x0, gen.init_noise(args.frames, seed), gen.num_steps, None, prompt)
            v = gen.to_agent(x)
            np.save(out / f"p{pi}_s{seed}.npy", v)
            m = tools.metrics(v)
            errors = []
            if needs_contact and m["hand_contact_frames"] < 3:
                errors.append("missing_contact")
            if m["body_overlap_frames"] > 0:
                errors.append("body_overlap")
            if m["floor_pen_frames"] > 0:
                errors.append("floor_penetration")
            rows.append({"prompt": prompt, "prompt_id": pi, "seed": seed, "needs_contact": needs_contact, "errors": errors, **m})
            print(pi, seed, errors, "hand_min %.3f contact %d overlap %d" % (m["hand_min"], m["hand_contact_frames"], m["body_overlap_frames"]), "|", prompt, flush=True)
    (out / "screen.json").write_text(json.dumps(rows, indent=1))
    print("with error:", sum(1 for r in rows if r["errors"]), "/", len(rows))


if __name__ == "__main__":
    main()
