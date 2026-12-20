"""Run plain vs agent-guided InterGen sampling for one prompt, generator on a remote GPU.

    CODEX_API_KEY=... python3 scripts/run_intergen.py --host HOST --remote-dir work \
        --prompt "two people shake hands" --out outputs/pilot0 --every 5
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from agent_guidance import CommandAgent, Schedule, TraceWriter, ViewAgent, guided_sample_x0, revise_final  # noqa: E402
from agent_guidance.remote import RemoteGenerator  # noqa: E402
from baselines.intergen import LAYOUT  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", required=True)
    ap.add_argument("--remote-dir", default="work")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--frames", type=int, default=210)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="gpt-6.3-astra")
    ap.add_argument("--first", type=float, default=0.1)
    ap.add_argument("--last", type=float, default=1.0)
    ap.add_argument("--every", type=int, default=5)
    ap.add_argument("--no-tools", action="store_true")
    ap.add_argument("--blend", type=float, default=0.0, help="a in x <- a*x + (1-a)*x_agent; 0 = use the agent edit as is")
    ap.add_argument("--final-only", action="store_true", help="control: agent edits the finished sample once")
    ap.add_argument("--max-commands", type=int, default=4)
    ap.add_argument("--reasoning", default=None, help="codex model_reasoning_effort, e.g. low/medium/high")
    args = ap.parse_args()

    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    gen = RemoteGenerator(
        ["ssh", "-o", "BatchMode=yes", args.host,
         f"cd {args.remote_dir} && .venv/bin/python -m baselines.serve intergen third_party/InterGen checkpoints/intergen.ckpt {args.device}"]
    )
    gen.set_prompt(args.prompt)
    x_T = gen.init_noise(args.frames, args.seed)
    n = gen.num_steps

    plain = guided_sample_x0(gen.predict_x0, gen.step_from_x0, x_T, n, None, args.prompt)
    np.save(out / "plain.npy", gen.to_agent(plain))

    codex_home = out / "codex_home"
    codex_home.mkdir(exist_ok=True)
    # seed the isolated CODEX_HOME with existing credentials so the agent can authenticate
    src_home = Path(os.environ.get("CODEX_HOME_SRC", Path.home() / ".codex"))
    for name in ("auth.json", "config.toml"):
        f = src_home / name
        if f.exists() and not (codex_home / name).exists():
            (codex_home / name).write_bytes(f.read_bytes())
    os.environ["CODEX_HOME"] = str(codex_home)
    codex_cmd = ["codex", "exec", "-m", args.model, "-s", "workspace-write", "--skip-git-repo-check", "--json"]
    if args.reasoning:
        codex_cmd += ["-c", f"model_reasoning_effort={args.reasoning}"]
    codex_cmd += ["Follow the instructions in TASK.md in this directory. Use python3 (numpy is installed)."]
    inner = CommandAgent(
        codex_cmd,
        workdir=out / "steps",
        tools_file=None if args.no_tools else ROOT / "baselines" / "intergen_tools.py",
        max_commands=args.max_commands,
    )
    agent = ViewAgent(inner, gen.to_agent, gen.from_agent)
    t0 = time.time()
    meta = {"prompt": args.prompt, "seed": args.seed, "model": args.model,
            "mode": "final_only" if args.final_only else "guided", "every": args.every, "reasoning": args.reasoning, "blend": args.blend}
    with TraceWriter(out / "trace.jsonl", meta) as tr:
        if args.final_only:
            guided = revise_final(plain, agent, args.prompt, layout=LAYOUT, trace=tr)
        else:
            guided = guided_sample_x0(gen.predict_x0, gen.step_from_x0, x_T, n, agent, args.prompt, layout=LAYOUT,
                                      schedule=Schedule(args.first, args.last, args.every), trace=tr, blend=args.blend)
    np.save(out / "guided.npy", gen.to_agent(guided))
    gen.close()

    rows = [json.loads(l) for l in (out / "trace.jsonl").read_text().splitlines()][1:]
    tot = {}
    for r in rows:
        for k, v in (r["agent"].get("usage") or {}).items():
            tot[k] = tot.get(k, 0) + v
    print(json.dumps({"agent_calls": len(rows), "seconds": round(time.time() - t0), "usage_total": tot,
                      "errors": sum(1 for r in rows if "error" in r["agent"])}, indent=1))
    for r in rows:
        notes = r["agent"].get("notes") or {}
        print("step", r["step"], "| frames changed", len(r["frames_changed"]), "| delta", round(r["delta_l2"], 2), "|", r["seconds"], "s |",
              str(notes.get("judgement", r["agent"].get("error", "")))[:160].replace("\n", " "))


if __name__ == "__main__":
    main()
