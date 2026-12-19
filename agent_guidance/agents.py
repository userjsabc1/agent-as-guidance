"""Agent implementations.

`CommandAgent` is the real one: it hands the step to an external coding-agent CLI
through a workspace directory, so the model/vendor is a command-line choice and
swapping it (the "change the agent's model" ablation) needs no code change.
"""
from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

import numpy as np

from .core import Revision, StepContext

TASK_FILE = "TASK.md"
STATE_IN = "x_t.npy"
STATE_OUT = "x_t_revised.npy"
NOTES_OUT = "notes.json"

TASK_TEMPLATE = """\
You are correcting one intermediate state of a diffusion sampler that generates an
interaction motion. Files in this directory:

- {state_in}: the current state, a numpy array. Layout: {layout}
- context.json: the text instruction, the denoising step ({step} of {num_steps}, counting
  down to 0; higher = noisier) and the names of the condition arrays
- cond_*.npy: task conditions (object geometry, scene, initial state), if any

Instruction for the motion: "{instruction}"

Inspect the state (write and run code to measure distances, contact, penetration,
timing — whatever you judge relevant), decide whether the interaction matches the
instruction, and fix what does not. Then write:

- {state_out}: the revised state, same shape and dtype as the input
- {notes_out}: JSON with keys "checked" (what you measured), "judgement" (what is wrong,
  or "ok"), "edits" (what you changed and why)

If nothing needs fixing, save the input unchanged.
"""


class NoOpAgent:
    """Returns the state untouched; for checking the loop reproduces plain sampling."""

    def revise(self, ctx: StepContext) -> Revision:
        return Revision(ctx.x_t, {"judgement": "noop"})


class CommandAgent:
    """Runs `command` (argv list) with cwd set to a per-step workspace.

    The command is expected to read TASK.md and write x_t_revised.npy + notes.json.
    Example: CommandAgent(["codex", "exec", "--full-auto", "Follow TASK.md"]).
    """

    def __init__(
        self,
        command: Sequence[str],
        workdir: "Optional[str | Path]" = None,
        timeout: float = 600.0,
        show_instruction: bool = True,
        show_condition: bool = True,
        show_step: bool = True,
    ):
        self.command = list(command)
        self.workdir = Path(workdir) if workdir else None
        self.timeout = timeout
        # visibility ablations
        self.show_instruction = show_instruction
        self.show_condition = show_condition
        self.show_step = show_step

    def revise(self, ctx: StepContext) -> Revision:
        ws = self._workspace(ctx)
        np.save(ws / STATE_IN, ctx.x_t)
        cond_names = []
        if self.show_condition:
            for name, value in ctx.condition.items():
                np.save(ws / f"cond_{name}.npy", np.asarray(value))
                cond_names.append(name)
        step = ctx.step if self.show_step else "hidden"
        num_steps = ctx.num_steps if self.show_step else "hidden"
        instruction = ctx.instruction if self.show_instruction else "(not provided)"
        (ws / "context.json").write_text(
            json.dumps(
                {"instruction": instruction, "step": step, "num_steps": num_steps, "conditions": cond_names},
                ensure_ascii=False,
                indent=2,
            )
        )
        (ws / TASK_FILE).write_text(
            TASK_TEMPLATE.format(
                state_in=STATE_IN,
                state_out=STATE_OUT,
                notes_out=NOTES_OUT,
                layout=ctx.layout or "(not described)",
                step=step,
                num_steps=num_steps,
                instruction=instruction,
            )
        )
        proc = subprocess.run(self.command, cwd=ws, capture_output=True, text=True, timeout=self.timeout)
        record: Dict[str, Any] = {"workspace": str(ws), "returncode": proc.returncode}
        out = ws / STATE_OUT
        if proc.returncode != 0 or not out.exists():
            # A failed agent call must not corrupt the sample: fall back to the unrevised state.
            record["error"] = (proc.stderr or proc.stdout)[-2000:]
            return Revision(ctx.x_t, record)
        notes = ws / NOTES_OUT
        if notes.exists():
            try:
                record["notes"] = json.loads(notes.read_text())
            except json.JSONDecodeError:
                record["notes_raw"] = notes.read_text()[-2000:]
        return Revision(np.load(out, allow_pickle=False), record)

    def _workspace(self, ctx: StepContext) -> Path:
        if self.workdir is None:
            return Path(tempfile.mkdtemp(prefix="agent_step_"))
        ws = self.workdir / f"step_{ctx.step:04d}"
        ws.mkdir(parents=True, exist_ok=True)
        return ws
