"""Agent implementations.

`CommandAgent` is the real one: it hands the step to an external coding-agent CLI
through a workspace directory, so the model/vendor is a command-line choice and
swapping it (the "change the agent's model" ablation) needs no code change.
"""
from __future__ import annotations

import json
import shutil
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
{extra}"""

TOOLS_NOTE = """
tools.py in this directory already implements the measurements and smooth edits you
are likely to need. Start with `python3 tools.py summary`, read its docstring for the
editing helpers, and prefer them over writing code from scratch. Aim to finish in at
most {max_commands} shell commands.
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
        tools_file: "Optional[str | Path]" = None,
        max_commands: int = 4,
    ):
        self.command = list(command)
        self.workdir = Path(workdir) if workdir else None
        self.timeout = timeout
        # visibility ablations
        self.show_instruction = show_instruction
        self.show_condition = show_condition
        self.show_step = show_step
        # optional helper module copied into each workspace as tools.py
        self.tools_file = Path(tools_file) if tools_file else None
        self.max_commands = max_commands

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
        extra = ""
        if self.tools_file is not None:
            shutil.copy(self.tools_file, ws / "tools.py")
            extra = TOOLS_NOTE.format(max_commands=self.max_commands)
        (ws / TASK_FILE).write_text(
            TASK_TEMPLATE.format(
                state_in=STATE_IN,
                state_out=STATE_OUT,
                notes_out=NOTES_OUT,
                layout=ctx.layout or "(not described)",
                step=step,
                num_steps=num_steps,
                instruction=instruction,
                extra=extra,
            )
        )
        proc = subprocess.run(self.command, cwd=ws, capture_output=True, text=True, timeout=self.timeout)
        record: Dict[str, Any] = {"workspace": str(ws), "returncode": proc.returncode}
        usage = _usage_from_jsonl(proc.stdout)
        if usage:
            record["usage"] = usage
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


def _usage_from_jsonl(stdout: str) -> Dict[str, int]:
    """Sum token usage and count shell commands from a JSONL event stream (e.g. `codex exec --json`)."""
    total: Dict[str, int] = {}
    for line in stdout.splitlines():
        if not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        for k, v in (ev.get("usage") or {}).items():
            if isinstance(v, int):
                total[k] = total.get(k, 0) + v
        if ev.get("type") == "item.completed" and (ev.get("item") or {}).get("type") == "command_execution":
            total["commands"] = total.get("commands", 0) + 1
    return total


class ViewAgent:
    """Shows the inner agent a converted view of the state (e.g. de-normalised joints)
    and converts its revision back."""

    def __init__(self, inner, to_view, from_view):
        self.inner, self.to_view, self.from_view = inner, to_view, from_view

    def revise(self, ctx: StepContext) -> Revision:
        view = self.to_view(ctx.x_t)
        rev = self.inner.revise(StepContext(ctx.instruction, ctx.condition, ctx.step, ctx.num_steps, view, ctx.layout))
        if np.array_equal(np.asarray(rev.x_t), view):
            return Revision(ctx.x_t, rev.record)  # untouched: avoid round-trip error
        return Revision(self.from_view(np.asarray(rev.x_t, dtype=view.dtype)), rev.record)
