"""Agent-as-guidance sampling loop.

    x_t --agent revises--> x_t' --denoise one step--> x_{t-1}

The loop is generator-agnostic: a baseline adapter supplies `denoise_step`, the
agent only ever sees numpy arrays. Generator weights, sampler and step count are
whatever the adapter uses for plain sampling.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional, Protocol, Sequence, Tuple

import numpy as np

from .trace import TraceWriter

# denoise_step(x, step_index) -> next state. step_index counts down: K-1 ... 0.
DenoiseStep = Callable[[np.ndarray, int], np.ndarray]


@dataclass
class StepContext:
    """What the agent is handed at one denoising step."""

    instruction: str
    condition: Dict[str, Any]  # object geometry / scene / initial state, task-specific
    step: int  # current step index, counts down to 0
    num_steps: int
    x_t: np.ndarray
    layout: str = ""  # human-readable description of the state array's axes and dims


@dataclass
class Revision:
    x_t: np.ndarray
    record: Dict[str, Any] = field(default_factory=dict)  # what the agent read / computed / decided


class Agent(Protocol):
    def revise(self, ctx: StepContext) -> Revision: ...


@dataclass(frozen=True)
class Schedule:
    """Which steps the agent intervenes on (the intervention-range ablation).

    `first`/`last` are fractions of the trajectory measured from the noisy end:
    (0.0, 1.0) = every step, (0.0, 0.5) = early half only, (0.5, 1.0) = late half only.
    """

    first: float = 0.0
    last: float = 1.0
    every: int = 1

    def active(self, step: int, num_steps: int) -> bool:
        done = num_steps - 1 - step  # steps already taken
        progress = done / max(num_steps - 1, 1)
        return self.first <= progress <= self.last and done % self.every == 0


def guided_sample(
    denoise_step: DenoiseStep,
    x_T: np.ndarray,
    num_steps: int,
    agent: Optional[Agent],
    instruction: str,
    condition: Optional[Dict[str, Any]] = None,
    layout: str = "",
    schedule: Schedule = Schedule(),
    trace: Optional[TraceWriter] = None,
    blend: float = 0.0,
) -> np.ndarray:
    """Run the sampler, letting `agent` revise the state before each scheduled step.

    `agent=None` is plain sampling through the same code path.
    `blend` = a in  x <- a * x + (1 - a) * x_agent : the fraction of the sampler's own
    state that is kept. 0 uses the agent's edit as is.
    """
    x = np.asarray(x_T)
    for step in range(num_steps - 1, -1, -1):
        if agent is not None and schedule.active(step, num_steps):
            ctx = StepContext(instruction, condition or {}, step, num_steps, x.copy(), layout)
            t0 = time.time()
            rev = agent.revise(ctx)
            x_new = _checked(rev.x_t, x)
            if trace is not None:
                trace.log_step(step, x, x_new, rev.record, time.time() - t0)
            x = _blend(x, x_new, blend)
        x = np.asarray(denoise_step(x, step))
    return x


def guided_sample_x0(
    predict_x0: Callable[[np.ndarray, int], np.ndarray],
    step_from_x0: Callable[[np.ndarray, np.ndarray, int], np.ndarray],
    x_T: np.ndarray,
    num_steps: int,
    agent: Optional[Agent],
    instruction: str,
    condition: Optional[Dict[str, Any]] = None,
    layout: str = "",
    schedule: Schedule = Schedule(),
    trace: Optional[TraceWriter] = None,
    keep_eps: bool = False,
    blend: float = 0.0,
) -> np.ndarray:
    """Variant for x0-prediction generators: the agent revises the predicted clean
    motion x0_hat (readable from the first step), and the sampler steps from the
    revised prediction:  x_t -> x0_hat --agent--> x0_hat' -> x_{t-1}.

    `keep_eps`: step with the model's own noise estimate (from the unrevised x0_hat)
    instead of re-deriving it from the revised one. Re-deriving cancels most of the
    edit in a deterministic sampler; `step_from_x0` must then accept a 4th argument.
    """
    x = np.asarray(x_T)
    for step in range(num_steps - 1, -1, -1):
        x0 = x0_model = np.asarray(predict_x0(x, step))
        if agent is not None and schedule.active(step, num_steps):
            ctx = StepContext(instruction, condition or {}, step, num_steps, x0.copy(), layout)
            t0 = time.time()
            rev = agent.revise(ctx)
            x0_new = _checked(rev.x_t, x0)
            if trace is not None:
                trace.log_step(step, x0, x0_new, rev.record, time.time() - t0)
            x0 = _blend(x0, x0_new, blend)
        if keep_eps and x0 is not x0_model:
            x = np.asarray(step_from_x0(x, x0, step, x0_model))
        else:
            x = np.asarray(step_from_x0(x, x0, step))
    return x


def revise_final(
    x_0: np.ndarray,
    agent: Agent,
    instruction: str,
    condition: Optional[Dict[str, Any]] = None,
    layout: str = "",
    trace: Optional[TraceWriter] = None,
) -> np.ndarray:
    """Control setting: the agent only corrects the finished sample."""
    ctx = StepContext(instruction, condition or {}, -1, 0, x_0.copy(), layout)
    t0 = time.time()
    rev = agent.revise(ctx)
    x_new = _checked(rev.x_t, x_0)
    if trace is not None:
        trace.log_step(-1, x_0, x_new, rev.record, time.time() - t0)
    return x_new


def _blend(x_old: np.ndarray, x_agent: np.ndarray, a: float) -> np.ndarray:
    """a * x_old + (1 - a) * x_agent; a=0 returns the agent's edit unchanged."""
    if not 0.0 <= a <= 1.0:
        raise ValueError(f"blend must be in [0, 1], got {a}")
    if a == 0.0:
        return x_agent
    return (a * x_old + (1.0 - a) * x_agent).astype(x_old.dtype)


def _checked(x_new: Any, x_old: np.ndarray) -> np.ndarray:
    x_new = np.asarray(x_new, dtype=x_old.dtype)
    if x_new.shape != x_old.shape:
        raise ValueError(f"agent returned shape {x_new.shape}, expected {x_old.shape}")
    if not np.isfinite(x_new).all():
        raise ValueError("agent returned non-finite values")
    return x_new


def changed_region(x_old: np.ndarray, x_new: np.ndarray, tol: float = 1e-8) -> Tuple[Sequence[int], Sequence[int]]:
    """Frames (second-to-last axis) and dims (last axis) the agent touched."""
    diff = np.abs(x_new - x_old) > tol
    other = tuple(range(diff.ndim - 2))
    frames = np.nonzero(diff.any(axis=other + (diff.ndim - 1,)))[0].tolist()
    dims = np.nonzero(diff.any(axis=other + (diff.ndim - 2,)))[0].tolist()
    return frames, dims
