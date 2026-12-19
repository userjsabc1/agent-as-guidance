# ein_kerem

Agent as Guidance: training-free correction of interaction motion diffusion.
A coding agent inspects and revises the sampler state at each denoising step;
generator weights, sampler and step count stay as released. Proposal: [docs/proposal.md](docs/proposal.md).

```
x_t --agent revises--> x_t' --denoise one step--> x_{t-1}
```

## Layout

| Path | What |
| --- | --- |
| `agent_guidance/core.py` | `guided_sample` loop, `Schedule` (which steps the agent touches), `revise_final` (final-output-only control) |
| `agent_guidance/agents.py` | `CommandAgent` (external coding-agent CLI through a per-step workspace), `NoOpAgent` |
| `agent_guidance/trace.py` | JSONL record per motion: step, frames/dims changed, delta norm, agent notes, seconds |
| `baselines/` | One adapter per generator, exposing `denoise_step(x, step)`; see [baselines/README.md](baselines/README.md) |
| `docs/` | Proposal, experiment plan, resource plan, pilot findings |
| `baselines/intergen_tools.py` | Measurement/edit helpers handed to the agent as `tools.py` |
| `baselines/serve.py`, `agent_guidance/remote.py` | Run the generator on a remote GPU over ssh |
| `scripts/run_intergen.py` | Plain vs agent-guided sampling for one prompt |
| `third_party/`, `data/`, `checkpoints/`, `outputs/` | Git-ignored: upstream repos, datasets, weights, results |

## Use

```python
from agent_guidance import CommandAgent, Schedule, TraceWriter, guided_sample

agent = CommandAgent(["<coding-agent-cli>", "...", "Follow TASK.md"], workdir="outputs/run0/sample0")
with TraceWriter("outputs/run0/sample0/trace.jsonl") as trace:
    x_0 = guided_sample(denoise_step, x_T, num_steps, agent, instruction,
                        condition={"object_points": pts}, layout="[1, T, D]: ...",
                        schedule=Schedule(), trace=trace)
```

`agent=None` runs plain sampling through the same loop. `Schedule(first, last, every)` covers the
intervention-range ablation; `CommandAgent(show_instruction=…, show_condition=…, show_step=…)` covers
the visibility ablation; changing the command swaps the agent model.

## Dev

```bash
pip install -e '.[dev]' && pytest
```
