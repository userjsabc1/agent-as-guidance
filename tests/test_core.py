import json
import sys

import numpy as np
import pytest

from agent_guidance import CommandAgent, NoOpAgent, Revision, Schedule, TraceWriter, guided_sample, revise_final


def toy_denoise(x, step):
    return x * 0.5


def test_noop_agent_matches_plain_sampling():
    x_T = np.random.default_rng(0).normal(size=(1, 8, 4)).astype(np.float32)
    plain = guided_sample(toy_denoise, x_T, 5, None, "")
    guided = guided_sample(toy_denoise, x_T, 5, NoOpAgent(), "pick up the cup")
    np.testing.assert_array_equal(plain, guided)


class ZeroFrame:
    def __init__(self):
        self.steps = []

    def revise(self, ctx):
        self.steps.append(ctx.step)
        x = ctx.x_t.copy()
        x[:, 2, 1] = 0.0
        return Revision(x, {"judgement": "frame 2 off"})


def test_schedule_and_trace(tmp_path):
    x_T = np.ones((1, 8, 4), dtype=np.float32)
    agent = ZeroFrame()
    with TraceWriter(tmp_path / "t.jsonl", {"task": "toy"}) as tr:
        out = guided_sample(toy_denoise, x_T, 10, agent, "x", schedule=Schedule(first=0.5, last=1.0, every=2), trace=tr)
    # done = 9 - step; active when done >= 4.5 and done even -> done 6, 8 -> steps 3, 1
    assert agent.steps == [3, 1]
    assert out[0, 2, 1] == 0.0 and out[0, 0, 0] > 0
    rows = [json.loads(line) for line in (tmp_path / "t.jsonl").read_text().splitlines()]
    assert rows[0]["type"] == "meta" and [r["step"] for r in rows[1:]] == [3, 1]
    assert rows[1]["frames_changed"] == [2] and rows[1]["dims_changed"] == [1]


def test_shape_mismatch_rejected():
    class Bad:
        def revise(self, ctx):
            return Revision(ctx.x_t[:, :-1])

    with pytest.raises(ValueError):
        guided_sample(toy_denoise, np.ones((1, 8, 4)), 3, Bad(), "x")


def test_revise_final():
    out = revise_final(np.ones((1, 8, 4), dtype=np.float32), ZeroFrame(), "x")
    assert out[0, 2, 1] == 0.0


def test_command_agent_roundtrip_and_failure(tmp_path):
    script = (
        "import numpy as np, json;"
        "x = np.load('x_t.npy'); x[..., 0] = 7;"
        "np.save('x_t_revised.npy', x);"
        "json.dump({'judgement': 'fixed'}, open('notes.json', 'w'))"
    )
    agent = CommandAgent([sys.executable, "-c", script], workdir=tmp_path / "ok")
    out = guided_sample(toy_denoise, np.ones((1, 4, 3), dtype=np.float32), 1, agent, "x", {"obj": np.zeros(3)})
    assert np.allclose(out[..., 0], 3.5)
    assert (tmp_path / "ok" / "step_0000" / "cond_obj.npy").exists()

    failing = CommandAgent([sys.executable, "-c", "raise SystemExit(1)"], workdir=tmp_path / "bad")
    out = guided_sample(toy_denoise, np.ones((1, 4, 3), dtype=np.float32), 1, failing, "x")
    assert np.allclose(out, 0.5)  # falls back to the unrevised state
