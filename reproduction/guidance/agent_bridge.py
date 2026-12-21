"""External editor for grab3_run.py when the sampler and the agent live on different machines.

The sampler runs on a GPU host and waits at every denoising step for an editor (see README.md).
This script runs where the agent can reach its API. For one case it starts the sampler over ssh,
then for each step: waits for `ready`, mirrors the step directory locally, runs the agent CLI in
it with the step's prompt, relays preview requests to the sampler, sends back x_prime.npy and
decision.json and creates `reviewed`.

What the sampler asserts but the prompt leaves to the editor is enforced here, not by the agent:
root translation, root orientation and object pose are written back from x_t, as are the
conditioning frames. An unreadable or mis-shaped x_prime.npy falls back to x_t (no edit).

    python reproduction/guidance/agent_bridge.py --host HOST --case s10_flute_pass_1 \
        --tag guidance_l050 --alpha 0.5 --gpu 0
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
SSH = ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=25", "-o", "ControlMaster=auto",
       "-o", "ControlPersist=600", "-o", "ControlPath=~/.ssh/cm-%C"]
FIXED = ("root_xyz", "object_xyz", "object_axis_angle")
# appended to the prompt's scene description when --body-models is given: where the agent finds the body model
BODY_MODEL_NOTE = ("。../body_models/smplx/SMPLX_NEUTRAL.npz 是 SMPL-X neutral 人体模型，当前 Python 环境已安装 smplx 包，"
                   "可用它由姿态做前向运动学得到人体顶点和关节（use_pca=False，flat_hand_mean=True）；"
                   "fk_joints.npy 就是这样算出的，取身体 22 个关节和左右手各 15 个关节，并整体平移使首帧根关节与根部平移重合")


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


class Remote:
    def __init__(self, host: str, repo: str):
        self.host, self.repo = host, repo

    def sh(self, cmd: str, check=True, tries=40) -> str:
        """Run a shell command in the remote repo; retry while the link is down."""
        for i in range(tries):
            p = subprocess.run(SSH + [self.host, f"cd {self.repo} && {cmd}"], capture_output=True, text=True)
            if p.returncode != 255:  # 255 = ssh itself failed
                if check and p.returncode != 0:
                    raise RuntimeError(f"remote failed ({p.returncode}): {cmd}\n{p.stderr[-800:]}")
                return p.stdout
            time.sleep(min(60, 5 * (i + 1)))
        raise RuntimeError("ssh unreachable: " + cmd)

    def rsync(self, src: str, dst: str, pull: bool, tries=40):
        a, b = (f"{self.host}:{self.repo}/{src}", dst) if pull else (src, f"{self.host}:{self.repo}/{dst}")
        for i in range(tries):
            p = subprocess.run(["rsync", "-a", "-e", " ".join(SSH), a, b], capture_output=True, text=True)
            if p.returncode == 0:
                return
            time.sleep(min(60, 5 * (i + 1)))
        raise RuntimeError(f"rsync failed {a} -> {b}: {p.stderr[-400:]}")

    def exists(self, path: str) -> bool:
        return self.sh(f"test -e {shlex.quote(path)} && echo y || echo n").strip() == "y"


def sanitize(step: Path, fk=None, write: bool = True) -> "tuple[np.ndarray, dict]":
    """Turn the agent's x_prime.npy into something the sampler accepts; returns (array, report).
    With `fk` (retarget.BodyFK), an edit that moved the object or the root is retargeted onto the real
    object path first, so the hand-object relation the agent built is kept."""
    a = np.load(step / "x_t.npy", allow_pickle=False)
    info = {"reverted": [], "fallback": None}
    try:
        b = np.load(step / "x_prime.npy", allow_pickle=False)
        if b.dtype != a.dtype or b.shape != a.shape:
            raise ValueError(f"dtype/shape {b.dtype} {b.shape}")
        if not all(np.isfinite(b[k]).all() for k in b.dtype.names):
            raise ValueError("non-finite values")
    except Exception as e:  # no usable edit: hand back the unedited state
        info["fallback"] = str(e)[:200]
        if write:
            np.save(step / "x_prime.npy", a)
        return a, info
    if write:
        np.save(step / "x_prime.agent.npy", b)  # the agent's edit as written, before anything is put back
    b = b.copy()
    moved = any(not np.array_equal(a[k][15:], b[k][15:]) for k in FIXED) or not np.array_equal(
        a["pose_axis_angle"][15:, 0], b["pose_axis_angle"][15:, 0])
    if fk is not None and moved:
        from retarget import retarget
        raw = b
        b, info["retarget"] = retarget(a, raw, dict(np.load(step.parent / "scene.npz")), fk)
        info["agent_change"] = {
            "root_xyz_max_m": round(float(np.abs(raw["root_xyz"][15:] - a["root_xyz"][15:]).max()), 4),
            "object_xyz_max_m": round(float(np.abs(raw["object_xyz"][15:] - a["object_xyz"][15:]).max()), 4),
            "object_rot_max_rad": round(float(np.abs(raw["object_axis_angle"][15:] - a["object_axis_angle"][15:]).max()), 4),
            "root_orient_max_rad": round(float(np.abs(raw["pose_axis_angle"][15:, 0] - a["pose_axis_angle"][15:, 0]).max()), 4),
        }
        delta = np.linalg.norm((b["pose_axis_angle"] - a["pose_axis_angle"]).reshape(len(a), -1), axis=1)
        info["frames_changed"] = int((delta > 1e-7).sum())
        if write:
            np.save(step / "x_prime.npy", b)
        return b, info
    gen = slice(15, None)
    info["agent_change"] = {
        "root_xyz_max_m": round(float(np.abs(b["root_xyz"][gen] - a["root_xyz"][gen]).max()), 4),
        "object_xyz_max_m": round(float(np.abs(b["object_xyz"][gen] - a["object_xyz"][gen]).max()), 4),
        "object_rot_max_rad": round(float(np.abs(b["object_axis_angle"][gen] - a["object_axis_angle"][gen]).max()), 4),
        "root_orient_max_rad": round(float(np.abs(b["pose_axis_angle"][gen, 0] - a["pose_axis_angle"][gen, 0]).max()), 4),
    }
    for k in FIXED:
        if not np.array_equal(a[k], b[k]):
            b[k] = a[k]
            info["reverted"].append(k)
    if not np.array_equal(a["pose_axis_angle"][:, 0], b["pose_axis_angle"][:, 0]):
        b["pose_axis_angle"][:, 0] = a["pose_axis_angle"][:, 0]
        info["reverted"].append("root_orientation")
    ctx = 15
    if not np.array_equal(a[:ctx], b[:ctx]):
        b[:ctx] = a[:ctx]
        info["reverted"].append("conditioning_frames")
    delta = np.linalg.norm((b["pose_axis_angle"] - a["pose_axis_angle"]).reshape(len(a), -1), axis=1)
    info["frames_changed"] = int((delta > 1e-7).sum())
    if write:
        np.save(step / "x_prime.npy", b)
    return b, info


def usage_and_text(events: str):
    usage, text, commands = {}, "", 0
    for line in events.splitlines():
        if not line.startswith("{"):
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        for k, v in (ev.get("usage") or {}).items():
            if isinstance(v, int):
                usage[k] = usage.get(k, 0) + v
        item = ev.get("item") or {}
        if ev.get("type") == "item.completed":
            if item.get("type") == "command_execution":
                commands += 1
            if item.get("type") == "agent_message" and item.get("text"):
                text = item["text"]
    usage["commands"] = commands
    return usage, text


def online() -> bool:
    return subprocess.run(["curl", "-s", "-m", "10", "-o", os.devnull, "https://api.openai.com/v1/models"]).returncode == 0


class Bridge:
    def __init__(self, a):
        self.a = a
        self.r = Remote(a.host, a.remote_repo)
        self.rdir = f"reproduction/grab_denoising/{a.case}/{a.tag}"
        self.ldir = Path(a.local_root).expanduser() / a.tag / a.case
        self.ldir.mkdir(parents=True, exist_ok=True)
        self.log = f"logs/{a.tag}_{a.case}.log"
        self.steps = {int(x) for x in a.steps.split(",") if x}
        self.history = []   # what the editor did in earlier steps of this case, shown to it as previous_steps.json
        self.fk = None
        if a.retarget:
            import sys
            sys.path.insert(0, str(HERE))
            from retarget import BodyFK
            self.fk = BodyFK(Path(a.body_models).expanduser())
        self.codex_home = self.ldir / ".codex_home"
        self.codex_home.mkdir(exist_ok=True)
        auth = Path.home() / ".codex" / "auth.json"
        if auth.exists() and not (self.codex_home / "auth.json").exists():
            shutil.copy(auth, self.codex_home / "auth.json")

    # ---- sampler -------------------------------------------------------------------------
    def start_sampler(self):
        a, r = self.a, self.r
        if r.exists(f"{self.rdir}/final.npy"):
            log("already complete on the sampler host")
            return False
        if self.sampler_state() == "alive":
            log("sampler already running, attaching")
            return True
        env = (f"CUDA_VISIBLE_DEVICES={a.gpu} CASE_NAME={a.case} HOI_GUIDANCE_TAG={a.tag} "
               f"HOI_ALPHA={a.alpha} HOI_BLENDER={shlex.quote(str(HERE / 'blender_headless.sh'))}")
        if a.body_models:
            env += " HOI_SCENE_NOTE=" + shlex.quote(BODY_MODEL_NOTE)
        if a.cases:
            env += f" HOI_CASES={a.cases}"
        if a.edit_space:
            env += f" HOI_EDIT_SPACE={a.edit_space}"
        if a.lookahead:
            env += " HOI_LOOKAHEAD=1"
        if a.refine_steps:
            env += (f" HOI_REFINE_STEPS={a.refine_steps} HOI_REFINE_ITERS={a.refine_iters} HOI_REFINE_KEEP={a.refine_keep}"
                    + (f" HOI_REFINE_JOINTS={a.refine_joints}" if a.refine_joints else ""))
        if a.prompt_template:
            name = Path(a.prompt_template).name
            r.sh("mkdir -p reproduction/guidance/prompts")
            r.rsync(str(Path(a.prompt_template).expanduser()), f"reproduction/guidance/prompts/{name}", pull=False)
            env += f" HOI_PROMPT_TEMPLATE=reproduction/guidance/prompts/{name}"
        cache = f"reproduction/grab_denoising/{a.case}/{a.dno_tag}"
        r.sh(f"mkdir -p {self.rdir} logs && rm -rf {self.rdir}/step_* && "
             f"for f in phase1.pt dno.pt; do [ -f {self.rdir}/$f ] || cp {cache}/$f {self.rdir}/$f 2>/dev/null || true; done && "
             f"source reproduction/guidance/hoi_env.sh && mkdir -p $TMP_DIR && "
             f"(nohup env {env} $HOIPY reproduction/guidance/grab3_run.py > {self.log} 2>&1 & echo $! > {self.rdir}/sampler.pid)")
        log("sampler started on gpu", a.gpu)
        return True

    def sampler_state(self) -> str:
        out = self.r.sh(f"grep -c 'GUIDANCE COMPLETE' {self.log} 2>/dev/null; "
                        f"kill -0 $(cat {self.rdir}/sampler.pid 2>/dev/null) 2>/dev/null && echo alive || echo dead", check=False).split()
        if out and out[0] not in ("0", "alive", "dead"):
            return "complete"
        return out[-1] if out else "dead"

    # ---- one step ------------------------------------------------------------------------
    def relay_previews(self, step: Path, rstep: str, stop: threading.Event, counter: list):
        while not stop.is_set():
            req = step / "preview_request"
            if req.exists() and (step / "x_prime.npy").exists():
                try:
                    a = np.load(step / "x_t.npy", allow_pickle=False)
                    b = np.load(step / "x_prime.npy", allow_pickle=False)
                    if b.dtype != a.dtype or b.shape != a.shape:
                        raise ValueError(f"x_prime.npy must match x_t.npy in shape and dtype, got {b.dtype} {b.shape}")
                    send = step / "x_prime.npy"
                    if self.fk is not None:  # show the agent the motion as the sampler will take it
                        arr, _ = sanitize(step, self.fk, write=False)
                        send = step / ".x_prime.preview.npy"
                        np.save(send, arr)
                    self.r.sh(f"rm -f {rstep}/preview_done")
                    self.r.rsync(str(send), f"{rstep}/x_prime.npy", pull=False)
                    self.r.sh(f"touch {rstep}/preview_request")
                    t0 = time.time()
                    while not self.r.exists(f"{rstep}/preview_done"):
                        if time.time() - t0 > 600:
                            raise TimeoutError("sampler did not render the preview")
                        time.sleep(2)
                    for f in ("candidate.mp4", "candidate_dist.npy", "candidate_fk_joints.npy"):
                        self.r.rsync(f"{rstep}/{f}", str(step / f), pull=True)
                    if self.a.lookahead:
                        for f in ("candidate_lookahead.mp4", "candidate_lookahead.npy", "candidate_lookahead_fk_joints.npy"):
                            self.r.rsync(f"{rstep}/{f}", str(step / f), pull=True)
                    (step / "preview_error.txt").unlink(missing_ok=True)
                    counter[0] += 1
                except Exception as e:
                    (step / "preview_error.txt").write_text(str(e))
                req.unlink(missing_ok=True)
                (step / "preview_done").touch()
            stop.wait(0.5)

    def run_agent(self, step: Path, prompt: str) -> dict:
        a = self.a
        cmd = ["codex", "exec", "-m", a.model, "-c", f"model_reasoning_effort={a.effort}", "-s", "workspace-write",
               "--skip-git-repo-check", "--json", prompt]
        env = dict(os.environ, CODEX_HOME=str(self.codex_home))
        rec = {}
        for attempt in range(1, 4):
            for f in ("x_prime.npy", "preview_request", "preview_done"):
                (step / f).unlink(missing_ok=True)
            t0 = time.time()
            ev_path = step / f"agent_events_{attempt}.jsonl"
            with open(ev_path, "w") as fo, open(step / f"agent_stderr_{attempt}.txt", "w") as fe:
                p = subprocess.Popen(cmd, cwd=step, env=env, stdout=fo, stderr=fe, text=True)
                try:
                    rc = p.wait(timeout=a.step_timeout)
                except subprocess.TimeoutExpired:
                    p.kill(); p.wait(); rc = -9
            out = ev_path.read_text(errors="replace")
            err = (step / f"agent_stderr_{attempt}.txt").read_text(errors="replace")[-1500:]
            usage, text = usage_and_text(out)
            rec = {"attempt": attempt, "returncode": rc, "seconds": round(time.time() - t0, 1), "usage": usage, "message": text}
            if (step / "x_prime.npy").exists():
                return rec
            rec["error"] = err
            log(f"  agent attempt {attempt} produced no x_prime.npy (rc {rc}); {'waiting for network' if not online() else 'retrying'}")
            while not online():
                time.sleep(30)
        return rec

    def handle_step(self, n: int):
        name = f"step_{n:02d}_t{8 - n}"
        rstep, step = f"{self.rdir}/{name}", self.ldir / name
        while not self.r.exists(f"{rstep}/ready"):
            st = self.sampler_state()
            if st != "alive":
                raise RuntimeError(f"sampler {st} before {name} was ready; see {self.log}")
            time.sleep(5)
        if self.r.exists(f"{rstep}/reviewed"):
            log(name, "already reviewed")
            return
        if n not in self.steps:
            self.r.sh(f"cp {rstep}/x_t.npy {rstep}/x_prime.npy && "
                      f"echo '{{\"step\": \"{name}\", \"action\": \"no_edit\", \"review\": \"step not assigned to the editor\"}}' > {rstep}/decision.json && "
                      f"touch {rstep}/reviewed")
            log(name, "passed through")
            return
        step.mkdir(parents=True, exist_ok=True)
        self.r.rsync(f"{rstep}/", str(step) + "/", pull=True)
        self.r.rsync(f"{self.rdir}/scene.npz", str(self.ldir / "scene.npz"), pull=True)
        if self.a.body_models and not (self.ldir / "body_models").exists():
            os.symlink(Path(self.a.body_models).expanduser().resolve(), self.ldir / "body_models")
        prompt = (step / "prompt.txt").read_text(encoding="utf-8")
        # the sampler wrote its own interpreter path; the agent works on this machine
        remote_py = self.r.sh("source reproduction/guidance/hoi_env.sh && echo $HOIPY").strip()
        local_prompt = prompt.replace(shlex.quote(remote_py), shlex.quote(self.a.agent_python)).replace(remote_py, self.a.agent_python)
        local_prompt = local_prompt.replace("[[HOI_EDIT]]", f"{shlex.quote(self.a.agent_python)} {shlex.quote(str(HERE / 'hoi_edit.py'))}")
        (step / "prompt.local.txt").write_text(local_prompt, encoding="utf-8")
        (step / "previous_steps.json").write_text(json.dumps(self.history, ensure_ascii=False, indent=1), encoding="utf-8")
        if (self.ldir / "plan.md").exists():   # the editor's own plan, carried from step to step
            shutil.copy(self.ldir / "plan.md", step / "plan.md")

        stop, previews = threading.Event(), [0]
        th = threading.Thread(target=self.relay_previews, args=(step, rstep, stop, previews), daemon=True)
        th.start()
        rec = self.run_agent(step, local_prompt)
        stop.set()
        th.join()
        if (step / "plan.md").exists():
            shutil.copy(step / "plan.md", self.ldir / "plan.md")

        info = sanitize(step, self.fk)[1] if (step / "x_prime.npy").exists() else {"fallback": "agent wrote no x_prime.npy", "reverted": []}
        if not (step / "x_prime.npy").exists():
            shutil.copy(step / "x_t.npy", step / "x_prime.npy")
        text = ""
        for line in prompt.splitlines():
            if "「" in line and "」" in line:
                text = line.split("「", 1)[1].split("」", 1)[0]
                break
        decision = {"dataset": "GRAB", "text": text, "step": name, "action": "agent_edit" if not info.get("fallback") else "no_edit",
                    "editor": {"model": self.a.model, "reasoning_effort": self.a.effort, "alpha": self.a.alpha},
                    "review": rec.get("message", ""), "previews": previews[0], "bridge": info,
                    "agent": {k: rec.get(k) for k in ("attempt", "returncode", "seconds", "usage", "error") if rec.get(k) is not None}}
        tool = None
        if (step / "tool_decision.json").exists():
            tool = json.loads((step / "tool_decision.json").read_text())
            decision["tool"] = tool
        self.history.append({"step": name, "operation": tool, "note": rec.get("message", "")[:600]})
        (step / "decision.json").write_text(json.dumps(decision, ensure_ascii=False, indent=2), encoding="utf-8")
        self.r.sh(f"rm -f {rstep}/preview_request")
        self.r.rsync(str(step / "x_prime.npy"), f"{rstep}/x_prime.npy", pull=False)
        self.r.rsync(str(step / "decision.json"), f"{rstep}/decision.json", pull=False)
        self.r.sh(f"touch {rstep}/reviewed")
        u = rec.get("usage", {})
        log(f"{name}: tool {tool and (tool['action'], tool.get('hand'), tool.get('frames_1based'), tool.get('cap_deg'))}")
        log(f"{name}: {rec.get('seconds')}s, in {u.get('input_tokens', 0)} out {u.get('output_tokens', 0)} tok, "
            f"{u.get('commands', 0)} cmds, {previews[0]} previews, frames changed {info.get('frames_changed')}, "
            f"reverted {info.get('reverted')}, fallback {info.get('fallback')}")

    def run(self):
        log(f"case {self.a.case} tag {self.a.tag} alpha {self.a.alpha}")
        if self.start_sampler():
            for n in range(1, 9):
                self.handle_step(n)
            t0 = time.time()
            while self.sampler_state() == "alive" and time.time() - t0 < 900:
                time.sleep(5)
        st = self.sampler_state()
        if st != "complete" and not self.r.exists(f"{self.rdir}/final.npy"):
            raise RuntimeError(f"sampler ended as {st}")
        for f in ("final.npy", "baseline.npy", "guided.mp4", "baseline.mp4", "guided_dist.npy", "baseline_dist.npy"):
            self.r.rsync(f"{self.rdir}/{f}", str(self.ldir / f), pull=True)
        log("case complete")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", required=True)
    ap.add_argument("--remote-repo", default="work/hoidini_repo")
    ap.add_argument("--case", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--alpha", type=float, required=True)
    ap.add_argument("--gpu", default="0")
    ap.add_argument("--dno-tag", default="guidance_dno", help="tag whose phase1.pt/dno.pt are reused")
    ap.add_argument("--local-root", default="~/ein_kerem_runs")
    ap.add_argument("--agent-python", default=str(Path("~/ein_kerem_runs/agent_env/bin/python").expanduser()))
    ap.add_argument("--body-models", default=None,
                    help="local directory holding smplx/SMPLX_NEUTRAL.npz; linked next to scene.npz and described in the prompt")
    ap.add_argument("--lookahead", action="store_true", help="give the editor the outcome of the remaining steps (HOI_LOOKAHEAD)")
    ap.add_argument("--refine-steps", default="", help="steps after whose edit the sampler runs its contact stage on x_t (HOI_REFINE_STEPS)")
    ap.add_argument("--refine-joints", default="", help="joints the contact stage may move, e.g. 18-51 (HOI_REFINE_JOINTS)")
    ap.add_argument("--refine-iters", type=int, default=30)
    ap.add_argument("--refine-keep", type=float, default=0.0)
    ap.add_argument("--cases", default=None, help="case list file name under grab_denoising (sets HOI_CASES)")
    ap.add_argument("--edit-space", default=None, choices=["xt", "x0"])
    ap.add_argument("--prompt-template", default=None, help="local prompt template; [[HOI_EDIT]] becomes the tool command")
    ap.add_argument("--steps", default="1,2,3,4,5,6,7,8", help="denoising steps the agent edits; the others pass through")
    ap.add_argument("--retarget", action="store_true",
                    help="retarget edits that move the object or root onto the real object path (needs --body-models)")
    ap.add_argument("--model", default="gpt-6.3-astra")
    ap.add_argument("--effort", default="low")
    ap.add_argument("--step-timeout", type=int, default=2400)
    Bridge(ap.parse_args()).run()


if __name__ == "__main__":
    main()
