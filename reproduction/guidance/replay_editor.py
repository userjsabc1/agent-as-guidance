"""Replays recorded editor decisions with the original fixed-operation scripts (liveflute.py,
pyramid_review.py, grab_bottle_review.py). No agent calls: the operation and its parameters for each
step come from a JSON file, the scripts compute the edit from the current state exactly as they did live."""
import sys, json, time, subprocess
from pathlib import Path
case_dir, case, rec = Path(sys.argv[1]), sys.argv[2], json.load(open(sys.argv[3]))[sys.argv[2]]
py = sys.executable; t0 = time.time()
def wait(p, secs=300):
    t = time.time()
    while not p.exists():
        if time.time() - t > secs: raise TimeoutError(str(p))
        time.sleep(0.2)
while time.time() - t0 < 1500 and not (case_dir / "final.npy").exists():
    for ready in sorted(case_dir.glob("step_*/ready")):
        d = ready.parent
        if (d / "reviewed").exists() or (d / ".replayed").exists(): continue
        n = int(d.name.split("_")[1]); cmd = [py] + [x.replace("{step}", str(d)) for x in rec[n - 1]]
        (d / ".replayed").touch()
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0 or not (d / "x_prime.npy").exists():
            print("FAILED", d.name, r.stderr[-600:], flush=True); raise SystemExit(1)
        script = Path(cmd[1]).name
        if (d / "preview_request").exists():          # flute / pyramid scripts ask for a preview, then accept
            wait(d / "preview_done")
            acc = [py, cmd[1], str(d), "accept"] + (["replay"] if script == "liveflute.py" else [])
            r2 = subprocess.run(acc, capture_output=True, text=True)
            if r2.returncode != 0: print("ACCEPT FAILED", d.name, r2.stderr[-400:], flush=True)
        if not (d / "reviewed").exists(): (d / "reviewed").touch()
        print("replayed", d.name, " ".join(cmd[2 + 1:])[:80], flush=True)
    time.sleep(0.3)
