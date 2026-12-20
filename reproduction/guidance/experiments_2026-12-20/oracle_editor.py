"""Scripted editor for a sanity check: at the chosen steps hand back the baseline's own final arm/body
rotations (a perfect, self-consistent 'edit'); at other steps hand back x_t unchanged."""
import sys, time, json, shutil, numpy as np
from pathlib import Path
case_dir, target, steps = Path(sys.argv[1]), np.load(sys.argv[2]), set(int(s) for s in sys.argv[3].split(",") if s)
t0=time.time()
while time.time()-t0<900 and not (case_dir/"final.npy").exists():
    for ready in case_dir.glob("step_*/ready"):
        d=ready.parent
        if (d/"reviewed").exists() or not (d/"x_t.npy").exists(): continue
        a=np.load(d/"x_t.npy"); b=a.copy(); n=int(d.name.split("_")[1])
        if n in steps: b["pose_axis_angle"][15:,1:]=target["pose_axis_angle"][15:,1:]
        np.save(d/"x_prime.npy",b); (d/"decision.json").write_text(json.dumps({"action":"oracle" if n in steps else "noop"})); (d/"reviewed").touch()
    time.sleep(0.3)
