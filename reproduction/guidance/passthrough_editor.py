import sys, time, json, shutil
from pathlib import Path
root, tag = Path(sys.argv[1]), sys.argv[2]
print("dummy editor", root, tag, flush=True)
while not (root/("_stop_"+tag)).exists():
    for ready in root.glob("*/"+tag+"/step_*/ready"):
        d = ready.parent
        if (d/"reviewed").exists() or not (d/"x_t.npy").exists(): continue
        shutil.copy(d/"x_t.npy", d/"x_prime.npy")
        (d/"decision.json").write_text(json.dumps({"action":"noop","review":"passthrough editor"}))
        (d/"reviewed").touch(); print("handled", d, flush=True)
    time.sleep(1)
