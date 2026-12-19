"""Blind human evaluation harness for the guided-vs-baseline comparison.

At n~15 this is the decisive instrument: FID needs hundreds of samples to be stable,
but a rater can judge each clip. This script renders every clip under a random blind
id, seals the key in a separate file, and writes an empty ratings sheet in shuffled
order. After a human fills the sheet, `--aggregate` unblinds and compares settings.

Build the set (reads a spec of settings -> run dirs):

    python3 scripts/blind_eval.py build --out eval/round1 \
        --item plain   outputs/hug_g_s1/plain.npy  \
        --item guided  outputs/hug_g_s1/guided.npy \
        --item final   outputs/hug_f_s1/guided.npy \
        --tag hug_s1

Then open eval/round1/clips/*.gif, fill eval/round1/ratings.csv, and:

    python3 scripts/blind_eval.py aggregate --out eval/round1
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baselines import render  # noqa: E402

RATING_FIELDS = ["clip_id", "completed_0_1", "natural_1_5", "penetration_0_1", "notes"]
GUIDE = {
    "completed_0_1": "1 if the interaction the clip is meant to show actually happens, else 0",
    "natural_1_5": "overall motion naturalness, 1 (broken) to 5 (human)",
    "penetration_0_1": "1 if bodies visibly interpenetrate or feet skate/float, else 0",
}


def cmd_build(args):
    out = Path(args.out)
    (out / "clips").mkdir(parents=True, exist_ok=True)
    items = []
    for setting, path in args.item:
        p = Path(path)
        if not p.exists():
            raise SystemExit(f"missing: {p}")
        items.append({"setting": setting, "path": str(p), "tag": args.tag})

    rng = random.Random(args.seed)
    blind_ids = [f"c{args.tag}_{i:03d}" for i in range(len(items))]
    rng.shuffle(blind_ids)
    for it, bid in zip(items, blind_ids):
        it["clip_id"] = bid
        render.render_gif(np.load(it["path"]), out / "clips" / f"{bid}.gif",
                          title=bid, stride=args.stride)
        print("rendered", bid, flush=True)

    # sealed key (setting <-> blind id); keep out of the rater's sight
    key = out / "key.json"
    existing = json.loads(key.read_text()) if key.exists() else []
    existing.extend(items)
    key.write_text(json.dumps(existing, indent=1))

    # ratings sheet in shuffled order, clip_id only
    sheet = out / "ratings.csv"
    rows = [{f: "" for f in RATING_FIELDS} for _ in items]
    order = [it["clip_id"] for it in items]
    rng.shuffle(order)
    seen = set()
    if sheet.exists():
        seen = {r["clip_id"] for r in csv.DictReader(sheet.open())}
    with sheet.open("a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=RATING_FIELDS)
        if not seen:
            w.writeheader()
        for cid in order:
            if cid not in seen:
                w.writerow({"clip_id": cid})
    (out / "RATING_GUIDE.txt").write_text(
        "Rate each clip in clips/ by its id. Do not try to guess the setting.\n\n"
        + "\n".join(f"- {k}: {v}" for k, v in GUIDE.items())
        + "\n\nFill ratings.csv (one row per clip), then run: blind_eval.py aggregate --out <dir>\n")
    print(f"\n{len(items)} clips in {out/'clips'}. Fill {sheet}, keep key.json sealed.")


def cmd_aggregate(args):
    out = Path(args.out)
    key = {k["clip_id"]: k for k in json.loads((out / "key.json").read_text())}
    rated = [r for r in csv.DictReader((out / "ratings.csv").open()) if r.get("completed_0_1", "").strip() != ""]
    if not rated:
        raise SystemExit("ratings.csv has no filled rows yet")
    by = {}
    for r in rated:
        s = key[r["clip_id"]]["setting"]
        d = by.setdefault(s, {"n": 0, "completed": 0, "natural": [], "penetration": 0})
        d["n"] += 1
        d["completed"] += int(float(r["completed_0_1"]))
        d["natural"].append(float(r["natural_1_5"]))
        d["penetration"] += int(float(r["penetration_0_1"]))
    print(f"{'setting':10}{'n':>4}{'completed%':>11}{'natural':>9}{'penetration%':>14}")
    for s, d in by.items():
        print(f"{s:10}{d['n']:4d}{100*d['completed']/d['n']:10.0f}%{np.mean(d['natural']):9.2f}{100*d['penetration']/d['n']:13.0f}%")
    # paired guided vs final on matched tags, if both present
    if {"guided", "final"} <= set(by):
        tagmap = {}
        for r in rated:
            info = key[r["clip_id"]]
            tagmap.setdefault(info["tag"], {})[info["setting"]] = r
        wins = {"guided": 0, "final": 0, "tie": 0}
        for tag, d in tagmap.items():
            if "guided" in d and "final" in d:
                ng, nf = float(d["guided"]["natural_1_5"]), float(d["final"]["natural_1_5"])
                wins["guided" if ng > nf else "final" if nf > ng else "tie"] += 1
        print(f"\npaired naturalness (guided vs final): {wins}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out", required=True)
    b.add_argument("--item", nargs=2, action="append", metavar=("SETTING", "PATH"), required=True)
    b.add_argument("--tag", required=True, help="matched-sample id, e.g. hug_s1")
    b.add_argument("--stride", type=int, default=2)
    b.add_argument("--seed", type=int, default=0)
    b.set_defaults(fn=cmd_build)
    a = sub.add_parser("aggregate")
    a.add_argument("--out", required=True)
    a.set_defaults(fn=cmd_aggregate)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
