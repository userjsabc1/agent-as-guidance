"""Run from the repo root with the environment of hoi_env.sh:  python reproduction/guidance/select_hard_cases.py
Writes hardness_115.json, cases_10_selection.json and cases_10.json (use it with HOI_CASES=cases_10.json).
Note: this ranks the RELEASED results; on freshly computed baselines most of these cases are not hard
(see RUN_NOTES_2026-12-20.md), so prefer screen_own_baselines.py.

Rank the 115 GRAB test cases by how badly the released HOIDiNi result breaks hand-object contact.
hardness = mean, over generated frames where the model's own contact plan says a hand touches the object
(at least 3 of the 60 contact anchors active), of the distance from the nearest hand joint (SMPL-X joints 20..51)
to the object surface. First 115 frames (the window the guidance run uses); the 15 conditioning frames are skipped."""
exec(open("reproduction/guidance/hoi_capture.py").read())
import pickle, glob, json
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import trimesh
from hoidini.datasets.grab.grab_utils import load_mesh
rows=[]
for f in sorted(glob.glob("hoidini_data/evaluation/paper_results_grab/1_ours_0/*final.pickle")):
    p=pickle.load(open(f,"rb")); sd=p["smpldata"]; name=f.split("__")[4]
    J=sd["joints"][:115,20:52].cpu().numpy(); R=Rotation.from_rotvec(sd["poses_obj"][:115].cpu().numpy()); T=sd["trans_obj"][:115].cpu().numpy()
    v,fa=load_mesh(p["object_name"]); v=np.asarray(v,np.float64); fa=np.asarray(fa)
    pts=trimesh.Trimesh(v,fa,process=False).sample(4000)
    d=np.empty(len(J))
    for t in range(len(J)):
        world=R[t].apply(pts)+T[t]
        d[t]=cKDTree(world).query(J[t])[0].min()
    c=p["contact_pairs_seq"]["contacts"][:115].cpu().numpy()
    moved=(c>0.5).sum(1)>=3
    moved[:15]=False  # conditioning frames are ground truth
    hard=float(d[moved].mean()) if moved.sum()>=5 else 0.0
    rows.append(dict(name=name,object=p["object_name"],text=p["text"],path=f,moving_frames=int(moved.sum()),
                     hardness_cm=round(100*hard,2),p90_cm=round(100*float(np.percentile(d[moved],90)),2) if moved.sum()>=5 else 0.0,
                     far_frames=int((d[moved]>0.03).sum())))
rows.sort(key=lambda r:-r["hardness_cm"])
json.dump(rows,open("reproduction/grab_denoising/hardness_115.json","w"),indent=1,ensure_ascii=False)
print("cases",len(rows)); print("%-34s %-14s %6s %6s %5s %5s"%("case","object","mean","p90","far","mov"))
for r in rows[:28]: print("%-34s %-14s %6.2f %6.2f %5d %5d"%(r["name"],r["object"],r["hardness_cm"],r["p90_cm"],r["far_frames"],r["moving_frames"]))
print("...existing 3:"); 
for r in rows:
    if r["name"] in ("s10_flute_pass_1","s10_pyramidmedium_inspect_1","s10_waterbottle_pour_1"): print("  rank",rows.index(r)+1,r["name"],r["hardness_cm"])
import statistics; print("median hardness",statistics.median(r["hardness_cm"] for r in rows))

import os, shutil
sel, seen = [], set()
for r in rows:
    if r["moving_frames"] >= 40 and r["object"] not in seen:
        sel.append(r); seen.add(r["object"])
    if len(sel) == 10: break
D = "reproduction/grab_denoising/"
json.dump([r["path"] for r in sel], open(D + "cases_10.json", "w"), indent=1)
json.dump(sel, open(D + "cases_10_selection.json", "w"), indent=1, ensure_ascii=False)
print("selected:", [r["name"] for r in sel])
