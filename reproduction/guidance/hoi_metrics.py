"""Contact metrics for guidance runs, using the run's OWN contact plan (phase1.pt), not the released results.

hand_cm: on generated frames where the phase-1 plan has at least 3 of its 60 contact anchors active, the distance
from the nearest joint of the nearer hand to the object surface, averaged. Also table penetration of the object.
Run from the repo root with hoi_env.sh sourced:  python reproduction/guidance/hoi_metrics.py TAG [CASES_JSON] [FILE]
"""
exec(open("reproduction/guidance/hoi_capture.py").read())
import json, glob, trimesh, smplx
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as R
D="reproduction/grab_denoising"
_M=smplx.create(model_path=os.environ["SMPL_MODELS_DATA"],model_type="smplx",gender="neutral",use_pca=False,flat_hand_mean=True,create_jaw_pose=True,batch_size=115)
IDX=list(range(22))+list(range(25,55)); LH=[20]+list(range(22,37)); RH=[21]+list(range(37,52))
def joints(a):
    p=torch.tensor(a["pose_axis_angle"]).reshape(115,-1)
    with torch.no_grad(): o=_M(transl=torch.tensor(a["root_xyz"]),global_orient=p[:,:3],body_pose=p[:,3:66],left_hand_pose=p[:,66:111],right_hand_pose=p[:,111:156],return_verts=False)
    j=o.joints.numpy()[:,IDX]; return j+(a["root_xyz"][0]-j[0,0])
_cache={}
def plan(case,tag="guidance_dno"):
    """(mask of planned-contact generated frames, object surface samples) for a case, from its own phase1.pt"""
    if case not in _cache:
        d=None
        for t in (tag,"guidance_dno","guidance_base115"):
            if os.path.exists(f"{D}/{case}/{t}/phase1.pt"): d=f"{D}/{case}/{t}"; break
        c=torch.load(d+"/phase1.pt",weights_only=False)[0].contact.detach().cpu().numpy()
        m=(c[:115]>0.5).sum(1)>=3; m[:15]=False
        sc=np.load(d+"/scene.npz"); pts=np.asarray(trimesh.Trimesh(sc["object_vertices"],sc["object_faces"],process=False).sample(3000))
        _cache[case]=(m,pts,float(sc["table_vertices"][:,2].max()))
    return _cache[case]
def hand_dists(a,pts):
    j=joints(a); Rm=R.from_rotvec(a["object_axis_angle"]).as_matrix(); out=np.zeros((115,2)); zmin=np.zeros(115)
    for t in range(115):
        w=pts@Rm[t].T+a["object_xyz"][t]; tr=cKDTree(w); out[t]=[tr.query(j[t,LH])[0].min(),tr.query(j[t,RH])[0].min()]; zmin[t]=w[:,2].min()
    return out,zmin
def metrics(a,case,tag="guidance_dno"):
    m,pts,tz=plan(case,tag); hd,zmin=hand_dists(a,pts); near=hd.min(1); n=int(m.sum())
    return dict(contact_frames=n, hand_cm=round(100*float(near[m].mean()),2) if n else None, hand_p90_cm=round(100*float(np.percentile(near[m],90)),2) if n else None,
                far_frames=int((near[m]>0.03).sum()) if n else 0, table_pen_frames=int((zmin[15:]<tz-0.01).sum()),
                arm_acc_deg=round(float(np.degrees(np.abs(np.diff(a["pose_axis_angle"][15:,16:22],n=2,axis=0))).mean()),3))
if __name__=="__main__":
    tag=sys.argv[1]; cj=sys.argv[2] if len(sys.argv)>2 else "cases.json"; fn=sys.argv[3] if len(sys.argv)>3 else "final.npy"
    rows=[]
    for path in json.load(open(f"{D}/{cj}")):
        case=path.split("__")[4]; f=f"{D}/{case}/{tag}/{fn}"
        if os.path.exists(f): rows.append(dict(name=case,**metrics(np.load(f),case,tag)))
    json.dump(rows,open(f"{D}/metrics_{tag}_{fn.replace('.npy','')}.json","w"),indent=1)
    ok=sorted([r for r in rows if r["contact_frames"]>=30],key=lambda r:-r["hand_cm"])
    import statistics as st
    print("cases",len(rows),"| >=30 planned-contact frames:",len(ok),"| median hand_cm %.2f"%st.median(r["hand_cm"] for r in ok))
    print("%-30s %5s %7s %7s %5s %6s %7s"%("case","frm","hand","p90","far","tblpen","armacc"))
    for r in ok[:int(os.environ.get("TOP","20"))]: print("%-30s %5d %7.2f %7.2f %5d %6d %7.2f"%(r["name"].replace("s10_",""),r["contact_frames"],r["hand_cm"],r["hand_p90_cm"],r["far_frames"],r["table_pen_frames"],r["arm_acc_deg"]))
    print("hand_cm >2: %d | >3: %d | >5: %d | table_pen>=10 frames: %d of %d"%(sum(r["hand_cm"]>2 for r in ok),sum(r["hand_cm"]>3 for r in ok),sum(r["hand_cm"]>5 for r in ok),sum(r["table_pen_frames"]>=10 for r in rows),len(rows)))
