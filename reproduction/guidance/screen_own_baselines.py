"""Rank the test cases on OUR baselines (tag guidance_base115): contact on planned-contact frames for the
nearer hand, object-table penetration, and how far the released result was on the same measure."""
import os, json, glob, pickle, numpy as np, torch, smplx, trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as R
D="reproduction/grab_denoising"; TAG="guidance_base115"
M=smplx.create(model_path=os.environ["SMPL_MODELS_DATA"],model_type="smplx",gender="neutral",use_pca=False,flat_hand_mean=True,create_jaw_pose=True,batch_size=115)
IDX=list(range(22))+list(range(25,55)); LH=[20]+list(range(22,37)); RH=[21]+list(range(37,52))
def joints(a):
    p=torch.tensor(a["pose_axis_angle"]).reshape(115,-1)
    with torch.no_grad(): o=M(transl=torch.tensor(a["root_xyz"]),global_orient=p[:,:3],body_pose=p[:,3:66],left_hand_pose=p[:,66:111],right_hand_pose=p[:,111:156],return_verts=False)
    j=o.joints.numpy()[:,IDX]; return j+(a["root_xyz"][0]-j[0,0])
class U(pickle.Unpickler):
    def find_class(self,m,n):
        try: return super().find_class(m,n)
        except Exception: return type(n,(),{})
rows=[]
for path in json.load(open(D+"/cases_115.json")):
    name=path.split("__")[4]; d=f"{D}/{name}/{TAG}"
    if not os.path.exists(d+"/final.npy"): continue
    a=np.load(d+"/baseline.npy"); sc=np.load(d+"/scene.npz"); p=U(open(path,"rb")).load()
    c=(p["contact_pairs_seq"]["contacts"][:115].cpu().numpy()>0.5).sum(1)>=3; c[:15]=False
    pts=np.asarray(trimesh.Trimesh(sc["object_vertices"],sc["object_faces"],process=False).sample(3000)); j=joints(a)
    Rm=R.from_rotvec(a["object_axis_angle"]).as_matrix(); hd=np.zeros((115,2)); zmin=np.zeros(115)
    for t in range(115):
        w=pts@Rm[t].T+a["object_xyz"][t]; tr=cKDTree(w); hd[t]=[tr.query(j[t,LH])[0].min(),tr.query(j[t,RH])[0].min()]; zmin[t]=w[:,2].min()
    near=hd.min(1); n=int(c.sum())
    rows.append(dict(name=name,object=p["object_name"],text=p["text"],contact_frames=n,
        hand_cm=round(100*float(near[c].mean()),2) if n else None, hand_p90_cm=round(100*float(np.percentile(near[c],90)),2) if n else None,
        far_frames=int((near[c]>0.03).sum()) if n else 0, table_pen_frames=int((zmin[15:]<sc["table_vertices"][:,2].max()-0.01).sum())))
json.dump(rows,open(D+"/baseline_screen_115.json","w"),indent=1,ensure_ascii=False)
ok=[r for r in rows if r["contact_frames"]>=40]; ok.sort(key=lambda r:-r["hand_cm"])
import statistics as st
print("cases",len(rows),"| with >=40 planned-contact frames",len(ok),"| median hand_cm %.2f"%st.median(r["hand_cm"] for r in ok))
print("%-30s %-14s %5s %7s %7s %5s %6s"%("case","object","frm","hand","p90","far","tblpen"))
for r in ok[:22]: print("%-30s %-14s %5d %7.2f %7.2f %5d %6d"%(r["name"].replace("s10_",""),r["object"],r["contact_frames"],r["hand_cm"],r["hand_p90_cm"],r["far_frames"],r["table_pen_frames"]))
print("hand_cm > 2:",sum(r["hand_cm"]>2 for r in ok),"| > 3:",sum(r["hand_cm"]>3 for r in ok),"| > 5:",sum(r["hand_cm"]>5 for r in ok))
