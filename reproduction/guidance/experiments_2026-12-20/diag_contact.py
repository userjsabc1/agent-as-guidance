import os, json, glob, pickle, numpy as np, torch, smplx, trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as R
exec(open("reproduction/guidance/hoi_capture.py").read().split("import torch_geometric")[0]) if False else None
D="reproduction/grab_denoising"
M=smplx.create(model_path=os.environ["SMPL_MODELS_DATA"],model_type="smplx",gender="neutral",use_pca=False,flat_hand_mean=True,create_jaw_pose=True,batch_size=115)
IDX=list(range(22))+list(range(25,55)); LH=[20]+list(range(22,37)); RH=[21]+list(range(37,52))
def joints(a):
    p=torch.tensor(a["pose_axis_angle"]).reshape(115,-1)
    with torch.no_grad(): o=M(transl=torch.tensor(a["root_xyz"]),global_orient=p[:,:3],body_pose=p[:,3:66],left_hand_pose=p[:,66:111],right_hand_pose=p[:,111:156])
    j=o.joints.numpy()[:,IDX]; return j+(a["root_xyz"][0]-j[0,0])
def obj_pts(a,pts): return R.from_rotvec(a["object_axis_angle"]).as_matrix()@pts.T[None] 
def hand_dist(a,pts,j=None):
    j=joints(a) if j is None else j; Rm=R.from_rotvec(a["object_axis_angle"]).as_matrix(); out=np.zeros((115,2))
    for t in range(115):
        w=pts@Rm[t].T+a["object_xyz"][t]; tr=cKDTree(w)
        out[t,0]=tr.query(j[t,LH])[0].min(); out[t,1]=tr.query(j[t,RH])[0].min()
    return out
cases=json.load(open(D+"/cases.json")); print("== 10 个样本的基线(只看计划接触帧; 距离取离物体较近的那只手) ==")
print("%-24s %5s %9s %9s %10s %10s %9s"%("case","帧数","手-物cm","论文结果cm","物体穿桌帧","够不着帧","物体跳变帧"))
for path in cases:
    name=path.split("__")[4]; d=f"{D}/{name}/guidance_dno"; a=np.load(d+"/baseline.npy"); sc=np.load(d+"/scene.npz")
    class _U(pickle.Unpickler):
        def find_class(self,m,n):
            try: return super().find_class(m,n)
            except Exception: return type(n,(),{})
    p=_U(open(path,"rb")).load()
    c=(p["contact_pairs_seq"]["contacts"][:115].cpu().numpy()>0.5).sum(1)>=3; c[:15]=False
    pts=trimesh.Trimesh(sc["object_vertices"],sc["object_faces"],process=False).sample(3000)
    j=joints(a); hd=hand_dist(a,pts,j); near=hd.min(1)
    Rm=R.from_rotvec(a["object_axis_angle"]).as_matrix(); zmin=np.array([(pts@Rm[t].T+a["object_xyz"][t])[:,2].min() for t in range(115)])
    table_z=sc["table_vertices"][:,2].max(); pen=int(((zmin<table_z-0.01))[15:].sum())
    cen=np.array([(pts@Rm[t].T+a["object_xyz"][t]).mean(0) for t in range(115)])
    reach=np.minimum(np.linalg.norm(cen-j[:,16],axis=1),np.linalg.norm(cen-j[:,17],axis=1))
    far=int((reach[c]>0.80).sum()); jump=int((np.linalg.norm(np.diff(cen,axis=0),axis=1)[14:]>0.08).sum())
    sd=p["smpldata"]; pj=sd["joints"][:115].cpu().numpy(); pa=dict(object_axis_angle=sd["poses_obj"][:115].cpu().numpy(),object_xyz=sd["trans_obj"][:115].cpu().numpy())
    pd=hand_dist(pa,pts,pj).min(1)
    print("%-24s %5d %9.2f %9.2f %10d %10d %9d"%(name.replace("s10_",""),c.sum(),100*near[c].mean() if c.any() else -1,100*pd[c].mean() if c.any() else -1,pen,far,jump))
    if name=="s10_hammer_use_3": HC=c; HP=pts
print("\n== 锤子样本(第二次运行): 每一步 gpt 的修改留下多少。右手到锤子的距离, 计划接触帧均值 cm ==")
S=D+"/s10_hammer_use_3/guidance_l050_fk"; f=lambda a: 100*hand_dist(a,HP)[HC,1].mean()
prev=None
for s in sorted(glob.glob(S+"/step_*")):
    xt=np.load(s+"/x_t.npy"); xp=np.load(s+"/x_prime.npy"); xg=np.load(s+"/x_guided.npy")
    ag=np.load(os.path.expanduser("~/agent_raw/"+os.path.basename(s)+".npy")) if os.path.exists(os.path.expanduser("~/agent_raw/"+os.path.basename(s)+".npy")) else None
    own=100*hand_dist(ag,HP)[HC,1].mean() if ag is not None else float("nan")
    print("%s  x_t %.1f | gpt原稿(它自己的锤子轨迹) %.1f | 写回固定量后 %.1f | 混合后 %.1f"%(os.path.basename(s),f(xt),own,f(xp),f(xg)))
print("基线 %.1f  最终 %.1f"%(f(np.load(S+"/baseline.npy")),f(np.load(S+"/final.npy"))))
