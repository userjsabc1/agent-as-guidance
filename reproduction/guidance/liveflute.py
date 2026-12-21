import sys, json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter1d
p=Path(sys.argv[1]);mode=sys.argv[2];s=p.parent
a=np.load(p/'x_t.npy');j=np.load(p/'fk_joints.npy')
xyz=next(n for n in a.dtype.names if n.endswith('xyz') and n!='root_xyz');rot=next(n for n in a.dtype.names if n.endswith('axis_angle') and n!='pose_axis_angle')
geom=np.load(s/'scene.npz');vk=next(n for n in geom if n.endswith('vertices') and not n.startswith(('table','body')))
v=geom[vk];tree=cKDTree(v);ox=a[xyz];orr=R.from_rotvec(a[rot].copy());pose=a['pose_axis_angle'];fr=np.arange(len(a));b=a.copy()
def unit(v):return v/np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-10)
def diag():
 for i in range(15,len(a),10):
    out=[]
    for q in (0,1):
        hh=j[:,22+15*q:37+15*q]
        loc=np.einsum('tji,tkj->tki',orr.as_matrix(),hh-ox[:,None,:])
        d=tree.query(loc[i:i+10].reshape(-1,3))[0].reshape(-1,15).min(1)
        out.append(round(100*np.median(d),1))
    print(i,i+9,'fingers-mesh cm L/R',out,'object travel cm',round(float(np.linalg.norm(ox[i+9]-ox[i])*100),1))
def accept():
    d=json.loads((p/'decision.json').read_text())
    d['preview_review']=sys.argv[3];(p/'decision.json').write_text(json.dumps(d,ensure_ascii=False,indent=2));(p/'reviewed').touch()
if mode=='inspect':
 print((p/'prompt.txt').read_text());diag();sys.exit()
if mode=='accept':accept();sys.exit()
if mode=='ik':
 side,lo,hi,cap=sys.argv[3:7];lo=int(lo);hi=int(hi);cap=float(cap)
 hand=int(side=='right');shoulder=16+hand;elbow=18+hand;wrist=20+hand
 palm=j[:,np.array([22,25,28,31])+hand*15].mean(1)
 # Approximate a stable tangent grip anchor by windowed nearest local point.
 loc=orr.inv().apply(palm-ox)
 near=v[tree.query(loc)[1]]
 anchor=gaussian_filter1d(near,1.6,axis=0)
 goal=ox+orr.apply(anchor)
 target=palm+unit(goal-palm)*np.maximum(0,np.linalg.norm(goal-palm,axis=-1,keepdims=True)-.023)
 deltas=gaussian_filter1d(target-palm,1.8,axis=0)
 w=np.clip(np.minimum((fr-lo)/5,(hi-fr)/5),0,1);w[:15]=0
 parents=[0,3,6,9,13+hand];gp=R.identity(len(a))
 for q in parents:gp=gp*R.from_rotvec(pose[:,q].copy())
 # Differential IK with a 3x6 Jacobian; respect rotations in each parent frame.
 se=R.from_rotvec(pose[:,shoulder].copy());ee=R.from_rotvec(pose[:,elbow].copy());gs=gp*se
 for k in np.where(w>0)[0]:
    L=np.concatenate([np.cross(np.eye(3),palm[k]-j[k,shoulder]).T,np.cross(np.eye(3),palm[k]-j[k,elbow]).T],axis=1)
    ang=L.T@np.linalg.solve(L@L.T+np.eye(3)*.023,deltas[k])
    for seg,q,parent,org in [(ang[:3],shoulder,gp,se),(ang[3:],elbow,gs,ee)]:
        angle=seg*w[k]*min(1,np.deg2rad(cap)/max(np.linalg.norm(seg),1e-9))
        b['pose_axis_angle'][k,q]=(R.from_rotvec(parent[k].inv().apply(angle))*org[k]).as_rotvec()
elif mode=='smooth':
 lo,hi=map(int,sys.argv[3:5]);joints=[int(x) for x in sys.argv[5].split(',')];cap=float(sys.argv[6]);w=np.clip(np.minimum((fr-lo)/5,(hi-fr)/5),0,1);w[:15]=0
 for q in joints:
    o=R.from_rotvec(pose[:,q].copy());mat=gaussian_filter1d(o.as_matrix(),1.3,axis=0);u,_,vh=np.linalg.svd(mat);u[:,:,-1]*=np.sign(np.linalg.det(u@vh))[:,None]
    delta=(o.inv()*R.from_matrix(u@vh)).as_rotvec();d=delta*w[:,None]*np.minimum(1,np.deg2rad(cap)/np.maximum(np.linalg.norm(delta,axis=1),1e-9))[:,None]
    m=w>0;b['pose_axis_angle'][m,q]=(o*R.from_rotvec(d)).as_rotvec()[m]
elif mode!='pass':raise ValueError(mode)
np.save(p/'x_prime.npy',b);r=np.load(p/'x_prime.npy');assert np.array_equal(r,b) and np.array_equal(r[:15],a[:15]) and all(np.isfinite(r[n]).all() for n in r.dtype.names)
(p/'decision.json').write_text(json.dumps(dict(dataset='GRAB',text='The person is passing a flute.',step=p.name,action=mode,parameters=sys.argv[3:-1],review=sys.argv[-1]),ensure_ascii=False,indent=2))
(p/('reviewed' if mode=='pass' else 'preview_request')).touch()
