import argparse,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter1d

def unit(v):
    return v / np.maximum(np.linalg.norm(v,axis=-1,keepdims=True),1e-9)

def toward(a,b,maxrad):
    a,b=unit(a),unit(b);v=np.cross(a,b)
    return unit(v)*np.minimum(np.arctan2(np.linalg.norm(v,axis=-1),(a*b).sum(-1)),maxrad)[:,None]

p=argparse.ArgumentParser()
p.add_argument('folder',type=Path);p.add_argument('op')
p.add_argument('--hand',choices=['left','right']);p.add_argument('--range',nargs=2,type=int)
p.add_argument('--cap',type=float,default=12);p.add_argument('--note',default='');p.add_argument('--sigma',type=float,default=1.5)
args=p.parse_args(); sub=args.folder
a=np.load(sub/'x_t.npy',allow_pickle=False)
j=np.load(sub/'fk_joints.npy',allow_pickle=False);b=a.copy()
keys=a.dtype.names;xyz,pose,objxyz,objrot=keys
scene=np.load(sub.parent/'scene.npz')
v=scene[next(k for k in scene if 'vert' in k and 'table' not in k and 'body' not in k)]
rot=R.from_rotvec(a[objrot].copy());t=a[objxyz]
axes=np.linalg.svd(v-v.mean(0),full_matrices=False)[2][0]
axis=rot.apply(np.broadcast_to(axes,(len(a),3)))
angle=np.degrees(np.arccos(np.clip(np.sum(axis*axis[:1],axis=-1),-1,1)))
tree=cKDTree(v)
L,RH=list(range(22,37)),list(range(37,52))
def to_local(pt):
    return rot.inv().apply(pt-t)
def handinfo(inds):
    pp=j[:,inds];flat=((pp-t[:,None])@rot.as_matrix()).reshape(-1,3)
    d,ix=tree.query(flat);d=d.reshape(len(a),-1).min(1)
    center=j[:,np.array(inds)[[0,3,6,9]]].mean(1)
    local=to_local(center)
    return d,center,local
left,right=handinfo(L),handinfo(RH)
if args.op=='inspect':
    print('1-based interval | bottle tilt from initial deg | relative lift cm | left/right closest finger cm | palm speed relative to bottle L/R cm per frame')
    for lo in range(15,len(a),10):
        sl=slice(lo,min(lo+10,len(a)));vals=[angle[sl].mean(),100*(t[sl,2].mean()-t[:10,2].mean()),100*np.median(left[0][sl]),100*np.median(right[0][sl])]
        for h in [left,right]:vals.append(100*np.median(np.linalg.norm(np.diff(h[2][sl],axis=0),axis=-1)))
        print(lo+1,sl.stop,*[round(float(x),1) for x in vals])
    quit()
if args.op in ['aim','anchor','smooth']:
    n=len(a); tt=np.arange(1,n+1);lo,hi=args.range
    w=np.sin(.5*np.pi*np.clip(np.minimum(tt-lo,hi-tt)/5,0,1))**2;w[:15]=0
    side=args.hand; arm,elbow,chain,h=(17,19,[0,3,6,9,14],right) if side=='right' else (16,18,[0,3,6,9,13],left)
    if args.op=='smooth':
        for q in [arm,elbow]:
            init=R.from_rotvec(a[pose][:,q].copy());mats=gaussian_filter1d(init.as_matrix(),args.sigma,axis=0);u,_,vh=np.linalg.svd(mats);u[:,:,-1]*=np.sign(np.linalg.det(u@vh))[:,None]
            d=(init.inv()*R.from_matrix(u@vh)).as_rotvec()
            d*=np.minimum(1,np.deg2rad(args.cap)/np.maximum(np.linalg.norm(d,axis=1),1e-8))[:,None]
            b[pose][w>0,q]=(init*R.from_rotvec(w[:,None]*d)).as_rotvec()[w>0]
    else:
        d,hand,local=h
        if args.op=='anchor':
            # Use closest frames within the proposed hold for a robust local grasp.
            ix=np.flatnonzero(w>.7);ix=ix[np.argsort(d[ix])[:max(3,len(ix)//4)]]
            anchor=np.median(local[ix],axis=0);near=tree.query(anchor)[1];delta=anchor-v[near];anchor=v[near]+unit(delta)*np.clip(np.linalg.norm(delta),.022,.045)
            target=t+rot.apply(np.broadcast_to(anchor,(n,3)))
        else:
            near=tree.query(local)[1];delta=local-v[near]
            target=t+rot.apply(v[near]+unit(delta)*np.minimum(.026,np.linalg.norm(delta,axis=-1))[:,None])
        # Damped two-joint CCD: correct elbow first, shoulder second. Account for elbow movement in the new shoulder frame.
        shoulder=j[:,arm];ee=j[:,elbow]
        glob=R.identity(n)
        for q in chain:glob=glob*R.from_rotvec(a[pose][:,q].copy())
        rs=R.from_rotvec(a[pose][:,arm].copy());re=R.from_rotvec(a[pose][:,elbow].copy());garm=glob*rs
        elbow_d=R.from_rotvec(gaussian_filter1d(toward(hand-ee,target-ee,np.deg2rad(args.cap*.55)),args.sigma,axis=0)*w[:,None])
        hand_after=ee+elbow_d.apply(hand-ee)
        shoulder_d=R.from_rotvec(gaussian_filter1d(toward(hand_after-shoulder,target-shoulder,np.deg2rad(args.cap)),args.sigma,axis=0)*w[:,None])
        for q,new in [(arm,glob.inv()*shoulder_d*glob*rs),(elbow,garm.inv()*elbow_d*garm*re)]:
            b[pose][w>0,q]=new.as_rotvec()[w>0]
assert b.dtype==a.dtype and b.shape==a.shape and np.array_equal(a[:15],b[:15])
assert all(np.isfinite(b[k]).all() for k in keys)
np.save(sub/'x_prime.npy',b);bb=np.load(sub/'x_prime.npy',allow_pickle=False);assert np.array_equal(b,bb)
dec={'case':'waterbottle','action':args.op,'hand':args.hand,'frames_1based':args.range,'cap_deg':args.cap if args.op!='pass' else None,'note':args.note}
(sub/'decision.json').write_text(json.dumps(dec,ensure_ascii=False,indent=2))
