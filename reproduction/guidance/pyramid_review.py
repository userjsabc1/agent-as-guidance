import argparse,json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

def unit(x):
    return x/np.maximum(1e-9,np.linalg.norm(x,axis=-1,keepdims=True))
def global_quat(a,chain):
    seq=R.identity(len(a))
    for ind in chain:
        seq=seq * R.from_rotvec(a['pose_axis_angle'][:,ind].copy())
    return seq
def stats(v,lo,hi):
    return round(float(np.median(v[lo:hi])),2)
def ramp(lo,hi):
    f=np.arange(len(a))+1
    return np.minimum(np.clip((f-lo)/6,0,1),np.clip((hi-f)/6,0,1))
def world_delta(ori,delta,wt):
    angle=np.linalg.norm(delta,axis=-1);finite=(angle>1e-9)&(wt>0)
    change=R.from_rotvec(delta*wt[:,None])
    return change,finite
parser=argparse.ArgumentParser()
parser.add_argument('stage');parser.add_argument('op');parser.add_argument('--start',type=int,default=16);parser.add_argument('--end',type=int,default=115);parser.add_argument('--cap',type=float,default=10);parser.add_argument('--reason',default='');parser.add_argument('--side',choices=['left','right'],default='right')
args=parser.parse_args()
p=Path(args.stage);a=np.load(p/'x_t.npy',allow_pickle=False);b=a.copy();j=np.load(p/'fk_joints.npy');scene=np.load(p.parent/'scene.npz')
pose=a['pose_axis_angle'];kxyz=[k for k in a.dtype.names if k.endswith('_xyz') and not k.startswith('root')][0]
krot=[k for k in a.dtype.names if k.endswith('_axis_angle') and not k.startswith('pose')][0]
ov=scene[[k for k in scene.files if k.endswith('_vertices') and not k.startswith(('table','body'))][0]]
rot=R.from_rotvec(a[krot].copy())
obj=a[kxyz]+rot.apply(np.broadcast_to(ov.mean(axis=0),(len(a),3)))
hands_dist=[];palm_delta=[]
for ids in [[22,25,28,31,34],[37,40,43,46,49]]:
    local=rot.inv().as_matrix()[:,None,:,:]@(j[:,ids]-a[kxyz][:,None,:])[...,None]
    local=local[...,0]
    ds,ix=cKDTree(ov).query(local)
    hands_dist.append(ds.min(axis=1)*100)
    near=ov[ix[np.arange(len(a)),ds.argmin(1)]]
    wrist=j[:,ids].mean(1)
    palm_delta.append(a[kxyz]+rot.apply(near)-wrist)
head=global_quat(a,[0,3,6,9,12,15])
fwd=head.apply(np.repeat([[0.,0.,1.]],len(a),axis=0));target=unit(obj-j[:,15])
angle=np.rad2deg(np.arccos(np.clip(np.sum(fwd*target,axis=-1),-1,1)))
height=obj[:,2];head_dist=100*np.linalg.norm(obj-j[:,15],axis=-1)
if args.op=='stats':
    print('frames Lgap_cm Rgap_cm approximate_head_axis_offset_deg object_height_m head_range_cm')
    for low in range(15,len(a),10):
        high=min(low+10,len(a));print(low+1,high,*[stats(x,low,high) for x in [*hands_dist,angle,height,head_dist]])
    print('head-axis angles based on neutral SMPL-X +Z face direction; no eye tracking');exit()
if args.op=='accept':
    d=json.loads((p/'decision.json').read_text());c=np.load(p/'x_prime.npy');cj=np.load(p/'candidate_fk_joints.npy');cf=global_quat(c,[0,3,6,9,12,15]).apply(np.repeat([[0.,0.,1.]],len(a),axis=0));ca=np.rad2deg(np.arccos(np.clip((cf*unit(obj-cj[:,15])).sum(axis=1),-1,1)));lo,hi=d['frames_inclusive_1based'];d['median_head_direction_error_deg_before_after']=[stats(v,lo-1,hi) for v in [angle,ca]];ids=[37,40,43,46,49] if d['side']=='right' else [22,25,28,31,34];nearest=lambda joints:cKDTree(ov).query((rot.inv().as_matrix()[:,None,:,:]@(joints[:,ids]-a[kxyz][:,None,:])[...,None])[...,0])[0].min(axis=1)*100;d['median_finger_base_surface_gap_cm_before_after']=[stats(nearest(h),lo-1,hi) for h in (j,cj)] if d['action'] in ('grip','reachlook') else None;d['reloaded_candidate']=True;(p/'decision.json').write_text(json.dumps(d,indent=2));print(d['median_head_direction_error_deg_before_after']);(p/'reviewed').touch();exit()
wt=ramp(args.start,args.end)
ops=[]
def apply_world(q,chain,delta):
    parent=global_quat(a,chain)
    change,m=world_delta(parent,delta,wt)
    new=parent.inv()*change*parent*R.from_rotvec(a['pose_axis_angle'][:,q].copy())
    b['pose_axis_angle'][m,q]=new.as_rotvec()[m]
def aimvec(u,v,cap,throttle=1):
    u,v=unit(u),unit(v);c=np.cross(u,v);ang=np.arctan2(np.linalg.norm(c,axis=-1),(u*v).sum(axis=-1));rv=unit(c)*np.minimum(ang*throttle,np.deg2rad(cap))[:,None]
    return gaussian_filter1d(rv,2.5,axis=0)
if args.op in ('gaze','reachlook'):
    # head joint, same neck motion. Preserve local roll by rotating along shortest arc.
    apply_world(15,[0,3,6,9,12],aimvec(fwd,target,args.cap,.45));ops.append('Frame-local target direction from the head to the transformed solid centroid, limited geodesic head reorientation with temporal smoothing.')
if args.op in ('grip','reachlook'):
    left=args.side=='left';sh,el,wr=(16,18,20) if left else (17,19,21)
    ids=[22,25,28,31,34] if left else [37,40,43,46,49]
    # Damped single-chain CCD: elbow and shoulder steer the palm, preserving the closing fingers.
    palm=j[:,ids].mean(1);shift=palm_delta[0 if left else 1];mag=np.linalg.norm(shift,axis=-1)[:,None]
    goal=palm+shift*np.clip(1-.018/np.maximum(mag,1e-8),0,.85)
    fore=aimvec(palm-j[:,el],goal-j[:,el],args.cap*.55,.65)
    chest=[0,3,6,9,13 if left else 14];apply_world(el,chest+[sh],fore)
    palm2=j[:,el]+R.from_rotvec(fore).apply(palm-j[:,el])
    apply_world(sh,chest,aimvec(palm2-j[:,sh],goal-j[:,sh],args.cap*.75,.80));ops.append('Damped two-joint CCD toward nearest object surface with palm thickness allowance and smooth frame boundaries.')
elif args.op not in ('pass','gaze'): raise ValueError(args.op)
np.save(p/'x_prime.npy',b);read=np.load(p/'x_prime.npy',allow_pickle=False)
assert read.shape==a.shape and read.dtype==a.dtype and np.array_equal(read[:15],a[:15]) and all(np.isfinite(read[k]).all() for k in a.dtype.names)
(p/'decision.json').write_text(json.dumps(dict(dataset='GRAB',text=__import__('re').search(r'输入文本为「([^」]+)」',(p/'prompt.txt').read_text()).group(1),step=p.name,decision=args.op,action=args.op,frames_inclusive_1based=[args.start,args.end],side=args.side if args.op in ('grip','reachlook') else None,reason=args.reason,edits=ops,rot_limit_deg=args.cap if ops else 0),indent=2))
(p/'preview_done').unlink(missing_ok=True);(p/'preview_request').touch()
