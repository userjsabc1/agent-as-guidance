import time,copy
import os
import shlex
import shutil
import sys
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
from hoidini.amasstools.geometry import matrix_to_axis_angle
from hoidini.datasets.grab.grab_utils import get_table_params
from pathlib import Path
import cv2,imageio_ffmpeg,subprocess
F=folder
default_template = root / 's10_flute_pass_1' / 'PROMPT.md'
template_path = Path(os.environ.get('HOI_PROMPT_TEMPLATE', default_template)).expanduser()
template = template_path.read_text(encoding='utf-8')
context_frames = y['prefix'].shape[-1]
blender = os.environ.get('HOI_BLENDER') or shutil.which('blender') or 'blender'

def prompt_at(n):
    fields = dict(
        python_executable=shlex.quote(sys.executable),
        blender_executable=shlex.quote(os.path.expanduser(blender)),
        text_prompt=action_prompt,
        model_name='HOIDiNi',
        sampler_name='DDIM',
        sampling_stage='人体动作生成，本次优化噪声的反向采样链',
        step_index=n + 1,
        num_steps=diff.num_timesteps,
        timestep=diff.num_timesteps - 1 - n,
        scene_entities='人体、' + obj_name + '、桌面',
        num_frames=115, fps=20, context_frames=context_frames,
        body_model='SMPL-X', num_joints=52, up_axis='Z',
        root_translation_key='root_xyz', body_pose_key='pose_axis_angle',
        object_translation_key='object_xyz', object_rotation_key='object_axis_angle',
        joint_layout='索引 0–21 身体，22–36 左手，37–51 右手',
        fk_joints_path='fk_joints.npy', scene_path='../scene.npz',
        scene_schema='object_vertices/object_faces 为物体局部三角网格；table_vertices/table_faces 为场景坐标中的桌面；body_faces 为 SMPL-X 三角面' + os.environ.get('HOI_SCENE_NOTE', ''),
    )
    return template.format(**fields)
(F/'prompt_template.md').write_text(template)
def cpu(a):return a.detach().cpu().numpy()
base=last['kw'].copy()
noise=base.pop('noise')
state0=torch.get_rng_state()

v,f=load_mesh(obj_name)
tv=geom['table_verts'][0].reshape(-1,3)
tf=geom['table_faces'][0]
def arr(v):return cpu(v) if isinstance(v,torch.Tensor) else np.asarray(v)
np.savez_compressed(F/'scene.npz',object_vertices=v,object_faces=f,table_vertices=arr(tv),table_faces=arr(tf),body_faces=fk_render.sbj_model.faces)
# compact table geometry for playback, full geometry remains accessible
corners=arr(geom['table_corner_locs'][0])
table_faces=np.array([[0,1,2],[0,2,3]],np.int32)
exec(open('reproduction/guidance/hoi_video.py').read().split('for name in sys.argv')[0].replace("root=Path('reproduction/grab_denoising')",""))
dtype=[('root_xyz','<f4',(3,)),('pose_axis_angle','<f4',(52,3)),('object_xyz','<f4',(3,)),('object_axis_angle','<f4',(3,))]
def to_action(sd):
    a=np.empty(115,dtype=dtype)
    a['root_xyz']=cpu(sd.trans);a['pose_axis_angle']=cpu(sd.poses).reshape(115,52,3)
    a['object_xyz']=cpu(first[0].trans_obj);a['object_axis_angle']=cpu(first[0].poses_obj)
    return a
def body_state(a):
    sd=copy.copy(second[0]);sd.poses=torch.tensor(a['pose_axis_angle'].copy().reshape(115,-1),device=dev)
    sd.trans=torch.tensor(a['root_xyz'].copy(),device=dev)
    with torch.no_grad():
        b=fk_render.smpldata_to_smpl_output(sd)
    return cpu(b.vertices),cpu(b.joints)
def render(a,path):
    bv,j=body_state(a)
    if 'basis' not in render.__dict__:
        right=j[0,17]-j[0,16];right[2]=0;right/=np.linalg.norm(right)
        up=np.array([0.,0.,1.]);cam=.87*np.cross(up,right)+.46*right+.2*up;cam/=np.linalg.norm(cam)
        side=np.cross(up,cam);side/=np.linalg.norm(side)
        render.basis=np.stack([side,-np.cross(cam,side),cam],axis=1)
        render.offset=np.array([290.,245.,0.])-((j[0,0]*.85+j[0,12]*.15)@render.basis)*175
    ort=Rotation.from_rotvec(a['object_axis_angle'].copy()).as_matrix()
    ob=v@ort.transpose(0,2,1)+a['object_xyz'][:,None]
    proc=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','600x440','-r','20','-i','-','-an','-c:v','libx264','-threads','2','-crf','21','-pix_fmt','yuv420p',str(path)],stdin=subprocess.PIPE)
    thumbs=[]
    for fr in range(115):
        img=np.full((440,600,3),246,np.uint8);z=np.full((440,600),-np.inf,np.float32)
        for vv,ff,col in [(corners,table_faces,(191,190,177)),(bv[fr],fk_render.sbj_model.faces,(112,169,198)),(ob[fr],f,(248,136,49))]:
            mesh(img,z,(vv@render.basis)*175+render.offset,ff,col)
        label(img,'GRAB | '+action_prompt+' | '+path.stem,(10,23),.48)
        label(img,'frame '+str(fr+1),(10,420),.5)
        proc.stdin.write(img.tobytes())
        if fr in [14,32,54,76,96,114]:thumbs.append(cv2.resize(img,(240,176)))
    proc.stdin.close();assert proc.wait()==0
    cv2.imwrite(str(path.with_suffix('.jpg')),cv2.cvtColor(np.vstack([np.hstack(thumbs[:3]),np.hstack(thumbs[3:])]),cv2.COLOR_RGB2BGR))
    idx=[list(range(22,37)),list(range(37,52))]
    distances=np.array([[cKDTree(ob[k]).query(j[k,ids])[0].min() for ids in idx] for k in range(115)])
    return j,distances
@torch.no_grad()
def decode(z):
    return decoder.decode(torch.cat([y['prefix'],z],dim=-1))[0]
def so3_mix(a,b,alpha):
    c=a.copy();changed=np.any(a['pose_axis_angle']!=b['pose_axis_angle'],axis=-1)
    if changed.any():
        ra=Rotation.from_rotvec(a['pose_axis_angle'][changed]);rb=Rotation.from_rotvec(b['pose_axis_angle'][changed])
        c['pose_axis_angle'][changed]=(ra*Rotation.from_rotvec(alpha*(ra.inv()*rb).as_rotvec())).as_rotvec()
    for k in ('root_xyz','object_xyz','object_axis_angle'):assert np.array_equal(a[k],b[k])
    return c
poseids=np.flatnonzero(ds.feature_processor.get_features_string_vector()=='poses').reshape(52,6)
def reencode(z,a,c):
    out=z.clone()
    for q in range(1,52):
        sel=np.flatnonzero(np.any(a['pose_axis_angle'][15:,q]!=c['pose_axis_angle'][15:,q],axis=-1))
        if not len(sel):continue
        ix=poseids[q];ra=Rotation.from_rotvec(a['pose_axis_angle'][15+sel,q]);rb=Rotation.from_rotvec(c['pose_axis_angle'][15+sel,q])
        mat=torch.tensor((ra.inv()*rb).as_matrix(),device=dev,dtype=z.dtype)
        zz=out[0,ix,0][:,sel].T
        raw=zz*norm.std[ix]+norm.mean[ix]
        new=raw.reshape(-1,2,3).bmm(mat).reshape(-1,6)
        out[0,torch.as_tensor(ix,device=dev)[:,None],0,torch.as_tensor(sel,device=dev)[None,:]]=((new-raw)/norm.std[ix]+zz).T
    if not torch.equal(z,out):
        # Preserve the original residual between directly predicted joints and FK.
        _,ja=body_state(a);_,jc=body_state(c)
        world=torch.as_tensor(jc[15:,1:]-ja[15:,1:],device=dev)
        full=norm.denormalize(torch.cat([y['prefix'],z],-1)[0,:,0].T)
        rates=full[:,ds.feature_processor.get_feature_mask('root_rot_vel')].reshape(-1)
        headings=torch.cat([rates[:1]*0,torch.cumsum(rates[:-1],0)])[15:]
        turn=torch.zeros((len(headings),3),device=dev);turn[:,2]=headings
        local=world @ y['tfm_processor'][0][:3,:3].to(dev) @ axis_angle_to_matrix(turn)
        ji=np.flatnonzero(ds.feature_processor.get_features_string_vector()=='joints')
        out[0,ji,0]+= (local.reshape(100,-1)/norm.std[ji]).T
    return out
def read_edit(step_dir, current):
    edited = np.load(step_dir / 'x_prime.npy', allow_pickle=False)
    if edited.dtype != current.dtype or edited.shape != current.shape:
        raise ValueError(f'{step_dir}/x_prime.npy must match x_t.npy in shape and dtype')
    edited[:context_frames] = current[:context_frames]
    return edited

def edit_state(n, t, zcur):
    """Hand the decoded state `zcur` to the editor for step n and return it with the accepted edit applied."""
    sub=F/f'step_{n+1:02d}_t{t}';sub.mkdir(exist_ok=True)
    a=to_action(decode(zcur));np.save(sub/'x_t.npy',a)
    j,dist=render(a,sub/'current.mp4')
    np.save(sub/'fk_joints.npy',j);np.save(sub/'finger_to_object_m.npy',dist)
    (sub/'prompt.txt').write_text(prompt_at(n))
    look=LOOKAHEAD and EDIT_SPACE=='xt'
    memo={}
    def forward_state(b):
        """State handed to the next denoising step for the editor's motion b: blend, re-encode, optional contact stage."""
        key=b.tobytes()
        if key not in memo:
            c=so3_mix(a,b,float(os.environ.get('HOI_ALPHA','0.2')));zz=reencode(zcur,a,c)
            if EDIT_SPACE=='xt' and (n+1) in REFINE and not np.array_equal(a,b):zz=refine(zz,n)
            memo.clear();memo[key]=(c,zz)
        return memo[key]
    def show_outcome(z,stem):
        """What the remaining deterministic steps make of state z, as preview and arrays."""
        la=to_action(decode(chain(z,n)));jj,_=render(la,sub/(stem+'.mp4'))
        np.save(sub/(stem+'.npy'),la);np.save(sub/(stem+'_fk_joints.npy'),jj)
    if look:show_outcome(zcur,'lookahead')
    (sub/'ready').touch()
    while not (sub/'reviewed').exists():
        if (sub/'preview_request').exists():
            (sub/'preview_request').unlink()
            cand=read_edit(sub, a)
            _,dd=render(cand,sub/'candidate.mp4')
            np.save(sub/'candidate_dist.npy',dd)
            np.save(sub/'candidate_fk_joints.npy',_)
            if look:show_outcome(forward_state(cand)[1],'candidate_lookahead')
            (sub/'preview_done').touch()
        time.sleep(.2)
    b=read_edit(sub, a)
    assert np.array_equal(b['pose_axis_angle'][:,0],a['pose_axis_angle'][:,0]) and all(np.isfinite(b[k]).all() for k in b.dtype.names)
    c,zz=forward_state(b);np.save(sub/'x_guided.npy',c)
    restored_path = sub / 'x_prime.restored.npy'
    np.save(restored_path, b)
    restored_path.replace(sub / 'x_prime.npy')
    if not (EDIT_SPACE=='xt' and (n+1) in REFINE):   # the contact stage moves joints on purpose
        actual=to_action(decode(zz))
        rr=Rotation.from_rotvec(actual['pose_axis_angle'].reshape(-1,3)).inv()*Rotation.from_rotvec(c['pose_axis_angle'].reshape(-1,3))
        assert np.max(rr.magnitude())<.001
    if np.array_equal(a,b):assert torch.equal(zcur,zz)
    return zz, np.array_equal(a,b)

# HOI_EDIT_SPACE=xt (default): the editor sees and edits the current noisy state, which is then denoised.
# HOI_EDIT_SPACE=x0: the editor sees and edits the model's prediction of the clean motion at this step; the
#   next state is rebuilt from the edited prediction with the DDIM update. HOI_EPS=rederive (default) takes
#   the noise direction implied by the edited prediction, HOI_EPS=keep the one of the model's own prediction.
#   HOI_EPS=invert rebuilds the next state by DDIM inversion of the edited prediction, so the remaining
#   deterministic steps reconstruct the edit instead of drifting back to the unedited solution.
EDIT_SPACE=os.environ.get('HOI_EDIT_SPACE','xt')
# HOI_LOOKAHEAD=1: next to current.mp4 the editor also gets lookahead.mp4 / lookahead.npy / lookahead_fk_joints.npy,
#   the motion the remaining steps produce from the current state, and with every preview the same for its
#   candidate (candidate_lookahead.*), computed exactly as the accepted edit will be carried forward.
LOOKAHEAD=os.environ.get('HOI_LOOKAHEAD')=='1'
EPS_MODE=os.environ.get('HOI_EPS','rederive')
KEEP_EPS=EPS_MODE=='keep'
def invert_to(x0, level):
    """Deterministic DDIM inversion of a clean motion to the state that enters timestep `level`.
    The clean motion is taken as the level-0 state (alphas_cumprod[0] is close to 1)."""
    x=x0
    for k in range(level):
        x=diff.ddim_reverse_sample(model,x,torch.tensor([k],device=dev),clip_denoised=False,model_kwargs=base['model_kwargs'],eta=0.)['sample']
    return x
# HOI_REFINE_STEPS (comma list out of 1..8, default none): after the edit of these steps the current state is
#   re-optimised for HOI_REFINE_ITERS Adam iterations (default 30, learning rate HOI_REFINE_LR, default 0.02)
#   with the contact, penetration, jitter and table losses of the body-stage noise optimisation, evaluated on
#   the motion the remaining deterministic steps produce. HOI_REFINE_KEEP (default 1.0) weights a term that
#   keeps the joint rotations of that motion close to what the edited state would give without re-optimisation.
#   HOI_REFINE_JOINTS (default all): restrict the re-optimisation to the rows of these joints in the noisy state
#   x_t (e.g. 18-51 for elbows, wrists and fingers), so the contact stage of each step does not touch the joints
#   that carry the edit; use HOI_REFINE_KEEP=0 with it.
REFINE=set(int(s) for s in os.environ.get('HOI_REFINE_STEPS','').split(',') if s)
REFINE_JOINTS=[]
REFINE_ITERS=int(os.environ.get('HOI_REFINE_ITERS','30'));REFINE_LR=float(os.environ.get('HOI_REFINE_LR','0.02'));REFINE_KEEP=float(os.environ.get('HOI_REFINE_KEEP','1.0'))
# HOI_STAGE2_ITERS (default 0 = off): a separate contact stage after the guided chain. The guided motion is kept
#   and only the rotations of HOI_STAGE2_JOINTS (default elbows, wrists and fingers: 18-51) are optimised with the
#   body-stage contact, penetration, jitter and table losses, directly on the final motion (no denoising steps).
#   The motion before this stage is saved as final_stage1.npy / guided_stage1_sd.pt.
STAGE2_ITERS=int(os.environ.get('HOI_STAGE2_ITERS','0'));STAGE2_LR=float(os.environ.get('HOI_STAGE2_LR','0.01'))
def joint_list(spec):
    out=[]
    for part in spec.split(','):
        lo,_,hi=part.partition('-');out+=list(range(int(lo),int(hi or lo)+1))
    return out
STAGE2_JOINTS=joint_list(os.environ.get('HOI_STAGE2_JOINTS','18-51'))
if os.environ.get('HOI_REFINE_JOINTS'):REFINE_JOINTS=joint_list(os.environ['HOI_REFINE_JOINTS'])
refine_log=[]
if REFINE or STAGE2_ITERS:
    crit=flow.get_dno_cond('phase2');crit.reset();crit.set_global_prefix_lst([y['prefix']])
    crit.set_current_seq([ci.smpldata_to_contact_pairs(first)[0].cut(context_frames,115)])
def chain(z,n0):
    for n in range(n0,8):
        z=diff.ddim_sample(model,z,torch.tensor([7-n],device=dev),clip_denoised=False,model_kwargs=base['model_kwargs'],eta=0.)['sample']
    return z
def contact_stage(x):
    """Optimise the chosen joints of the final motion x (normalised features of the 100 generated frames)."""
    rows=torch.as_tensor(poseids[STAGE2_JOINTS].reshape(-1),device=dev)
    d=torch.zeros((len(rows),x.shape[-1]),device=dev,requires_grad=True);opt=torch.optim.Adam([d],lr=STAGE2_LR);rec={'stage2_joints':STAGE2_JOINTS}
    def apply(d):
        xx=x.clone();xx[0,rows,0,:]=x[0,rows,0,:]+d;return xx
    for it in range(STAGE2_ITERS):
        with torch.enable_grad():
            lc,parts=crit(apply(d));loss=lc.sum()
            opt.zero_grad();loss.backward();opt.step()
        if it in (0,STAGE2_ITERS-1):rec['first' if it==0 else 'last']=dict({k:float(q.sum()) for k,q in parts.items()},total=float(lc.sum()))
    refine_log.append(rec);print('STAGE2',json.dumps(rec),flush=True)
    return apply(d.detach())
def refine(z_edit,n):
    """Re-optimise the edited state that enters step n (0-based) with the body-stage losses."""
    with torch.no_grad():ref=chain(z_edit,n)
    pose_rows=torch.as_tensor(poseids[1:].reshape(-1),device=dev)
    rec={'step':n+1}
    if REFINE_JOINTS:
        # only the rows of the chosen joints in the noisy state are free; every other entry of x_t stays as edited
        rows=torch.as_tensor(poseids[REFINE_JOINTS].reshape(-1),device=dev)
        d=torch.zeros((len(rows),z_edit.shape[-1]),device=dev,requires_grad=True);params=[d]
        def state():
            zz=z_edit.clone();zz[0,rows,0,:]=z_edit[0,rows,0,:]+d;return zz
    else:
        v=z_edit.clone().requires_grad_(True);params=[v];state=lambda:v
    opt=torch.optim.Adam(params,lr=REFINE_LR)
    for it in range(REFINE_ITERS):
        with torch.enable_grad():
            x=chain(state(),n);lc,parts=crit(x);lk=((x-ref)[0,pose_rows]**2).mean()
            loss=lc.sum()+REFINE_KEEP*lk
            opt.zero_grad();loss.backward();opt.step()
        if it in (0,REFINE_ITERS-1):
            rec['first' if it==0 else 'last']=dict({k:float(q.sum()) for k,q in parts.items()},total=float(lc.sum()),keep=float(lk))
    out=state().detach()
    rec['rel_state_change']=float((out-z_edit).norm()/z_edit.norm())
    refine_log.append(rec);print('REFINE',json.dumps(rec),flush=True)
    return out
print('alphas_cumprod',[round(float(v),4) for v in diff.alphas_cumprod],flush=True)
@torch.no_grad()
def sample(mode):
    z=noise.clone()
    for n in range(8):
        t=7-n
        tick=torch.tensor([t],device=dev)
        if mode=='guided' and EDIT_SPACE=='x0':
            out=diff.ddim_sample(model,z,tick,clip_denoised=False,model_kwargs=base['model_kwargs'],eta=0.)
            pred=out['pred_xstart']
            pred2,unchanged=edit_state(n,t,pred)
            if unchanged:
                z=out['sample']
            elif EPS_MODE=='invert':
                z=invert_to(pred2,t-1) if t>0 else pred2
            else:
                ab=float(diff.alphas_cumprod[t]);abp=float(diff.alphas_cumprod_prev[t])
                eps=(z-ab**.5*(pred if KEEP_EPS else pred2))/(1-ab)**.5
                z=abp**.5*pred2+(1-abp)**.5*eps
            continue
        if mode=='guided':
            z,_=edit_state(n,t,z)
        z=diff.ddim_sample(model,z,tick,clip_denoised=False,model_kwargs=base['model_kwargs'],eta=0.)['sample']
    sample.z=z
    sample.last=decode(z)
    return to_action(sample.last)
def save_eval_state(path):
    """SmplData of the last sampled motion, in the form hoidini/eval expects (see metrics_cases.py)."""
    sd=copy.copy(sample.last);sd.trans_obj=first[0].trans_obj;sd.poses_obj=first[0].poses_obj
    torch.save(sd.to('cpu'),path)
control=sample('baseline')
raw=to_action(second[0])
rot_error=(Rotation.from_rotvec(control['pose_axis_angle'].reshape(-1,3)).inv()*Rotation.from_rotvec(raw['pose_axis_angle'].reshape(-1,3))).magnitude().max()
assert rot_error<.001,rot_error
np.save(F/'baseline.npy',control);save_eval_state(F/'base_sd.pt')
if os.environ.get('HOI_BASELINE_ONLY'):
    print('GUIDANCE COMPLETE',flush=True);sys.exit(0)
np.save(F/'baseline_dist.npy',render(control,F/'baseline.mp4')[1])
result=sample('guided')
if STAGE2_ITERS:
    np.save(F/'final_stage1.npy',result);save_eval_state(F/'guided_stage1_sd.pt')
    with torch.no_grad():sample.last=decode(contact_stage(sample.z))
    staged=to_action(sample.last)
    moved=(Rotation.from_rotvec(result['pose_axis_angle'].reshape(-1,3)).inv()*Rotation.from_rotvec(staged['pose_axis_angle'].reshape(-1,3))).magnitude().reshape(115,52)
    locked=[q for q in range(52) if q not in STAGE2_JOINTS]
    assert moved[:,locked].max()<.001 and moved[:context_frames].max()<.001,(moved[:,locked].max(),moved[:context_frames].max())
    print('STAGE2 max change deg %.1f mean %.2f'%(np.degrees(moved.max()),np.degrees(moved[context_frames:][:,STAGE2_JOINTS].mean())),flush=True)
    result=staged
if refine_log:(F/'refine_log.json').write_text(json.dumps(refine_log,indent=1))
np.save(F/'final.npy',result);save_eval_state(F/'guided_sd.pt');np.save(F/'guided_dist.npy',render(result,F/'guided.mp4')[1])
print('GUIDANCE COMPLETE',flush=True)
