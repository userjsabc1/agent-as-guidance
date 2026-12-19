import copy
from scipy.spatial.transform import Rotation
F=folder
def cpu(a):return a.detach().cpu().numpy()
base=last['kw'].copy()
noise=base.pop('noise')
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

with torch.no_grad():
 for mode,file in [('base','baseline.npy'),('guided','final.npy')]:
    z=noise.clone()
    for n in range(8):
        t=7-n
        if mode=='guided':
            sub=F/f'step_{n+1:02d}_t{t}'
            z=reencode(z,np.load(sub/'x_t.npy'),np.load(sub/'x_guided.npy'))
        z=diff.ddim_sample(model,z,torch.tensor([t],device=dev),clip_denoised=False,model_kwargs=base['model_kwargs'],eta=0.)['sample']
    sd=decode(z)
    actual=to_action(sd)
    saved=np.load(F/file)
    for field in saved.dtype.names:
        assert np.allclose(saved[field],actual[field],atol=0.0001),(field,name)
    sd.trans_obj=first[0].trans_obj
    sd.poses_obj=first[0].poses_obj
    torch.save(sd.to('cpu'),'/tmp/grab3eval_'+mode+'_'+name+'.pt')
