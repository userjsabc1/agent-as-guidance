# Feasibility prototype: put an edit target into the noise optimisation instead of overwriting states.
exec(open('reproduction/guidance/grab3_impl.py').read().split("control=sample('baseline')")[0])
import time as _time
T=np.load(os.environ['PROTO_TARGET'])
def chain(z,start=0):
    for n in range(start,8):
        z=diff.ddim_sample(model,z,torch.tensor([7-n],device=dev),clip_denoised=False,model_kwargs=base['model_kwargs'],eta=0.)['sample']
    return z
with torch.no_grad():
    zb=chain(noise.clone()); ab=to_action(decode(zb))
    tgt=ab.copy(); tgt['pose_axis_angle'][15:,1:]=T['pose_axis_angle'][15:,1:]
    zt=reencode(zb,ab,tgt); mask=(zt-zb).abs()>1e-6
print('PROTO features changed by the target: %d of %d'%(int(mask.sum()),mask.numel()),flush=True)
def optimise(start, iters, lr, w_keep):
    with torch.no_grad():
        z0=noise.clone()
        for n in range(start): z0=diff.ddim_sample(model,z0,torch.tensor([7-n],device=dev),clip_denoised=False,model_kwargs=base['model_kwargs'],eta=0.)['sample']
    v=z0.clone().requires_grad_(True); opt=torch.optim.Adam([v],lr=lr); t0=_time.time()
    for it in range(iters):
        with torch.enable_grad():
            x=chain(v,start)
            l_t=((x-zt)[mask]**2).mean(); l_k=((x-zb)[~mask]**2).mean(); loss=l_t+w_keep*l_k
            opt.zero_grad(); loss.backward(); opt.step()
        if it in (0,iters-1): print('PROTO start=%d it=%d target=%.5f keep=%.5f'%(start,it,float(l_t),float(l_k)),flush=True)
    with torch.no_grad(): res=to_action(decode(chain(v.detach(),start)))
    return res,_time.time()-t0,float((v.detach()-z0).norm()/z0.norm())
out=Path(os.environ['PROTO_OUT']); out.mkdir(parents=True,exist_ok=True); np.save(out/'baseline.npy',ab)
torch.cuda.reset_peak_memory_stats()
for name,start,iters,lr,wk in (('init_60',0,60,0.03,1.0),('init_150',0,150,0.03,1.0),('init_150_k5',0,150,0.03,5.0),('step3_60',2,60,0.03,1.0),('step5_60',4,60,0.03,1.0),('step7_60',6,60,0.03,1.0)):
    res,dt,rel=optimise(start,iters,lr,wk); np.save(out/(name+'.npy'),res)
    print('PROTO_DONE %s %.1fs rel_noise_change %.3f peakMB %d'%(name,dt,rel,torch.cuda.max_memory_reserved()//2**20),flush=True)
import sys; sys.exit(0)
