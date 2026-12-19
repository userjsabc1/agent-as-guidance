from pathlib import Path
import json, types
import numpy as np
import torch
from hoidini.eval import eval as ev
root=Path('reproduction/grab_denoising')
names=[p.split('__')[4] for p in json.loads((root/'cases.json').read_text())]
out={}
args=ev.get_args()
ev.args=args
for mode in ['base','guided']:
 torch.manual_seed(15)
 np.random.seed(15)
 e=ev.Evaluator(mode,[],args)
 e.dataset.data=[d for d in e.dataset.data if d['name'].replace('/','_') in names]
 assert len(e.dataset)==3
 def read(self,name,text):
    sd=torch.load('/tmp/grab3eval_'+mode+'_'+name.replace('/','_')+'.pt', weights_only=False)
    ev.add_joints_to_smpldata(sd)
    return sd
 e._sample_us=types.MethodType(read,e)
 with torch.no_grad():
    e.proccess()
    if mode=='base': gtref=e.our_activations_gt.clone()
    else: assert torch.allclose(gtref,e.our_activations_gt)
    pred=e.our_action_pred_gen.reshape(3,-1)
    target=e.intent_gt.reshape(3,-1).argmax(-1)
    ranks=(pred>pred.gather(1,target[:,None])).sum(1)+1
    aves=[ev.calc_AVE(j,k).item() for j,k in zip(e.joints_gen,e.joints_gt)]
    x=e.our_activations_gt.reshape(3,-1).cpu().double().numpy()
    y=e.our_activations_gen.reshape(3,-1).cpu().double().numpy()
    xc=x-x.mean(0);yc=y-y.mean(0)
    fid=((x.mean(0)-y.mean(0))**2).sum()+((xc**2).sum()+(yc**2).sum()-2*np.linalg.svd(xc@yc.T,compute_uv=False).sum())/2
    np.random.seed(2026)
    div=ev.calculate_diversity_(e.our_activations_gen,e.intent_gt,29).item()
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        official=ev.evaluate_fid_our(e.our_activations_gt,e.our_activations_gen).item()
    assert abs(official-fid)<1e-4
    out[mode]=dict(fid=official,ave=np.mean(aves),ira_percent=100*(ranks==1).sum().item()/3,diversity=div,geometry=e._calc_interaction_metrics()['dist_gen'],cases={n:dict(ave=a,rank=r) for n,a,r in zip(e.names,aves,ranks.tolist())})
    print(out[mode],flush=True)
 (root/'guidance_l020_metrics_3cases.json').write_text(json.dumps(out,indent=2))
 del e
