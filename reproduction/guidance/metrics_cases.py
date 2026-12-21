"""Official HOIDiNi metrics for any list of cases and any run tag (generalises metrics3.py).

Reads the SmplData files the sampler writes at the end of a run (base_sd.pt, guided_sd.pt in the tag folder).
    python reproduction/guidance/metrics_cases.py TAG [CASES_JSON] [MODES]
MODES is a comma list out of base,guided (default both when present). Writes metrics_official_TAG.json.
Note: FID and diversity need many cases to be meaningful.
"""
from pathlib import Path
import json, types, sys, os
import numpy as np
import torch
tag=sys.argv[1]; cases_json=sys.argv[2] if len(sys.argv)>2 else 'cases.json'; modes=(sys.argv[3] if len(sys.argv)>3 else 'base,guided').split(',')
sys.argv=sys.argv[:1]
from hoidini.eval import eval as ev
root=Path('reproduction/grab_denoising')
names=[p.split('__')[4] for p in json.loads((root/cases_json).read_text())]
out={}
args=ev.get_args()
ev.args=args
for mode in modes:
    names_m=[n for n in names if (root/n/tag/f'{mode}_sd.pt').exists()]
    if not names_m: continue
    torch.manual_seed(15); np.random.seed(15)
    e=ev.Evaluator(mode,[],args)
    e.dataset.data=[d for d in e.dataset.data if d['name'].replace('/','_') in names_m]
    N=len(e.dataset)
    def read(self,name,text,mode=mode):
        sd=torch.load(root/name.replace('/','_')/tag/f'{mode}_sd.pt', weights_only=False)
        ev.add_joints_to_smpldata(sd)
        return sd
    e._sample_us=types.MethodType(read,e)
    with torch.no_grad():
        e.proccess()
        pred=e.our_action_pred_gen.reshape(N,-1)
        target=e.intent_gt.reshape(N,-1).argmax(-1)
        ranks=(pred>pred.gather(1,target[:,None])).sum(1)+1
        pred_gt=e.our_action_pred_gt.reshape(N,-1)   # the same classifier on the real GRAB motion of each case
        ranks_gt=(pred_gt>pred_gt.gather(1,target[:,None])).sum(1)+1
        aves=[ev.calc_AVE(j,k).item() for j,k in zip(e.joints_gen,e.joints_gt)]
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            fid=ev.evaluate_fid_our(e.our_activations_gt,e.our_activations_gen).item() if N>1 else float('nan')
        np.random.seed(2026)
        try: div=ev.calculate_diversity_(e.our_activations_gen,e.intent_gt,29).item()   # 29 as in metrics3.py
        except Exception: div=float('nan')
        out[mode]=dict(n=N,fid=fid,ave=float(np.mean(aves)),ira_percent=100*(ranks==1).sum().item()/N,diversity=div,
                       geometry=e._calc_interaction_metrics()['dist_gen'],
                       ira_percent_real_motion=100*(ranks_gt==1).sum().item()/N,
                       cases={n:dict(ave=a,rank=r,rank_real_motion=g) for n,a,r,g in zip(e.names,aves,ranks.tolist(),ranks_gt.tolist())})
    print(mode,{k:v for k,v in out[mode].items() if k!='cases'},flush=True)
    del e
(root/f'metrics_official_{tag}.json').write_text(json.dumps(out,indent=2))
