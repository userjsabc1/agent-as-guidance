import os
exec(open('reproduction/guidance/hoi_capture.py').read())
from functools import partial
import pickle
from transformers import AutoModel,AutoConfig,DistilBertTokenizer
from hoidini.closd.diffusion_planner.model.BERT.BERT_encoder import BERT
def init_text(self,modelpath):
    torch.nn.Module.__init__(self)
    self.tokenizer=DistilBertTokenizer.from_pretrained(os.environ.get('HOI_BERT_PATH','distilbert-base-uncased'))
    self.text_model=AutoModel.from_config(AutoConfig.from_pretrained(os.environ.get('HOI_BERT_PATH','distilbert-base-uncased')))
BERT.__init__=init_text
import hoidini.geometry3d.hands_intersection_loss as hil
import hoidini.geometry3d.penetration_loss as penetration
inside_full=penetration.points_inside_mesh
@torch.no_grad()
def inside_chunked(points, meshes, ray_direction):
    return torch.cat([inside_full(points[k:k+2],meshes[k:k+2],ray_direction) for k in range(0,len(points),2)])
penetration.points_inside_mesh=inside_chunked
hil.CACHE_DIR_PATH='/tmp/hoidini_tmp'
from hoidini.cphoi.samplers.samplers import InferenceJob
from hoidini.datasets.grab.grab_utils import load_mesh
from hoidini.amasstools.geometry import axis_angle_to_matrix
from hoidini.cphoi.cphoi_dataset import TfmsManager
from hoidini.cphoi.cphoi_utils import FeaturesDecoderWrapper
from hoidini.datasets.smpldata import SmplModelsFK
from hoidini.resource_paths import GRAB_DATA_PATH
cfg=OmegaConf.load('hoidini/configs/0_base_config.yaml')
training(cfg)
dev=torch.device('cuda:0')
torch.manual_seed(20261219);np.random.seed(20261219)
norm=ci.Normalizer.from_dir(cfg.train.save_dir,device=dev)
model=ci.CPHOI(100,15,norm.n_feats,cfg.train.layers,cfg.train.cond_mask_prob)
ci.load_saved_model(model,cfg.model_path,use_avg=True)
model=ci.ClassifierFreeSampleModel(model).to(dev).eval()
model.requires_grad_(False)
ds=ci.LazyInferenceDataset(GRAB_DATA_PATH,512,ci.Normalizer.from_dir(cfg.train.save_dir),'cphoi')
diff=ci.create_gaussian_diffusion(cfg.train,None)
assert diff.num_timesteps==8
fk=SmplModelsFK.create('smplx',101,dev)
fk_render=SmplModelsFK.create('smplx',115,dev)
for i,path in enumerate(json.loads((root/os.environ.get('HOI_CASES','cases.json')).read_text())):
    name=path.split('__')[4];subj,act=name.split('_',1)
    if name!=os.environ['CASE_NAME']:continue
    folder=root/name/os.environ.get('HOI_GUIDANCE_TAG','guidance_l020')
    print('CASE',name,flush=True)
    p=pickle.load(open(path,'rb'))
    job=InferenceJob(grab_seq_path=str(Path(GRAB_DATA_PATH)/subj/(act+'.npz')),text=p['text'],n_frames=115,start_frame=p['start_frame'])
    dp=ds.get_datapoint(job)
    _,kwargs=ci.collate_smplrifke_mdm([dp],pred_len=100,context_len=15,enforce_motion_length=115)
    ci.model_kwargs_to_device(kwargs,dev)
    y=kwargs['y']
    with torch.no_grad():
        y['obj_emb']=model.object_encoder(y['obj_points'])
        y['text_embed']=model.encode_text(y['text'])
    y['scale']=torch.tensor([3.],device=dev)
    tfm=TfmsManager(ds.feature_processor,y['tfm_processor'],norm)
    decoder=FeaturesDecoderWrapper(ds.feature_processor,norm,y['tfm_processor'])
    geom=ci.get_cphoi_geometries_batch(kwargs,n_simplify_object=cfg.n_simplify_object)
    losses1=ci.get_phase1_loss_comps(cfg,None,kwargs,[115])
    losses2=ci.get_phase2_loss_comps(cfg,None,geom)
    cfg.dno_options_phase1.num_opt_steps=int(os.environ.get('HOI_OPT_STEPS','200'));opt1=ci.instantiate(cfg.dno_options_phase1)
    cfg.dno_options_phase2.num_opt_steps=int(os.environ.get('HOI_OPT_STEPS','200'));opt2=ci.instantiate(cfg.dno_options_phase2)
    flow=ci.SamplingFlow(cfg,diff,decoder,model,fk,20261219+i,kwargs,[115],(1,norm.n_feats,1,115),tfm,opt1,opt2,losses1,losses2,geom,None)

    from pathlib import Path
    hook=diff.ddim_sample_loop_progressive
    last={}
    def remember(*args,**kw):
        last.update(args=args,kw=dict(kw,noise=kw['noise'].detach().clone(),enable_grad=False))
        yield from hook(*args,**kw)
    diff.ddim_sample_loop_progressive=remember
    assert folder.is_dir()
    obj_name=dp['metadata']['object_name']
    action_prompt=p['text']
    cache=folder/'dno.pt'
    phase1_file=folder/'phase1.pt'
    if phase1_file.exists():
        first=torch.load(phase1_file,weights_only=False)
    else:
        first=flow.phase1()
        torch.save(first,phase1_file)
    torch.cuda.empty_cache()
    # The second stage is conditioned on this object's optimized path.
    if cache.exists():
        second,kw=torch.load(cache,weights_only=False)
        last['kw']=kw
    else:
        second=flow.phase2(first)
        torch.save((second,last['kw']),cache)
    torch.cuda.empty_cache()
    diff.ddim_sample_loop_progressive=hook
    print("Optimized both phases; captured final phase2 solver input.",flush=True)
    exec(compile(open('reproduction/guidance/grab3_impl.py').read(),'reproduction/guidance/grab3_impl.py','exec'))
