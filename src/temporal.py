"""One explicitly ordered Development-only head with a matched frozen encoder control."""
import hashlib,json,os,sys,time
from pathlib import Path
import run

def execute(recover=False):
    previous=run.O/'temporal_dev'
    d=run.O/('temporal_dev_schema_recovery' if recover else 'temporal_dev');d.mkdir(exist_ok=False)
    import numpy as np, torch
    import torch.nn as nn
    import torch.nn.functional as F
    from run_p4_1_sampler_screening_v1 import JointCache
    from run_p4_2_architecture_comparison_v1 import load_s0_plans
    from run_p8_e1_multiseed_v1 import set_seed
    from run_p6_2_robustness_v1 import metrics_for
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    pretrained=Path(torch.hub.get_dir())/'checkpoints/shufflenetv2_x1-5666bf0f80.pth'
    assert pretrained.is_file() and run.h(pretrained).startswith('5666BF0F')
    run.dump(d/'FREEZE.json',dict(role='Development only; no held-out tensor/labels',encoder='ImageNet V1 ShuffleNetV2 x1.0 frozen',encoder_file_sha256=run.h(pretrained),
       A0='Linear(1024,64) + ReLU per frame + Mean + Linear(64,2)',
       A1='same projection + ReLU; extra depthwise Conv1d(64,64,3,padding=1,groups=64) residual+ReLU; Mean + Linear(64,2)',
       sampling='same historical 16 target ROIs per pair',seeds=run.SEEDS,optimization='paired S0 lists; AdamW .001; weight_decay .0001; CE; max20 min4 patience4',
       shuffle='SHA256 fixed permutation from record ID, only during held-in evaluation',only_one_new_temporal_model=True))
    c=JointCache();rows0=c.gradient+c.development;assert len(rows0)==7339
    plans,_=load_s0_plans(c);m=run.network('b0_matched',False).eval()
    if recover:
        cache_path=previous/'frozen_dev_features.pt'
        assert not (previous/'RESULTS.json').exists() and cache_path.is_file()
        feat=torch.load(cache_path,map_location='cpu',weights_only=True)
        run.dump(d/'PRIOR_ABORT.json',dict(scope='optional CPU Development head train',exception='KeyError: class',after='first A0 epoch before any valid statistics/checkpoint',feature_cache_sha256=run.h(cache_path),feature_encoder_forwards_repeated=0))
    else:
        encoded=[]
        with torch.inference_mode():
            for n in range(0,len(rows0),16):
                x,_=c.batch([r['record_id'] for r in rows0[n:n+16]],torch.device('cpu'))
                a=x.reshape(-1,1,64,64).expand(-1,3,-1,-1)
                encoded.append(m.encoder((a-m.imagenet_mean)/m.imagenet_std).reshape(len(x),16,1024).clone())
        feat=torch.cat(encoded,0);cache_path=d/'frozen_dev_features.pt'
        with cache_path.open('xb') as p:torch.save(feat,p)
    assert len(feat)==7339 and torch.isfinite(feat).all()
    by={r['record_id']:i for i,r in enumerate(rows0)}
    y=torch.tensor([int(r['label']) for r in rows0])
    perms=torch.stack([torch.from_numpy(np.random.default_rng(int.from_bytes(hashlib.sha256(('P1-ORDER|'+r['record_id']).encode()).digest()[:8],'big')).permutation(16)) for r in c.development])
    class Head(nn.Module):
        def __init__(self,mode):
            super().__init__();self.embed=nn.Linear(1024,64);self.clf=nn.Linear(64,2)
            self.temporal=nn.Conv1d(64,64,3,padding=1,groups=64) if mode=='A1_conv' else None
        def forward(self,e):
            v=F.relu(self.embed(e))
            if self.temporal is not None:v=F.relu(v+self.temporal(v.transpose(1,2)).transpose(1,2))
            return self.clf(v.mean(1))
    def validate(m,shuffled=False):
        with torch.inference_mode():
            x=feat[len(c.gradient):]
            if shuffled:x=x.gather(1,perms[:,:,None].expand(-1,-1,x.shape[-1]))
            p=m(x).argmax(1).tolist()
        q=[{'record_id':r['record_id'],'dataset':r['dataset'],'label':int(r['label']),'class':r['class'],'source_group':r['source_group'],'prediction':pr} for r,pr in zip(c.development,p)]
        a=metrics_for(q);return a['joint_source_video_equal_macro_f1'],q
    reports=[]
    for s in run.SEEDS:
        for a in ('A0_mean','A1_conv'):
            set_seed(s);model=Head(a);opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
            best=-1.; stale=0
            for e in range(1,21):
                for ids in plans[str(e)]:
                    ix=[by[i] for i in ids];assert max(ix)<len(c.gradient)
                    opt.zero_grad(set_to_none=True); loss=F.cross_entropy(model(feat[ix]),y[ix]);assert torch.isfinite(loss); loss.backward();opt.step()
                val,_=validate(model)
                if val>best+1e-12:
                    best=val;stale=0;state={k:v.detach().clone() for k,v in model.state_dict().items()};ep=e
                else:stale+=1
                if e>=4 and stale>=4:break
            model.load_state_dict(state);ordered,po=validate(model);shuffled,ps=validate(model,True)
            p=d/(a+f'_{s}.pth');torch.save(state,p)
            run.dump(d/(a+f'_{s}_predictions.json'),dict(ordered=po,shuffled=ps))
            reports.append(dict(seed=s,model=a,development_ordered_macro_f1=ordered,development_shuffled_macro_f1=shuffled,order_drop=ordered-shuffled,
                     head_parameters=sum(v.numel() for v in model.parameters()),label_disagreement=sum(x['prediction']!=y['prediction'] for x,y in zip(po,ps)),
                     checkpoint_sha256=run.h(p),epochs=e,selected_epoch=ep))
            run.dump(d/'RESULTS.json',reports)
    run.dump(d/'COMPLETE.json',dict(status='COMPLETE_DEVELOPMENT_ONLY',head_runs=len(reports),features=len(feat),physical_cache_encoder_calls=0 if recover else (len(feat)+15)//16,cache_sha256=run.h(cache_path),heldout_forward=0))

if __name__=='__main__':execute(sys.argv[1:]==['--schema-recovery'])
