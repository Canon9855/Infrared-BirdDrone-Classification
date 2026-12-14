"""One revision run; new artifacts only. No frozen stage entrypoint is re-executed."""
from collections import Counter,defaultdict
import argparse, copy, csv, gzip, hashlib, json, math, os, random, sys, time, traceback
from pathlib import Path
from statistics import mean

import resource as gpu

ROOT=Path.cwd(); HERE=Path(__file__).resolve().parent; O=ROOT/'artifacts/sivp_rev_p1_fast_v2'; E=ROOT/'experiments'; SRC=ROOT/'src'
sys.path.insert(0,str(SRC))
P9=E/'stage25_p9_supplementary_baselines_v1'; P7=E/'stage21_p7_robust_training_v1/p7_two_run_screening_v1'; P5=E/'stage19_p5_mature_light_v1/p5_1_mature_light_screening_seed42_v1'
OLD=E/'stage24_p8_e4_final_test_single_use_v1'; F=E/'stage23_p8_e4_freeze_v1'; SEEDS=(42,3407,2027); BAT=8
MODEL_NAMES=('r2plus1d18','b0_matched','b1_noise_scale','mobilenetv3_small')

def h(p):
    digest=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):digest.update(b)
    return digest.hexdigest().upper()
def j(p):return json.loads(p.read_bytes())
def dump(p,x):
    p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf8');os.replace(t,p)
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def log(stage,**x):gpu.append(O/'EXECUTION.jsonl',dict(stage=stage,utc=gpu.gstamp(),**x))
def path_for(name,seed):
    if name=='r2plus1d18':return P9/'results_v1/r2plus1d18'/f'seed_{seed}'/'best_model.pth'
    if seed==42 and name=='mobilenetv3_small':return P5/'l1_mobilenet_v3_small/best_model.pth'
    if seed==42 and name=='b1_noise_scale':return P7/'p7_b1_noise_scale/best_model.pth'
    return O/'training'/name/str(seed)/'best_model.pth'

def setup():
    O.mkdir(exist_ok=True)
    if (O/'FROZEN_EVALUATION_PROTOCOL.json').exists():raise RuntimeError('freeze may not be overwritten')
    # Bind prior checkpoints/archives without loading them. New arms stay defined independently of test results.
    models={}
    for name in MODEL_NAMES:
        for seed in SEEDS:
            p=path_for(name,seed); key=f'{name}/{seed}';models[key]={'path':p.relative_to(ROOT).as_posix()}
            if p.exists():
                x=h(p)
                expected=(j(p.with_name('metrics.json'))['checkpoint_sha256'] if name=='r2plus1d18' else
                          j(p.with_name('training_summary.json'))['checkpoint']['sha256'] if name=='b1_noise_scale' else
                          'F48159CCFB7FD53EBB4615FAC1F7A716246FDFC790042EB63E3021EABB2D54B3')
                assert x==expected.upper();models[key].update(sha256=x,bytes=p.stat().st_size,identity='EXISTING_SEALED')
            else:models[key]['identity']='PENDING_BOUND_DEVELOPMENT_CHECKPOINT'
    past=j(OLD/'PREDICTION_SEAL_MANIFEST.json')['prediction_files'];role={}
    for ds in ('LAT','External'):
        p=OLD/'predictions_staging'/f'{ds}__m2_resnet18_mean__seed_42.csv';m=next(x for x in past if x['path']==p.relative_to(ROOT).as_posix())
        assert h(p)==m['sha256'];role[ds]=dict(local_path=m['path'],sha256=m['sha256'])
    keys={n:set() for n in ('LAT','External')}
    for d,v in role.items():
        rr=[x for x in rows(ROOT/v['local_path']) if x['condition']=='clean'];v['window_count']=len(rr);keys[d]={x['source_group'] for x in rr}
    import gzip
    jp=E/'stage17_p4_lite_v1/p4_0/p4_joint_train_development_manifest_v1.csv.gz'
    with gzip.open(jp,'rt',encoding='utf-8-sig') as f:
        for x in csv.DictReader(f):assert x['role'] in ('gradient','development') and x['native_source_group'] not in keys[x['dataset']]
    publication=j(F/'P8_E4_INFERENCE_STATISTICS_FREEZE_V1.json');conditions=publication['synthetic_corruption_decision']['conditions']
    assert len(conditions)==11 and sum(q['window_count'] for q in role.values())==1851
    sources=[HERE/'run.py',HERE/'resource.py',*(SRC/x for x in ('run_p8_e4_final_test_v1.py','p9_supplementary_models_v1.py','p5_1_mature_light_models_v1.py','run_p6_2_robustness_v1.py','run_p7_robust_training_v1.py','p7_augmentations_v1.py','run_p4_1_sampler_screening_v1.py','p8_e4_statistics_v1.py'))]
    dump(O/'FROZEN_EVALUATION_PROTOCOL.json',dict(status='FROZEN_BEFORE_NEW_HELD_OUT',policy='Reviewer-requested supplementary evaluation; no historical edits',
        conditions=conditions,roles=role,models=models,seed_order=SEEDS,condition_order='frozen historical order; each arm model then domain then condition',
        batch_size=BAT,corruption_batch_size=64,device='cuda:0 RTX 3060',input='frozen 16x1x64x64 target-only',score='frozen E4 group-equal and dataset-equal metrics; Argmax, no test selection',
        budget_each_arm_clips=61083,budget_total_model_clips=244332,training=dict(batch=16,epochs_max=20,epochs_min=4,patience=4,optimizer='AdamW',loss='unweighted CE',
           lr_encoder=1e-4,lr_head=1e-3,weight_decay=1e-4,sampler='original frozen S0 plan for all seeds',amp=False,
           B1_scheme='P7 original augmentation seed namespace 42 is kept constant; training seed changes',
           B0_scheme='same no-augmentation architecture, S0, seed, panel ranking and eligibility as matched B1; all three B0 new; originals stay untouched',
           reference_for_panel='constant historical P7 anchor and thresholds for all arms/seeds to retain the original B1 selection; B0/B1 paired on same seed'),
        heldout_group_overlap=0,source_hashes={x.relative_to(ROOT).as_posix():h(x) for x in sources},gravity='stop affected arm if identity or data fail; no retries',gpu=gpu.LIMIT))

def prepare(recovery=False):
    # CPU-only stage. No torch.cuda calls or model construction.
    import cv2,numpy as np
    import run_p8_e4_final_test_v1 as er
    f=j(O/'FROZEN_EVALUATION_PROTOCOL.json');d=O/'test_cache'
    if recovery:
        assert (O/'prepare.exit.json').exists() and j(O/'prepare.exit.json')['exit']==1 and d.is_dir() and not any(d.iterdir())
        import mcos_decoder
        files=j(E/'stage24_p8_e4_runner_v1_2/P8_E4_RUNNER_GATE_CANDIDATE_V1.json')['external_annotation_decoder']['module_files']
        assert all(h(Path(x['path']))==x['sha256'] for x in files) and Path(mcos_decoder.__file__).resolve()==Path(files[0]['path']).resolve()
        log('CPU_IMPORT_RECOVERY_NO_PRIOR_WINDOW_ACCESS',decoder='bound historical .venv MCOS')
    else:d.mkdir(exist_ok=False)
    cv2.setNumThreads(1);t=time.monotonic();proof={}
    for ds,fn in [('External',er._materialize_external_test),('LAT',er._materialize_lat_test)]:
        p=d/(ds+'.npy');a,ix=fn(p);expect=f['roles'][ds]
        ref=ROOT/expect['local_path'];assert h(ref)==expect['sha256']
        get=lambda r:(r['record_id'],r['window_id'],r['source_group'],r['video_id'],int(r['label']))
        hist=[get(x) for x in rows(ref) if x['condition']=='clean'];assert [get(x) for x in ix]==hist
        assert a.shape==(expect['window_count'],16,64,64) and a.dtype==np.uint8
        ixp=d/(ds+'.json');dump(ixp,ix);proof[ds]=dict(windows=len(ix),cache_sha256=h(p),windows_sha256=h(ixp));del a
    dump(d/'SEALED.json',proof);log('TEST_ROI_CACHE_SEALED',wall_sec=time.monotonic()-t,windows=1851,new_model_forwards=0)

def context():
    import torch
    torch.set_num_threads(2);torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    assert torch.cuda.is_available() and 'RTX 3060' in torch.cuda.get_device_name(0)
    log('CUDA_CONTEXT',device=torch.cuda.get_device_name(0),torch=str(torch.__version__),cuda=torch.version.cuda)
    return torch,torch.device('cuda:0')

def network(name,loading):
    from unittest.mock import patch
    import torchvision.models as vm
    import torchvision.models.video as vv
    import p9_supplementary_models_v1 as pm
    import p5_1_mature_light_models_v1 as lm
    if name=='r2plus1d18':
        assert loading
        with patch.object(pm,'r2plus1d_18',lambda **_:vv.r2plus1d_18(weights=None)):return pm.R2Plus1D18TargetClip()
    config='l1_mobilenet_v3_small' if name=='mobilenetv3_small' else 'l2_shufflenet_v2_x1_0'
    if not loading:
        want='mobilenet_v3_small-047dcff4.pth' if name=='mobilenetv3_small' else 'shufflenetv2_x1-5666bf0f80.pth'
        import torch
        assert (Path(torch.hub.get_dir())/'checkpoints'/want).is_file(),'local initialization required; no downloads'
        return lm.model_for_configuration(config)
    with patch.object(lm,'mobilenet_v3_small',lambda **_:vm.mobilenet_v3_small(weights=None)),patch.object(lm,'shufflenet_v2_x1_0',lambda **_:vm.shufflenet_v2_x1_0(weights=None)):
        return lm.model_for_configuration(config)

def identify(name,seed):
    f=j(O/'FROZEN_EVALUATION_PROTOCOL.json');p=path_for(name,seed);frozen=f['models'][f'{name}/{seed}'];digest=h(p)
    assert p.relative_to(ROOT).as_posix()==frozen['path']
    if 'sha256' in frozen:assert digest==frozen['sha256']
    else:assert digest==j(p.with_name('training_receipt.json'))['sha256']
    return p,digest

def train_arm(name):
    torch,device=context()
    import torch.nn.functional as Fnn
    import numpy as np
    from run_p4_1_sampler_screening_v1 import JointCache,source_equal_metrics
    from run_p4_2_architecture_comparison_v1 import load_s0_plans
    from run_p8_e1_multiseed_v1 import set_seed
    from run_p7_robust_training_v1 import optimizer_for,panel_evaluation,panel_rank,evaluate_condition
    from p7_augmentations_v1 import augment_batch
    cache=JointCache();plans,ident=load_s0_plans(cache)
    anchor=j(E/'stage20_p6_cpu_edge_v1/p6_2_robustness_v1/completion.json')['metrics']['l2_shufflenet_v2_mean']['clean']['dataset_class_recalls']
    for seed in SEEDS:
        p=path_for(name,seed)
        if seed==42 and name in ('b1_noise_scale','mobilenetv3_small'):
            identify(name,seed);log('TRAIN_SEED_REUSED',arm=name,seed=seed);continue
        p.parent.mkdir(parents=True,exist_ok=False);set_seed(seed);m=network(name,False).to(device);opt=optimizer_for(m);best=None;history=[];stale=0;started=time.monotonic();steps=0
        torch.cuda.reset_peak_memory_stats(device)
        for ep in range(1,21):
            m.train();losses=[]
            for ids in plans[str(ep)]:
                assert all(cache.by_id[i]['role']=='gradient' for i in ids)
                inp,y=cache.batch(ids,device)
                if name=='b1_noise_scale':inp,_=augment_batch(inp,ids,'p7_b1_noise_scale',ep)
                opt.zero_grad(set_to_none=True);loss=Fnn.cross_entropy(m(inp),y)
                if not torch.isfinite(loss):raise RuntimeError('nonfinite training loss')
                loss.backward();opt.step();steps+=1;losses.append(float(loss.detach().cpu()))
            if name=='mobilenetv3_small':
                clean,_=evaluate_condition(m,cache,device,'clean');rank=(clean['joint_source_video_equal_macro_f1'],-ep);panel=clean
            else:panel=panel_evaluation(m,cache,device);rank=panel_rank(panel,anchor,ep)
            if best is None or rank>best[0]:
                best=(rank,ep,{k:v.detach().cpu().clone() for k,v in m.state_dict().items()},panel);stale=0
            else:stale+=1
            row=dict(epoch=ep,loss=mean(losses),best_epoch=best[1],rank=rank,train_updates=steps);history.append(row)
            dump(p.with_name('history.json'),history);log('DEVELOPMENT_EPOCH',arm=name,seed=seed,**row)
            if ep>=4 and stale>=4:break
        torch.save(dict(model_state_dict=best[2],configuration=name,seed=seed,selected_epoch=best[1]),p)
        torch.cuda.synchronize();dump(p.with_name('training_receipt.json'),dict(sha256=h(p),seed=seed,model=name,chosen_epoch=best[1],development=best[3],
             epochs=len(history),steps=steps,training_seconds=time.monotonic()-started,peak_allocated=torch.cuda.max_memory_allocated(device),heldout_access=False))
        log('TRAINING_COMPLETE',arm=name,seed=seed,epochs=len(history),steps=steps,wall_sec=time.monotonic()-started);del m,opt,best;torch.cuda.empty_cache()

def inference_arm(name):
    global np
    torch,device=context();import numpy as np
    from run_p6_2_robustness_v1 import apply_condition
    f=j(O/'FROZEN_EVALUATION_PROTOCOL.json');cache=O/'test_cache';manifest=j(cache/'SEALED.json');sets={}
    for ds in ('External','LAT'):
        p=cache/(ds+'.npy');q=cache/(ds+'.json');assert h(p)==manifest[ds]['cache_sha256'] and h(q)==manifest[ds]['windows_sha256']
        sets[ds]=(np.load(p,mmap_mode='r'),j(q))
    p=O/'predictions'/name;p.mkdir(parents=True,exist_ok=False); receipts=[];physical=clips=0
    started=time.monotonic()
    for seed in SEEDS:
        checkpoint,digest=identify(name,seed);m=network(name,True);payload=torch.load(checkpoint,map_location='cpu',weights_only=True)
        assert int(payload['seed'])==seed;m.load_state_dict(payload['model_state_dict'],strict=True);m.to(device).eval()
        for ds,(a,ids) in sets.items():
            for ci,condition in enumerate(f['conditions']):
                path=p/f'{seed}__{ds}__{condition["name"]}.csv.gz';g=torch.Generator(device=device).manual_seed(420000+ci) if condition['family']=='gaussian_noise' else None
                with gzip.open(path,'xt',encoding='utf-8',newline='') as out,torch.inference_mode():
                    w=csv.DictWriter(out,['model','seed','dataset','condition','record_id','source_group','video_id','label','prediction','drone_probability']);w.writeheader();n=nb=0
                    for start in range(0,len(a),64):
                        x=torch.from_numpy(np.asarray(a[start:start+64],dtype=np.float32)/255.).unsqueeze(2).to(device)
                        x=apply_condition(x,condition,g)
                        for k in range(0,len(x),BAT):
                            b=x[k:k+BAT];physical+=1;clips+=len(b);nb+=1
                            logits=m(b);assert logits.shape==(len(b),2) and torch.isfinite(logits).all()
                            v=torch.softmax(logits,1)[:,1].cpu().tolist(); pred=logits.argmax(1).cpu().tolist()
                            for meta,y,pr in zip(ids[start+k:start+k+len(b)],pred,v):
                                w.writerow(dict(model=name,seed=seed,dataset=ds,condition=condition['name'],record_id=meta['record_id'],source_group=meta['source_group'],video_id=meta['video_id'],label=meta['label'],prediction=y,drone_probability=pr));n+=1
                    assert n==len(ids)
                receipt=dict(file=path.relative_to(ROOT).as_posix(),sha256=h(path),seed=seed,dataset=ds,condition=condition['name'],n=n,batches=nb,checkpoint=digest)
                receipts.append(receipt);dump(p/'CONDITION_RECEIPTS.json',receipts);log('INFERENCE_CONDITION_SEALED',arm=name,physical_total=physical,clip_total=clips,**receipt)
        del m,payload;torch.cuda.empty_cache()
    assert clips==f['budget_each_arm_clips'] and len(receipts)==66
    dump(p/'SEAL.json',dict(conditions=receipts,physical_forwards=physical,clip_equivalent=clips,elapsed_sec=time.monotonic()-started,status='COMPLETE'))
    log('ARM_SEALED',arm=name,physical=physical,clip=clips,wall_sec=time.monotonic()-started)

def child(task,name=None):
    sub=[sys.executable,'-B',str(Path(__file__).resolve()),task]+([name] if name else [])
    mode=(task+'_'+(name or '')).rstrip('_');p=O/(mode+'.attempt.json');t=time.monotonic()
    if p.exists():raise RuntimeError('attempt already consumed')
    if task in ('infer','train'):gpu.admit(O,mode)
    dump(p,dict(utc=gpu.gstamp(),status='STARTED_ONCE',task=task,arm=name))
    import subprocess
    with (O/(mode+'.log')).open('xb') as f:
        q=subprocess.run(sub,stdout=f,stderr=subprocess.STDOUT,cwd=ROOT)
    dump(O/(mode+'.exit.json'),dict(exit=q.returncode,wall_sec=time.monotonic()-t,status='PASS' if not q.returncode else 'FAILED_EXECUTION'))
    log('TASK_EXIT',task=task,arm=name,returncode=q.returncode);return q.returncode==0

def schedule():
    if not (O/'FROZEN_EVALUATION_PROTOCOL.json').exists():setup()
    if not (O/'test_cache/SEALED.json').exists():
        prep=child('prepare')
    else:prep=True
    if prep:child('infer','r2plus1d18')
    for name in ('b1_noise_scale','b0_matched','mobilenetv3_small'):
        ok=child('train',name)
        if ok and prep:child('infer',name)
    dump(O/'SCHEDULE_COMPLETE.json',dict(utc=gpu.gstamp(),status='SCHEDULER_FINISHED',automatic_retries=0))

def inference_schedule():
    assert (O/'test_cache/SEALED.json').exists()
    # The first supervisor is still handling the independent Development arms.
    # Serialize with it rather than racing two 30-second GPU admissions.
    while not (O/'SCHEDULE_COMPLETE.json').exists():time.sleep(5)
    child('infer','r2plus1d18')
    for name in ('b1_noise_scale','b0_matched','mobilenetv3_small'):
        while not (O/('train_'+name+'.exit.json')).exists() and not (O/'SCHEDULE_COMPLETE.json').exists():time.sleep(3)
        p=O/('train_'+name+'.exit.json')
        if p.exists() and j(p)['exit']==0:child('infer',name)
    dump(O/'INFERENCE_SCHEDULE_COMPLETE.json',dict(utc=gpu.gstamp(),automatic_retries=0,status='FINISHED'))

if __name__=='__main__':
    q=sys.argv[1:];O.mkdir(exist_ok=True)
    try:
        if q==['setup']:setup()
        elif q==['prepare']:prepare()
        elif q==['prepare_recovery']:prepare(True)
        elif q==['schedule']:schedule()
        elif q==['inference_schedule']:inference_schedule()
        elif q[0]=='train':train_arm(q[1])
        elif q[0]=='infer':inference_arm(q[1])
        else:raise ValueError('unknown phase')
    except Exception as ex:
        log('FAIL_CLOSED',phase=q,type=type(ex).__name__,reason=str(ex));traceback.print_exc();sys.exit(1)
