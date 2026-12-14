"""Timed x86 ROI work only; no CUDA/unlicensed media. Full pipelines are not measured."""
from pathlib import Path
import os,sys,time,platform,subprocess
from collections import defaultdict

import run

NAMES=('r2plus1d18','mobilenetv3_small','b1_noise_scale','b0_matched','shuffle_original','resnet_original')

def worker(launch):
    import cv2
    import numpy as np
    import psutil
    import torch
    from unittest.mock import patch
    from run_p4_1_sampler_screening_v1 import JointCache
    from run_p6_cpu_edge_benchmark_v1 import prepare_raw_job_metadata, decode_raw_job
    from run_p8_e3_cpu_benchmark_v1 import stratified_rows, snapshot
    from p4_2_models_v1 import ResNet18Mean
    import p4_2_models_v1 as rr
    import torchvision.models as vm
    torch.set_num_threads(1);torch.set_num_interop_threads(1);cv2.setNumThreads(1)
    cache=JointCache();cand=stratified_rows(cache);chosen=[]
    for i in range(4):chosen.extend(cand[i*50:i*50+8])
    jobs=prepare_raw_job_metadata(chosen)
    crops=[]
    for job,row in zip(jobs,chosen):
        image=decode_raw_job(job)
        frozen=cache.lat[int(row['cache_index'])] if row['dataset']=='LAT' else cache.external[int(row['cache_index'])]
        if not np.array_equal(image,frozen):raise RuntimeError('CPU Development warm-source ROI does not match frozen cache')
        crops.append(image)
    t0=time.monotonic();proof=[];stream=[]
    def tclip(a):return torch.from_numpy(a.astype(np.float32)/255).unsqueeze(0).unsqueeze(2)
    # Single ROI batch: unsqueeze channel at dim 2 after N=1, T=16, H, W.
    xs=[tclip(a) for a in crops]
    process=psutil.Process()
    def bench(fn,n):
        ns=[];rss=0
        for i in range(n):
            t=time.perf_counter_ns();fn(i);ns.append(time.perf_counter_ns()-t);rss=max(rss,process.memory_info().rss)
        x=np.asarray(ns)/1e6
        return dict(raw_ms=x.tolist(),p50_ms=float(np.percentile(x,50)),p95_ms=float(np.percentile(x,95)),observed_jobs_per_s=n/(sum(ns)/1e9),rss_peak_bytes=rss,rss_peak_mib=rss/2**20)
    for name in (NAMES if launch==1 else tuple(reversed(NAMES))):
        if name in ('shuffle_original','resnet_original'):
            actual='l2_shufflenet_v2_mean' if name=='shuffle_original' else 'm2_resnet18_mean'
            j=run.j(run.F/'P8_E4_CHECKPOINT_IDENTITY_MANIFEST_V1.json')
            r=next(r for r in j['checkpoints'] if r['configuration']==actual and r['seed']==42);p=run.ROOT/r['project_relative_path'];dig=run.h(p);assert dig==r['sha256']
            if name=='shuffle_original':m=run.network('b0_matched',True)
            else:
                with patch.object(rr,'resnet18',lambda **_:vm.resnet18(weights=None)):m=ResNet18Mean()
        else:p,dig=run.identify(name,42);m=run.network(name,True)
        s=torch.load(p,map_location='cpu',weights_only=True);m.load_state_dict(s['model_state_dict'],strict=True);m.eval()
        with torch.inference_mode():
            for i in range(5):m(xs[i])
            net=bench(lambda i:m(xs[i%len(xs)]),32)
            warm=bench(lambda i:m(tclip(decode_raw_job(jobs[i]))),32)
            if name in ('shuffle_original','b1_noise_scale','mobilenetv3_small'):
                # 4 independent synthetic streams made from fixed, materialized Development ROIs.
                tracks=[torch.cat([xs[j*2].squeeze(0),xs[j*2+1].squeeze(0)],dim=0)[:31] for j in range(4)]
                stacks=[]
                for v in tracks:
                    im=v.expand(-1,3,-1,-1);feat=m.encoder((im-m.imagenet_mean)/m.imagenet_std).reshape(31,-1)
                    ref=torch.cat([m(v[i:i+16][None]) for i in range(16)],0);comp=torch.cat([m.classifier(feat[i:i+16].mean(0,keepdim=True)) for i in range(16)],0)
                    stacks.append((v,feat,float((ref-comp).abs().max()),bool(torch.equal(ref.argmax(1),comp.argmax(1)))))
                for k in (1,2,4):
                    def recompute(i):
                        m(torch.stack([a[i:i+16] for a,_,_,_ in stacks[:k]]))
                    def stream_test():
                        running=[None]*k
                        pref=time.perf_counter_ns();per=[]
                        for i in range(16):
                            im=torch.stack([a[i+15] for a,_,_,_ in stacks[:k]]).expand(-1,3,-1,-1)
                            t=time.perf_counter_ns()
                            if i==0:
                                b=torch.cat([a[:16] for a,_,_,_ in stacks[:k]],0).expand(-1,3,-1,-1)
                                e=m.encoder((b-m.imagenet_mean)/m.imagenet_std).reshape(k,16,-1)
                                cache_e=e.clone(); sums=e.sum(1)
                            else:
                                e=m.encoder((im-m.imagenet_mean)/m.imagenet_std).reshape(k,-1);sums=sums-cache_e[:,(i-1)%16]+e;cache_e[:,(i-1)%16]=e
                            m.classifier(sums/16);per.append((time.perf_counter_ns()-t)/1e6)
                        elapsed=(time.perf_counter_ns()-pref)/1e9
                        return dict(raw_ms=per,elapsed_sec=elapsed,observed_updates_per_sec=16/elapsed,observed_window_predictions_per_sec=16*k/elapsed)
                    a=bench(recompute,16);b=stream_test()
                    stream.append(dict(model=name,tracks=k,recompute=a,feature_cache=b,max_abs_logit_delta=max(v[2] for v in stacks[:k]),
                        labels_equal=all(v[3] for v in stacks[:k]),scope='materialized ROI stream microbenchmark; includes cache fill, not capture/decode/detector/tracker; synthetic concurrent target arrangement'))
        proof.append(dict(model=name,launch=launch,seed=42,parameters=sum(z.numel() for z in m.parameters()),checkpoint_sha256=dig,network=net,warm_source=warm,jobs=32))
        run.dump(run.O/'cpu'/f'worker_{launch}.json',dict(machine=snapshot(),warmup=5,affinity=list(process.cpu_affinity()),frequency_control='not controlled',
             scope='group-stratified Development ROI, single-thread x86 PyTorch FP32, no detector/tracker',raw_launches=proof,multi_target=stream,elapsed=time.monotonic()-t0))

if __name__=='__main__':
    if len(sys.argv)==2:worker(int(sys.argv[1]))
    else:
        p=run.O/'cpu';p.mkdir(exist_ok=False)
        import time
        # Serialize timing with this revision's training and evaluation so it does not compete with its own GPU-side data loaders.
        while not (run.O/'INFERENCE_SCHEDULE_COMPLETE.json').exists():time.sleep(10)
        for launch in (1,2):
            with (p/f'worker_{launch}.log').open('xb') as f:
                q=subprocess.run([sys.executable,'-B',__file__,str(launch)],stdout=f,stderr=subprocess.STDOUT)
            run.dump(p/f'exit_{launch}.json',dict(exit=q.returncode))
            if q.returncode:break
