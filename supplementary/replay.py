"""Recount published point estimates from Online Resource 2; standard-library only."""
import argparse
import collections
import csv
import hashlib
import io
import json
import pathlib
import statistics
import zipfile


def replay(read):
    checked=0
    maximum=0.0

    def verify(a,b):
        nonlocal checked, maximum
        d=abs(float(a)-float(b));maximum=max(maximum,d);checked+=1
        if d>1e-12:raise ValueError(f'Numeric mismatch: {a} versus {b}')

    def rows(n):
        return list(csv.DictReader(io.StringIO(read(n+'.csv').decode('utf-8-sig'),newline='')))

    for line in read('MANIFEST_SHA256.txt').decode('utf-8').splitlines():
        digest,n=line.split('  ',1)
        if hashlib.sha256(read(n)).hexdigest().upper()!=digest:raise ValueError(n)
    key=('model','seed','condition','dataset');groups=collections.defaultdict(dict)
    evidence=rows('GROUP_CONFUSIONS')
    for x in evidence:
        k=tuple(x[t] for t in key);n=int(x['n']);conf=tuple(int(x[k]) for k in ('bb','bd','db','dd'))
        if n<=0 or n!=sum(conf) or x['group'] in groups[k]:raise ValueError('Invalid group evidence')
        groups[k][x['group']]=(n,*(i/n for i in conf))
    scores={}
    for k,v in groups.items():
        a,b,c,d=(sum(y[i] for y in v.values()) for i in (1,2,3,4))
        scores[k]=(statistics.mean((2*a/(2*a+b+c),2*d/(2*d+b+c))),a/(a+b),d/(c+d),min(y[1]+y[4] for y in v.values()))
    metric=rows('ALL_MODEL_PER_SEED_METRICS')
    if len(scores)!=len(metric) or len(scores)!=396:raise ValueError('Incomplete model/seed/dataset/condition panel')
    for r in metric:
        k=tuple(r[t] for t in key);v=scores[k]
        if len(groups[k])!=int(r['groups']) or sum(x[0] for x in groups[k].values())!=int(r['windows']):raise ValueError(k)
        for a,b in zip(v,('macro_f1','bird_recall','drone_recall','worst_source_group_recall')):verify(a,r[b])
        verify(min(v[1:3]),r['worst_class_recall'])
    conditions=sorted({k[2] for k in scores}-{'clean'});seeds=('42','3407','2027');ds=('LAT','External');noise='gaussian_noise_sigma_0p08'
    if len(conditions)!=10:raise ValueError('Expected ten corruption conditions')
    def f1(m,s,c):return statistics.mean(scores[m,s,c,d][0] for d in ds)
    for x in rows('JOINT_PER_SEED_CONDITIONS'):verify(f1(*(x[k] for k in key[:3])),x['joint_macro_f1'])
    def model_seed(m,s):
        a=f1(m,s,'clean');b=statistics.mean(f1(m,s,c) for c in conditions)
        return dict(clean=a,dirty=b,loss=a-b,noise=f1(m,s,noise))|{d+'_'+cl:scores[m,s,noise,d][k] for d in ds for cl,k in (('bird',1),('drone',2))}
    a,b='b0_matched','b1_noise_scale';summary=[]
    for x in rows('B1_SEED_SENSITIVITY'):
        sa=x['seeds'].split(';');k=x['metric'];va,vb=[statistics.mean(model_seed(m,s)[k] for s in sa) for m in (a,b)]
        for val,c in [(va,'B0'),(vb,'B1'),(vb-va,'B1_minus_B0')]:verify(val,x[c])
    for x in rows('B1_ALL_CONDITION_RECALL_SENSITIVITY'):
        k=1 if x['category']=='bird' else 2;d='External' if x['dataset']=='Multisensor-IR' else x['dataset'];s0=x['seeds'].split(';');c=x['condition']
        va,vb=[statistics.mean(scores[m,s,c,d][k] for s in s0) for m in (a,b)];verify(va,x['B0']);verify(vb,x['B1']);verify(vb-va,x['B1_minus_B0'])
    timings=rows('CPU_RUN_RESULTS');table=rows('FINAL_MODEL_AND_PARETO')
    for x in table:
        m=x['model'];r=[y for y in timings if {'resnet_original':'m2_resnet18_mean','shuffle_original':'l2_shufflenet_v2_mean'}.get(y['model'],y['model'])==m]
        if len(r)!=2:raise ValueError(m)
        for k in ('clean','dirty','loss','noise'):verify(statistics.mean(model_seed(m,s)[k] for s in seeds),x[k])
        for k in ('network_p50','network_p95','roi_p50','roi_p95','roi_peak_rss_MiB'):verify(statistics.mean(float(y[k]) for y in r),x[k])
        verify(statistics.mean(min(scores[m,s,'clean',d][j] for d in ds for j in (1,2)) for s in seeds),x['worst_class'])
        verify(statistics.mean(min(scores[m,s,'clean',d][3] for d in ds) for s in seeds),x['worst_group'])
        high=('clean','dirty','worst_class','worst_group');low=('loss','roi_p50')
        def dominates(y):
            return (all(float(y[k])>=float(x[k]) for k in high) and all(float(y[k])<=float(x[k]) for k in low)
                    and any(float(y[k])!=float(x[k]) for k in high+low))
        if (';'.join(y['model'] for y in table if dominates(y)) or 'Nondominated')!=x['pareto']:raise ValueError('Pareto '+m)
        summary.append({'model':m,'clean':float(x['clean']),'mean_corrupted':float(x['dirty']),'mean_loss':float(x['loss']),'network_p50_ms':float(x['network_p50'])})
    streams=rows('CPU_MULTI_TARGET_STREAM');per=collections.defaultdict(list)
    for x in streams:
        n=int(x['tracks']);per[x['model'],n].append(x);verify(n*float(x['cache_observed_updates_s']),x['cache_window_predictions_s'])
        if x['labels_equal'].lower()!='true':raise ValueError('Unexpected label disagreement')
    stream_summary=[]
    for (m,n),ar in per.items():
        if len(ar)!=2:raise ValueError('Expected two CPU processes')
        stream_summary.append(dict(model=m,targets=n,**{k:statistics.mean(float(x[k]) for x in ar) for k in ('recompute_observed_updates_s','cache_observed_updates_s','cache_window_predictions_s')}))
    return {'result':'PASS','scoring_units':len(metric),'source_group_rows':len(evidence),'numeric_checks':checked,'max_absolute_difference':maximum,
            'three_seed_configuration_means':summary,'roi_update_rate_summary':stream_summary,'scope':'Point estimates, sensitivity and timing arithmetic; no model loads or regeneration of bootstrap intervals.'}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('data',nargs='?',default=str(pathlib.Path(__file__).resolve().parent),help='path to ESM_2.zip or its extracted directory')
    x=pathlib.Path(p.parse_args().data)
    if x.is_dir():out=replay(lambda n:(x/n).read_bytes())
    else:
        with zipfile.ZipFile(x) as z:
            if z.testzip() is not None or len(z.namelist())!=len(set(z.namelist())):raise ValueError('Bad archive')
            out=replay(z.read)
    print(json.dumps(out,indent=2))

if __name__=='__main__':main()
