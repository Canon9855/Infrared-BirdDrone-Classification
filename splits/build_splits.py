"""Rebuild normalized manifests from the five authorized historical index inputs.

This tool does not download data or infer memberships from a newly sampled split.
"""
import argparse,csv,gzip,hashlib,json
from collections import Counter,defaultdict
from pathlib import Path

def load(p):
    op=gzip.open if p.name.endswith('.gz') else open
    with op(p,'rt',encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def main():
    a=argparse.ArgumentParser(description=__doc__)
    for k in ('joint','lat-windows','external-dev','lat-test','external-test','out'):a.add_argument('--'+k,type=Path,required=True)
    z=a.parse_args();out=z.out
    if out.exists():raise FileExistsError('Use a new output directory')
    lat={x['window_id']:x for x in load(z.lat_windows)};ext={x['window_id']:x for x in load(z.external_dev)}
    by=defaultdict(list); groups={}; ids=set(); mapping=set()
    def emit(d,role,rec,w,g,v,l,ix):
        ix=list(ix); key=(d,g)
        if len(ix)!=16 or ix!=sorted(set(ix)) or min(ix)<0 or rec in ids or (key in groups and groups[key]!=role):raise ValueError('Frame, ID or source-role conflict')
        groups[key]=role;ids.add(rec);cl={'0':'bird','1':'drone'}[str(l)];mapping.add((d,role,g,v,cl))
        by[role].append(dict(dataset=d,role=role,record_id=rec,window_id=w,video_or_sequence=v,source_group=g,category=cl,label=l,
            frame_index_base=0,frame_indices=';'.join(map(str,ix)),roi_protocol='provider target boxes; frozen target-only crop to grayscale 64x64'))
    def latone(rec,w,g,l,role,v=None):
        x=lat[w]; assert x['source_group']==g and x['label']==str(l) and (v is None or x['sequence']==v)
        assert x['split']==('test' if role=='test' else 'train')
        emit('LAT',role,rec,w,g,x['sequence'],l,range(int(x['start_index']),int(x['end_index_exclusive'])))
    for r in load(z.joint):
        w=r['window_id'];g=r['native_source_group'];l=r['label'];rec=r['record_id'];role={'gradient':'train','development':'development'}[r['role']]
        if r['dataset']=='LAT':latone(rec,w,g,l,role)
        else:
            x=ext[w];assert x['source_group']==g and x['label']==l and x['cache_index']==r['cache_index']
            emit('Multisensor-IR',role,rec,w,g,x['source_id'],l,json.loads(x['frame_indices']))
    for x in json.loads(z.lat_test.read_bytes()):latone(x['record_id'],x['window_id'],x['source_group'],x['label'],'test',x['video_id'])
    for x in json.loads(z.external_test.read_bytes()):emit('Multisensor-IR','test',x['record_id'],x['window_id'],x['source_group'],x['video_id'],x['label'],x['frame_indices'])
    assert {r:len(v) for r,v in by.items()}==dict(train=4678,development=2661,test=1851)
    out.mkdir(parents=True)
    def write(p,r):
        with (out/p).open('w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,list(r[0]));w.writeheader();w.writerows(r)
    for role,rows in by.items():write(role+'_manifest.csv',rows)
    write('source_group_mapping.csv',[dict(zip(('dataset','role','source_group','video_or_sequence','category'),r)) for r in sorted(mapping)])

if __name__=='__main__':main()
