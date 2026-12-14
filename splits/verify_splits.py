"""Verify normalized case-specific split exports without opening image or label files."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

def main():
    a=argparse.ArgumentParser(description=__doc__);a.add_argument('split_dir',type=Path);args=a.parse_args()
    groups={};count=Counter();ids=set()
    for role in ('train','development','test'):
        with (args.split_dir/(role+'_manifest.csv')).open(encoding='utf-8-sig',newline='') as f0:
            for r in csv.DictReader(f0):
                g=(r['dataset'],r['source_group']); indices=list(map(int,r['frame_indices'].split(';')))
                if r['role']!=role or r['record_id'] in ids or len(indices)!=16 or indices!=sorted(set(indices)) or indices[0]<0 or r['frame_index_base']!='0':raise ValueError('Unexpected role, duplicate record, or malformed indices')
                if g in groups and groups[g]!=role:raise ValueError('Dataset/source group overlaps roles')
                groups[g]=role;ids.add(r['record_id']);count[role]+=1
    if count!=Counter(train=4678,development=2661,test=1851):raise ValueError(dict(count))
    print(json.dumps(dict(result='PASS',total=len(ids),roles=dict(count),cross_role_group_overlaps=0),indent=2))

if __name__=='__main__':main()
