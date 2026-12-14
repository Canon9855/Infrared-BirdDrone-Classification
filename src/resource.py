"""Classification GPU admission: read-only 30 s polling; never stops other workloads."""
import csv, io, json, os, subprocess, sys, time
from datetime import datetime, timezone
from pathlib import Path

GPU=os.environ.get('SIVP_GPU_UUID')
LIMIT=dict(gpu_uuid=GPU,device='RTX 3060',min_free_mib=8192,max_util_pct=20,stable_samples=3,sample_interval_seconds=30,
           evidence='R2 P9 observed training allocated ~4.44 GiB; require 8 GiB free for FP32 inference b8 plus overhead; lighter FP32 training b16 same floor; WDDM desktop processes allowed only by resolved executable')
DESKTOP={'dwm.exe','tabtip.exe','shellhost.exe','crossdeviceresume.exe','explorer.exe','startmenuexperiencehost.exe','searchhost.exe',
         'msedgewebview2.exe','phoneexperiencehost.exe','textinputhost.exe','shellexperiencehost.exe','steamwebhelper.exe','msedge.exe','steam.exe','code.exe','lockapp.exe','applicationframehost.exe','nvidia share.exe','nvidia overlay.exe'}
def out(cmd):return subprocess.run(cmd,check=True,capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=12).stdout
def gstamp():return datetime.now(timezone.utc).isoformat()
def sample():
    x=next(csv.reader(io.StringIO(out(['nvidia-smi','-i',GPU,'--query-gpu=uuid,name,memory.free,utilization.gpu,driver_model.current','--format=csv,noheader,nounits'])),skipinitialspace=True))
    p=list(csv.reader(io.StringIO(out(['nvidia-smi','-i',GPU,'--query-compute-apps=pid,process_name','--format=csv,noheader'])),skipinitialspace=True))
    ids=[int(a[0]) for a in p if a and a[0].isdigit()];ps={}
    if ids:
        q=out(['powershell','-NoProfile','-Command','Get-Process -Id '+','.join(map(str,ids))+' -ErrorAction SilentlyContinue | ForEach-Object { "$($_.Id),$($_.ProcessName)" }'])
        ps={int(k):v.lower()+'.exe' for k,v in csv.reader(q.splitlines()) if k.isdigit()}
    details=[(int(a[0]),ps.get(int(a[0]),'UNRESOLVED')) for a in p if a and a[0].isdigit()]
    bad=[(i,n) for i,n in details if n not in DESKTOP]
    ok=(x[0]==GPU and 'RTX 3060' in x[1] and int(x[2])>=LIMIT['min_free_mib'] and int(x[3])<=LIMIT['max_util_pct'] and not bad
        and all(a and a[0].isdigit() for a in p))
    return dict(utc=gstamp(),free_mib=int(x[2]),util_pct=int(x[3]),driver=x[4],eligible=ok,listed_processes=details,conflicts=bad)

def append(p,row):
    with p.open('a',encoding='utf8') as f:f.write(json.dumps(row,ensure_ascii=False)+'\n');f.flush()

def admit(folder,task):
    if not GPU: raise RuntimeError("Set SIVP_GPU_UUID explicitly for an approved historical run")
    start=time.monotonic();good=0
    while True:
        try:r=sample()
        except Exception as e:r=dict(utc=gstamp(),eligible=False,error=type(e).__name__)
        good=good+1 if r['eligible'] else 0
        append(folder/'GPU_RESOURCE_LEDGER.jsonl',dict(stage='WAITING_FOR_GPU_RESOURCE',task=task,stable=good,**r))
        if good>=LIMIT['stable_samples']:
            try:q=sample()
            except Exception as e:q=dict(utc=gstamp(),eligible=False,error=type(e).__name__)
            append(folder/'GPU_RESOURCE_LEDGER.jsonl',dict(stage='IMMEDIATE_RECHECK',task=task,**q))
            if q['eligible']:
                append(folder/'GPU_RESOURCE_LEDGER.jsonl',dict(stage='ADMITTED',task=task,utc=gstamp(),wait_seconds=round(time.monotonic()-start,3)))
                return
            good=0
        time.sleep(LIMIT['sample_interval_seconds'])
