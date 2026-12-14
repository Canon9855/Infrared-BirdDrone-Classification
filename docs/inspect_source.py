"""Parse the archived source without importing models or accessing any data."""
import ast,json,sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
files=sorted((ROOT/'src').glob('*.py'))
known={p.stem for p in files}
expected={'run','cpu','temporal','run_p4_1_sampler_screening_v1','run_p8_e4_final_test_v1','run_p8_e1_multiseed_v1','run_p6_2_robustness_v1','run_p7_robust_training_v1','p8_e4_statistics_v1','freeze_verified_dataset','external_16frame_interface_v1','p9_supplementary_models_v1'}
assert expected<=known
external=set();edges=0
for p in files:
    tx=p.read_text(encoding='utf-8-sig');t=ast.parse(tx,filename=p.name);compile(t,p.name,'exec')
    for n in ast.walk(t):
        if isinstance(n,ast.Import):names=[a.name.split('.')[0] for a in n.names]
        elif isinstance(n,ast.ImportFrom) and n.module:names=[n.module.split('.')[0]]
        else:continue
        for k in names:
            if k in known:edges+=1
            elif k not in sys.stdlib_module_names:external.add(k)
print(json.dumps(dict(modules=len(files),resolved_local_edges=edges,external=sorted(external),model_imports=0,tests='static AST and compile, not model execution'),indent=2))
