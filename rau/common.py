"""Atomic artifacts, immutable inputs, and deterministic seeds."""
import csv
import gc
import hashlib
import json
import os
from pathlib import Path
import random
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parent
TERMINAL = {'OK','DIVERGED','RESOURCE_LIMIT','SKIPPED_DEPENDENCY','SKIPPED_NO_FEASIBLE_DEV_CONFIGURATION'}

def now():
    return datetime.now(timezone.utc).isoformat(timespec='seconds')

def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def emit(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    with tmp.open('w',encoding='utf-8',newline='\n') as f:
        json.dump(value,f,ensure_ascii=False,indent=2,allow_nan=False);f.write('\n');f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)

def read(path,default=None):
    return json.loads(Path(path).read_text(encoding='utf-8-sig')) if Path(path).is_file() else default

def table(path,fields,rows,delimiter=','):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    with tmp.open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f,delimiter=delimiter,lineterminator='\n');w.writerow(fields);w.writerows([['null' if x is None else x for x in row] for row in rows])
        f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)

def dict_table(path,rows,fields=None):
    fields=fields or list(dict.fromkeys(k for r in rows for k in r)) or ['status']
    table(path,fields,[[json.dumps(r.get(k),ensure_ascii=False) if isinstance(r.get(k),(list,dict)) else r.get(k) for k in fields] for r in rows])

def checkpoint(path,value):
    import torch
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    with tmp.open('wb') as f:
        torch.save(value,f);f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)

def seed_all(seed):
    import numpy as np
    import torch
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)

def state_hash(model):
    h=hashlib.sha256()
    for name,tensor in sorted(model.state_dict().items()):
        a=tensor.detach().cpu().contiguous().numpy()
        h.update(name.encode());h.update(str(a.dtype).encode());h.update(str(a.shape).encode());h.update(a.tobytes())
    return h.hexdigest()

def cleanup():
    import torch
    gc.collect()
    if torch.cuda.is_available():torch.cuda.empty_cache()

def config(smoke=False):
    if smoke:raise ValueError('Run smoke.py to create the isolated CPU fixture')
    return read(ROOT/'config.json')

save_checkpoint=checkpoint

def freeze(run,c,plan):
    run=Path(run);run.mkdir(parents=True,exist_ok=True)
    for name,value in [('config.json',c),('plan.json',plan)]:
        # Compare the same JSON representation across the initial run and a restart.
        value=json.loads(json.dumps(value,allow_nan=False))
        old=read(run/name)
        if old is not None and old!=value:raise ValueError('Frozen input changed: '+name)
        if old is None:emit(run/name,value)
    source=ROOT/'PREDICTIONS.txt';target=run/'PREDICTIONS.txt'
    if target.exists() and digest(target)!=digest(source):raise ValueError('Frozen predictions changed')
    if not target.exists():target.write_bytes(source.read_bytes())
    hashes={'predictions_sha256':digest(source),'config_sha256':digest(run/'config.json'),
            'plan_sha256':digest(run/'plan.json'),'input_manifest_sha256':digest(ROOT/'INPUT_SHA256SUMS')}
    old=read(run/'frozen.json')
    if old is not None and old!=hashes:raise ValueError('Frozen run/code manifest changed')
    if old is None:emit(run/'frozen.json',hashes)

def verify_inputs():
    lines=(ROOT/'INPUT_SHA256SUMS').read_text(encoding='utf-8').splitlines()
    if not lines:raise ValueError('Empty input checksum manifest')
    for line in lines:
        sha,name=line.split('  ',1)
        if digest(ROOT/name)!=sha:raise ValueError('Package hash mismatch: '+name)

