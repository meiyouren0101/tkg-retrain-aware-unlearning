"""Offline RE-GCN baselines, query strata and leave-one-retrain-out floor."""
from pathlib import Path
import csv
import numpy as np
from common import read,emit
from transactions import Store
from source import FORMAL,IMPORTED
GROUPS=('all','0','1-5','>=6','6-20','>20')
def belongs(n,g):return g=='all' or g=='0' and n==0 or g=='1-5' and 1<=n<=5 or g=='>=6' and n>=6 or g=='6-20' and 6<=n<=20 or g=='>20' and n>20
def number(v):return None if v in (None,'','null') else float(v) if v not in ('True','False') else float(v=='True')
def facts(p):
 with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def summarize(outer,s,run,reader,out):
 rows=[];ds=s['dataset'];root=Path(run);plan=read(root/'expanded_plan.json');seeds=sorted({q['seed'] for q in plan if q['group']=='G5' and q['dataset']==ds and 'seed' in q});fields=('gap','cover_minmax','cover_log2sd','insufficient','excessive')
 for name in FORMAL:
  D,ann=reader.prepared(name);refs=reader.refs(reader.c,name);logs=np.log(np.array([r['filtered']['rhs']+r['filtered']['lhs'] for r in refs]));n=np.array([int(a[2]) for a in ann]*2);loo=(logs.sum(0)[None,:]-logs)/(len(logs)-1)
  for g in GROUPS:
   ids=[i for i,x in enumerate(n) if belongs(x,g)];rows.append(dict(dataset=ds,deletion=name,method='retrain_noise',seed='mean',n_R_bin=g,status='OK',gap=float(np.abs(logs[:,ids]-loo[:,ids]).mean()) if ids else None,n_queries=len(ids)))
  for method in ('full','oracle','history_only',*IMPORTED):
   for seed in seeds:
    if method in IMPORTED:
     sid=f'formal_{IMPORTED[method]}_s{seed}';rc=reader.receipt(sid,name);status=rc['status'];ff=facts(reader.artifact(sid,name,'facts.csv')) if status=='OK' else [];v=read(reader.artifact(sid,name,'result.json')) if status=='OK' else {}
    else:
     st=Store(root/'stages'/f'G5_{ds}_{method}_s{seed}'/'configs');rc=st.receipt(name);status=rc['status'] if rc else 'MISSING';ff=facts(st.artifact(name,'facts.csv')) if status=='OK' else [];v=read(st.artifact(name,'result.json')) if status=='OK' else {}
    for g in GROUPS:
     part=[r for r in ff if belongs(int(r['n_R']),g)];row=dict(dataset=ds,deletion=name,method=method,seed=seed,n_R_bin=g,status=status,n_queries=len(part) if status=='OK' else None,test_raw_mrr=v.get('test',{}).get('raw',{}).get('mrr'),test_raw_mrr_delta=v.get('test_raw_mrr_delta'))
     for key in fields:
      vv=[number(r.get(key)) for r in part];row[key]=float(np.mean(vv)) if vv and all(x is not None for x in vv) else None
     rows.append(row)
   for g in GROUPS:
    part=[r for r in rows if r['deletion']==name and r.get('method')==method and r.get('n_R_bin')==g and r.get('seed') in seeds];complete=len(part)==len(seeds) and all(x['status']=='OK' for x in part);row=dict(dataset=ds,deletion=name,method=method,seed='mean',n_R_bin=g,status='OK' if complete else 'INCOMPLETE')
    for key in (*fields,'test_raw_mrr','test_raw_mrr_delta'):
     vv=[r.get(key) for r in part];row[key]=float(np.mean(vv)) if complete and vv and all(x is not None for x in vv) else None
    rows.append(row)
 emit(out/'regcn_rows.json',rows);return dict(status='OK',rows=len(rows),offline=True)
