import csv,json,os
from pathlib import Path
from functools import lru_cache
from itertools import groupby
from collections import defaultdict
from common import ROOT,read,digest,emit
from e_grids import token
from formal_rule import CONSTANT

REQUESTS=("event_0.01","pattern_0.01")
SETS=("tnt14","tcomplex","icews0515","yago15k","teast","tc0515")
def csvrows(path):
    with Path(path).open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def source_base():return Path(os.environ.get("V_SOURCE_BASE",ROOT.parent)).resolve()
def mapped(s):
    parts=str(s).replace(chr(92),"/").split("/")
    i=next(i for i,x in enumerate(parts) if x.startswith("tkg_unlearning_"))
    if ".." in parts[i:]:raise ValueError(s)
    return source_base().joinpath(*parts[i:])
def config():
    p=source_base()/"tkg_unlearning_final_v1_job/results/config.json"
    import audit
    audit.track(p)
    def resolve(v):
        if isinstance(v,dict):return {k:resolve(x) for k,x in v.items()}
        if isinstance(v,list):return list(map(resolve,v))
        if isinstance(v,str) and "/" in v and any(k.startswith("tkg_unlearning_") for k in v.split("/")):return str(mapped(v))
        return v
    if digest(p)!=read(ROOT/"inputs/source_audit.json").get("/mnt/new4T/lsb/tkg_unlearning/tkg_unlearning_final_v1_job/results/config.json"):raise ValueError("Final configuration differs from Stage A")
    c=resolve(read(p));c.update(final_source=str(p.parents[1]),E_source=str(source_base()/"tkg_unlearning_seqgrid_E_v1_job"))
    return c
@lru_cache(None)
def groups():
    grouped=defaultdict(list)
    for r in csvrows(ROOT/"inputs/a1_config_seeds.csv"):
        grouped[r["scope"],r["dataset"],r["method"]].append(dict(r,candidate=json.loads(r["candidate"])))
    for ds in SETS:
        grouped["main",ds,CONSTANT]=[dict(candidate=r["candidate"],action="RERUN") for r in grouped["main",ds,"RAU"]]
    return dict(grouped)
def label(group):return "__".join(group)
def plan():
    stages=[]
    for group,rows in groups().items():
        scope,ds,method=group
        size=5 if method in ("GradientTransformation","SCRUB") else 10
        for i in range(0,len(rows),size):
            stages.append(dict(id=label(group)+f"_dev_{i}",group=group,dataset=ds,method=method,kind="dev",seed=0,
                               keys=[str(k) for k in range(i,min(i+size,len(rows)))],gpu=True))
    stages.append(dict(id="freeze_selection",kind="select",dataset="all",seed=0,keys=["select"],gpu=False))
    for group in [*groups(),*(("E2_old",ds,m) for scope,ds,m in groups() if scope=="E2"),*(("diag",ds,m) for ds in SETS for m in ("oracle","cap_pair"))]:
        for seed in range(3):
            stages.append(dict(id=label(group)+f"_s{seed}",group=group,dataset=group[1],method=group[2],
                               kind="formal",seed=seed,keys=REQUESTS,gpu=True))
    return stages
def store(run,sid):
    from transactions import Store
    return Store(run/"stages"/sid/"configs")
def selection(run):
    return read(store(run,"freeze_selection").artifact("select","selection.json"))
def sealed():
    for name,h in read(ROOT/"FROZEN.json")["files"].items():
        if digest(ROOT/name)!=h:raise ValueError("Changed preregistration: "+name)
    for name,h in read(ROOT/"OPERATIONS_SEAL.json")["files"].items():
        if digest(ROOT/name)!=h:raise ValueError("Changed admission contract: "+name)
