"""Shared path resolution, stage identity and atomic per-unit receipts."""
import hashlib
import json
import os
import sys
from pathlib import Path

JOB = Path(__file__).resolve().parent
BASE = Path(os.environ.get("FX_SOURCE_BASE") or os.environ.get("V_SOURCE_BASE") or JOB.parent).resolve()
V = Path(os.environ.get("FX_V_DIR") or BASE/"tkg_unlearning_valsel_V_bc_v1_smokefix1_job").resolve()
os.environ["V_SOURCE_BASE"] = str(BASE)
sys.path.insert(0,str(V))
from common import digest, read, emit, dict_table
from v_plan import SETS, REQUESTS, csvrows

SEAL="da6a3a2a507758fd1df9034329983f50bee131a1610cf6493208d18ac5f0fc6c"
CALIB=("calib_event","calib_pattern")
GRID=(.001,.003,.01,.03,.1)
SEEDS=(0,1,2)
def signature(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()

def require(ok, message):
    if not ok:raise ValueError(message)

def verify():
    require(digest(JOB/"FROZEN.json")==SEAL,"Wrong FX seal")
    for folder,manifest in ((JOB,read(JOB/"FROZEN.json")["files"]),(V,read(JOB/"v_sources.json"))):
        for name,h in manifest.items():
            require(digest(folder/name)==h,"Pinned file changed: "+str(folder/name))

def inventory():
    raw=(JOB/"FX0_4090.log").read_bytes()
    txt=raw.decode("utf-16" if raw.startswith(b"\xff\xfe") else "utf-8-sig")
    rows=[json.loads(line) for line in txt.splitlines() if line.startswith("{")]
    lookup={(v["dataset"],v["request"],v["seed"]):v for v in rows}
    require(len(rows)==60 and set(lookup)=={(d,r,s) for d in SETS for r in CALIB for s in range(5)},"Incomplete FX-0 roster")
    return lookup

def stages(smoke=False):
    sets=("tnt14",) if smoke else SETS
    plan=[]
    for kind in ("calib","dev","formal"):
        for ds in sets:
            for seed in (SEEDS if kind=="formal" and not smoke else (0,)):
                plan.append(dict(id=f"{kind}__{ds}__s{seed}",dataset=ds,kind=kind,seed=seed,method="RAU",group=["main",ds,"RAU"]))
    return plan

def commit(folder, files, binding):
    hashes={name:digest(folder/name) for name in files}
    emit(folder/"commit.json",dict(binding=binding,files=hashes))

def done(folder,binding):
    receipt=read(folder/"commit.json")
    if not receipt:return False
    require(receipt["binding"]==binding,"Stale receipt "+str(folder))
    for name,sha in receipt["files"].items():
        require(digest(folder/name)==sha,"Committed output changed: "+str(folder/name))
    return True

def unit(run,*parts):
    return run.joinpath("units",*map(str,parts))
