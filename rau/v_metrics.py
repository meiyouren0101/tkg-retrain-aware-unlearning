import json,math
from collections import Counter
import numpy as np
from v_plan import csvrows

def identity(r):return tuple(str(r[k]) for k in ("s","r","o","t","direction"))
def gaps(path):
    rows=csvrows(path);v={identity(r):float(r["gap"]) for r in rows}
    if not rows or len(v)!=len(rows) or any(x<0 or not math.isfinite(x) for x in v.values()):raise ValueError("Incomplete or duplicate query gaps")
    if any((*k[:4],d) not in v for k in v for d in ("lhs","rhs")):raise ValueError("Missing query direction")
    return v
def bootstrap(ours,base,rng):
    if len(ours)!=3 or len(base)!=3:raise ValueError("Three paired seeds required")
    runs=[gaps(p) for p in (*ours,*base)];keys=sorted(runs[0])
    if any(set(keys)!=r.keys() for r in runs):raise ValueError("Unequal bootstrap sample identity")
    triples=sorted({k[:3] for k in keys});index={t:i for i,t in enumerate(triples)}
    ids=np.array([index[k[:3]] for k in keys]);n=len(triples);arr=np.array([[r[k] for k in keys] for r in runs])
    o,b=[np.bincount(ids,a.mean(0),minlength=n) for a in (arr[:3],arr[3:])]
    counts=np.bincount(ids,minlength=n);red=[];diff=[]
    for _ in range(40):
        W=rng.multinomial(n,np.full(n,1/n),size=100)
        so=W@o;sb=W@b
        diff.extend((sb-so)/(W@counts))
        if np.all(sb>0):red.extend(1-so/sb)
    q=lambda v:[float(x) for x in np.quantile(v,[.025,.975])]
    lo,hi=q(red) if len(red)==4000 else (None,None)
    a,b=q(diff)
    return dict(queries=len(keys),triples=n,resamples=4000,red_lo=lo,red_hi=hi,diff_lo=a,diff_hi=b,
                reason=None if lo is not None else "ZERO_BOOTSTRAP_DENOMINATOR")

def decompose(path):
    rows=csvrows(path);terms=[]
    for r in rows:
        l,h,u=[math.log(int(r[k])) for k in ("pred_lo","pred_hi","rank_U")]
        mu=float(np.mean(json.loads(r["retrain_log_ranks"])))
        if h<l:raise ValueError("Inverted interval")
        terms.append([abs((l+h)/2-mu),(h-l)/2,max(l-u,0,u-h),abs(u-mu)])
    if not terms or not np.isfinite(terms).all():raise ValueError("Empty/nonfinite decomposition")
    if any(g>c+w+d+1e-7 for c,w,d,g in terms):raise ValueError("Per-query bound failed")
    return dict(zip(("center","width","residual","actual_gap"),map(float,np.mean(terms,axis=0))))
def count_verdict(values,n):
    yes=sum(v is True for v in values);missing=sum(v is None for v in values)
    return dict(passed=True if yes>=n else False if yes+missing<n else None,support=yes,unknown=missing,total=len(values),required=n)
