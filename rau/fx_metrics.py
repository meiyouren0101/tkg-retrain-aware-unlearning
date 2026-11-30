"""Paired full-filter comparisons and manuscript statistics from directed facts."""
import json
import numpy as np
from scipy.stats import spearmanr,wasserstein_distance
from fx_common import require
from v_metrics import count_verdict

METRICS={"hits1_agreement":1,"hits10_agreement":1,"top10_rate_difference":-1,"logrank_w1":-1}
BINS=("0","1-5","6-20",">20")
def avg(x):return float(np.mean(x))
def rho(x,y):
    if not len(x) or np.ptp(x)==0 or np.ptp(y)==0:return None
    return float(spearmanr(x,y).statistic)
def alt(u,R):
    p1=(R==1).mean(axis=0);p10=(R<=10).mean(axis=0)
    return dict(hits1_agreement=avg(1-abs((u==1)-p1)),hits10_agreement=avg(1-abs((u<=10)-p10)),
                top10_rate_difference=abs(avg(u<=10)-avg(p10)),
                logrank_w1=float(wasserstein_distance(np.log(u),np.log(R).ravel())))
def alternatives(U,data,cell):
    R=data["R"];eg={}
    for m,record in cell["methods"].items():
        if record["utility"] is None or record["utility"]>.01:continue
        if any(f"{m}_{s}" not in data for s in range(3)):continue
        seeds=[alt(data[f"{m}_{s}"],R) for s in range(3)]
        eg[m]={k:avg([x[k] for x in seeds]) for k in METRICS}
    ours=[alt(u,R) for u in U] if U is not None else []
    result=[]
    for k,sign in METRICS.items():
        scores={m:v[k] for m,v in eg.items()}
        unknown=[m for m,v in cell["methods"].items() if v["status"] not in ("NO_FEASIBLE","NO_FEASIBLE_CONFIG","DIVERGED") and
                 (v["utility"] is None or (v["utility"]<=.01 and m not in scores))]
        best=(max if sign==1 else min)(scores.values()) if scores else None
        value=avg([x[k] for x in ours]) if ours else None
        gap=sign*(value-best) if best is not None and value is not None else None
        win=None if gap is None else bool(gap>0)
        if unknown and win is True:win=None
        result.append(dict(metric=k,rau=value,best_value=best if not unknown else None,
                           best_baselines=([m for m,v in scores.items() if v==best] if best is not None and not unknown else None),
                           margin=gap if not unknown else None,strict_win=win,missing_methods=unknown,
                           outcome="null" if gap is None or unknown else "WIN" if gap>0 else "TIE" if gap==0 else "LOSS"))
    return result

def paired_boot(D,G,bases,rng):
    # V sorts string-valued CSV triple identities before assigning indices.
    triples=sorted({tuple(map(str,q[:3])) for q in D})
    by={t:i for i,t in enumerate(triples)}
    index=np.repeat([by[tuple(map(str,q[:3]))] for q in D],2)
    n=len(triples);counts=np.bincount(index,minlength=n)
    sums=[np.bincount(index,weights=arr.mean(axis=0),minlength=n) for arr in [G,*bases]]
    red=[[] for _ in bases];delta=[[] for _ in bases]
    for _ in range(40):
        weights=rng.multinomial(n,np.full(n,1/n),size=100)
        o=weights@sums[0];num=weights@counts
        for i,b in enumerate(sums[1:]):
            den=weights@b;delta[i].extend((den-o)/num)
            if np.all(den>0):red[i].extend(100*(1-o/den))
    answer=[]
    for i,B in enumerate(bases):
        ci=np.quantile(red[i],[.025,.975]).tolist() if len(red[i])==4000 else [None,None]
        diff=np.quantile(delta[i],[.025,.975]).tolist()
        answer.append(dict(draws=4000,triples=n,queries=len(index),reduction_pct=100*(1-avg(G)/avg(B)) if avg(B)>0 else None,
                           lo_pct=ci[0],hi_pct=ci[1],gapdiff_low=diff[0],gapdiff_high=diff[1]))
    return answer

def strata(U,R,nr):
    mu=np.log(R).mean(0);sd=np.log(R).std(axis=0,ddof=1)
    masks=[nr==0,(nr>=1)&(nr<=5),(nr>=6)&(nr<=20),nr>20]
    result=[]
    for name,mask in zip(BINS,masks):
        result.append(dict(stratum=name,queries=int(mask.sum()),
            under=avg(np.log(U[:,mask])<mu[mask]-2*sd[mask]) if mask.any() else None,
            over=avg(np.log(U[:,mask])>mu[mask]+2*sd[mask]) if mask.any() else None,
            below_all=avg(U[:,mask]<R[:,mask].min(0)) if mask.any() else None,
            above_all=avg(U[:,mask]>R[:,mask].max(0)) if mask.any() else None))
    return result

def detailed(data,runs,cell,rng):
    D=data["D"];R=data["R"];ordered=[(*map(int,q),side) for q in D for side in ("rhs","lhs")]
    allrows=[]
    for seed,raw in enumerate(runs):
        keyed={tuple(int(row[k]) for k in ("s","r","o","t"))+(row["direction"],):row for row in raw}
        require(len(ordered)==len(raw)==len(keyed) and set(ordered)==set(keyed),"FX/baseline query keys differ")
        rows=[keyed[k] for k in ordered]
        require(all(int(r["seed"])==seed for r in rows),"Wrong original seed in facts")
        require(np.array_equal(np.array([json.loads(r["retrain_ranks"]) for r in rows]).T,R),"FX and historical reference vectors differ")
        allrows.append(rows)
    def field(k,cast):
        return np.asarray([[cast(r[k]) for r in rows] for rows in allrows])
    U=field("rank_U",int);mu=np.log(R).mean(axis=0);G=abs(np.log(U)-mu)
    require(np.allclose(field("gap",float),G,rtol=0,atol=1e-12),"facts G differs from ranks")
    pred=field("pred_mu",float);sigma=field("sigma_hat",float);S=field("igpu_score",float);nr=field("n_R",int)
    for a in (pred,sigma,S,nr):require(np.all(a==a[0]),"Seed-independent predictor/query features differ")
    truth=np.tile(mu,3)
    predq=dict(spearman=rho(pred.ravel(),truth),mae=avg(abs(pred-mu)),coverage=avg(abs(pred-mu)<=.35*sigma),
               unique_queries=len(mu),pooled_rows=3*len(mu))
    ig=dict(spearman=rho(S.ravel(),truth),unique_queries=len(mu),pooled_rows=3*len(mu))
    mad=avg(abs(mu-np.median(mu)))
    groups=np.digitize(nr[0],[1,6,21])
    conditional=sum(float(abs(mu[groups==g]-np.median(mu[groups==g])).sum()) for g in set(groups))/len(mu)
    madrow=dict(mad=mad,conditional_mad=conditional,rau_gap=avg(G),percent_below_constant=100*(1-avg(G)/mad) if mad else None)
    l=np.log(field("pred_lo",int));h=np.log(field("pred_hi",int));u=np.log(U)
    center=abs((h+l)/2-mu);width=(h-l)/2;res=np.maximum(np.maximum(l-u,u-h),0)
    require(np.all(width>=0) and np.all(G<=center+width+res+1e-7),"Per-query decomposition bound failed")
    dec=dict(center=avg(center),width=avg(width),residual=avg(res),G=avg(G),bound_over_G=avg(center+width+res)/avg(G) if avg(G)>0 else None)
    names=[cell["baseline"],cell["best10"]]
    bases=[np.abs(np.log(np.stack([data[f"{m}_{s}"] for s in range(3)]))-mu) for m in names]
    bs=paired_boot(D,G,bases,rng)
    for row,m,pool in zip(bs,names,("table4_with_IGPU","original_ten")):row.update(baseline=m,pool=pool)
    return dict(U=U,predq=predq,ig=ig,mad=madrow,dec=dec,bootstrap=bs,strata=strata(U,R,nr[0]),n_R=nr[0],gap=avg(G))

def verdicts(cells,altrows,qrows):
    passed=lambda v,fn:None if v is None else bool(fn(v))
    tests={"FX-a1":[passed(r["reduction_pct"],lambda x:x>=40) for r in cells],
           "FX-a2":[passed(r["abs_difference_pp"],lambda x:x<=3) for r in cells],
           "FX-a3":[passed(r["mean_abs_delta"],lambda x:x<=.01) for r in cells],
           "FX-a4":[r["strict_win"] for r in altrows],"FX-a5":[passed(r["spearman"],lambda x:x>=.75) for r in qrows]}
    result={}
    for k,vs in tests.items():
        raw=altrows if k=="FX-a4" else qrows if k=="FX-a5" else cells
        item=count_verdict(vs,46 if k=="FX-a4" else 12)
        item["observations"]=[dict(dataset=r["dataset"],request=r["request"],metric=r.get("metric"),supported=v) for r,v in zip(raw,vs)]
        result[k]=item
    return result
