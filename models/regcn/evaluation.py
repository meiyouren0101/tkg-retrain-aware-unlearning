"""Fixed time filters, four-condition ranks, reference bands, channel decomposition."""
from collections import defaultdict
import math
from pathlib import Path
import numpy as np
import torch
from common import emit,dict_table
from data import filters,tuples
from deletions import nbin,dbin,N_BINS,D_BINS

def score_rank(scores,targets,blocked):
    """Pessimistic ties, target retained, int64 masks, canonical filters untouched."""
    if not torch.isfinite(scores).all():raise FloatingPointError('DIVERGED: nonfinite scores')
    target=torch.as_tensor(targets,dtype=torch.long,device=scores.device)
    truth=scores[torch.arange(len(target),device=scores.device),target].clone()
    raw=(scores>=truth[:,None]).sum(1)
    filtered=scores.clone()
    for i,answers in enumerate(blocked):
        ids=[int(x) for x in answers if int(x)!=int(target[i])]
        if ids:filtered[i,torch.as_tensor(ids,dtype=torch.int64,device=scores.device)]=-torch.inf
    ranks=(filtered>=truth[:,None]).sum(1)
    return raw.cpu().numpy().astype(np.int64),ranks.cpu().numpy().astype(np.int64)

def rank_facts(engine,facts,history,data):
    facts=np.asarray(facts,dtype=np.int64).reshape(-1,4);n=len(facts);nr=engine.nr
    out={k:{s:np.zeros(n,dtype=np.int64) for s in ('rhs','lhs')} for k in ('raw','filtered')}
    skip=filters(data)
    for t in sorted(set(map(int,facts[:,3]))):
        ids=np.flatnonzero(facts[:,3]==t);triples=facts[ids,:3];size=len(ids)
        allq=engine.bidirectional(triples).cpu().numpy()
        for start,scores in engine.scores(history,t,triples):
            q=allq[start:start+len(scores)]
            raw,fil=score_rank(scores,q[:,2],[skip.get((int(s),int(r),int(t)),()) for s,r,_ in q])
            for j,(a,b) in enumerate(zip(raw,fil),start):
                side='rhs' if j<size else 'lhs';i=int(ids[j%size])
                out['raw'][side][i]=int(a);out['filtered'][side][i]=int(b)
    return {k:{s:v.tolist() for s,v in d.items()} for k,d in out.items()}

def metrics(ranks):
    result={}
    for scope,sides in ranks.items():
        r=np.asarray(sides['rhs']+sides['lhs'],dtype=float)
        result[scope]={k:None for k in ('mrr','hits1','hits3','hits10')} if not len(r) else dict(mrr=float(np.mean(1/r)),**{f'hits{k}':float(np.mean(r<=k)) for k in (1,3,10)})
    return result

def gap_stats(u,refs,ddof=1):
    lr=np.log(np.asarray(refs,dtype=float));signed=float(math.log(u)-lr.mean())
    sd=float(lr.std(ddof=ddof)) if len(lr)>ddof else None
    return dict(gap=abs(signed),signed_gap=signed,cover_minmax=min(refs)<=u<=max(refs),
                cover_log2sd=abs(signed)<=2*sd if sd is not None else None,insufficient=signed<0,excessive=signed>0,
                retrain_log_mean=float(lr.mean()),retrain_log_sd=sd,retrain_min=min(refs),retrain_max=max(refs))

def channels(a,b,c,refs,epsilon=1e-12):
    la,lb,lc=map(math.log,(a,b,c));lr=float(np.log(np.asarray(refs,dtype=float)).mean())
    historical=lb-la;param=lr-lb
    return dict(history_channel=historical,parameter_channel=param,
                elimination_ratio=(lc-lb)/param if abs(param)>epsilon else None,
                ratio_undefined=abs(param)<=epsilon,removed_parameter_change=lc-lb)

def compare(facts,ann,a,b,c,refs,condition='C',ddof=1):
    rows=[]
    for i,(q,an) in enumerate(zip(tuples(facts),ann)):
        for side in ('rhs','lhs'):
            ar=a['filtered'][side][i];br=b['filtered'][side][i];cr=c['filtered'][side][i]
            rr=[r['filtered'][side][i] for r in refs]
            rows.append(dict(zip(('s','r','o','t'),q),n=an[0],delta_days=an[1],n_R=an[2],delta_R_days=an[3],
                             direction=side,condition=condition,rank_A=ar,rank_B=br,rank_C=cr,rank_U=cr,
                             raw_rank_A=a['raw'][side][i],raw_rank_B=b['raw'][side][i],raw_rank_C=c['raw'][side][i],
                             retrain_ranks=rr,raw_retrain_ranks=[r['raw'][side][i] for r in refs],
                             **gap_stats(cr,rr,ddof),**channels(ar,br,cr,rr)))
    return rows

def mean(rows,key):
    values=[r[key] for r in rows if r.get(key) is not None]
    return float(np.mean(values)) if values else None

def strata(rows):
    out=[]
    for side in ('rhs','lhs','both'):
        for n in N_BINS:
            for d in D_BINS:
                group=[r for r in rows if nbin(r['n_R'])==n and dbin(r['delta_R_days'])==d and (side=='both' or r['direction']==side)]
                out.append(dict(direction=side,n_R_bin=n,delta_R_bin=d,n_queries=len(group),
                    **{k:mean(group,k) for k in ('gap','signed_gap','cover_minmax','cover_log2sd','insufficient','excessive')}))
    return out

def channel_groups(rows,deletion_type,method,seed):
    out=[]
    for group in ('all','0','1-5','6-20','>20','>=6'):
        values=[r for r in rows if group=='all' or (group=='>=6' and r['n_R']>=6) or nbin(r['n_R'])==group]
        den=mean(values,'parameter_channel');num=mean(values,'removed_parameter_change')
        out.append(dict(deletion_type=deletion_type,method=method,seed=seed,n_R_bin=group,n_queries=len(values),
                 history_channel=mean(values,'history_channel'),parameter_channel=den,
                 mean_fact_elimination_ratio=mean(values,'elimination_ratio'),
                 ratio_of_mean_changes=num/den if den is not None and abs(den)>1e-12 else None,
                 ratio_undefined_count=sum(r['ratio_undefined'] for r in values),cover_minmax=mean(values,'cover_minmax')))
    return out

def write_evaluation(out,rows,deletion_type,method,seed):
    out=Path(out);dict_table(out/'facts.csv',rows)
    dict_table(out/'strata.csv',strata(rows));dict_table(out/'channels.csv',channel_groups(rows,deletion_type,method,seed))
    emit(out/'summary.json',dict(n_queries=len(rows),gap=mean(rows,'gap'),cover_minmax=mean(rows,'cover_minmax'),
                                history_channel=mean(rows,'history_channel'),parameter_channel=mean(rows,'parameter_channel')))

