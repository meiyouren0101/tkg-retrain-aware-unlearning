"""Bidirectional phase0 ranks, retraining reference bands and sample audits."""
from collections import Counter, defaultdict
import math
import random
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from common import table, emit
from deletions import annotations, nbin, dbin, N_BINS, D_BINS


def rank_queries(model, facts, filters, batch_size=128):
    model.eval()
    nr = model.sizes[1] // 2
    device = next(model.parameters()).device
    result = {}
    for side in ('rhs', 'lhs'):
        q = [(int(s),int(r),int(o),int(t)) for s,r,o,t in facts] if side == 'rhs' else [(int(o),int(r)+nr,int(s),int(t)) for s,r,o,t in facts]
        if not len(q):
            result[side] = []
            continue
        # A fresh answer list is mandatory: upstream adds the current target.
        targets=defaultdict(list)
        for s,r,o,t in q:targets[s,r,t].append(o)
        targets={k:iter(v) for k,v in targets.items()}
        class CopyFilters(dict):
            def __getitem__(self, key):
                target=next(targets[key])
                return [int(v) for v in super().__getitem__(key) if int(v)!=int(target)]
        f = CopyFilters(filters[side])
        try:
            ranks = model.get_ranking(torch.tensor(q,dtype=torch.long,device=device),f,
                                      batch_size=batch_size,chunk_size=model.sizes[2])
        except AssertionError as exc:
            if any(word in str(exc).lower() for word in ('nan','inf')):raise FloatingPointError('DIVERGED: '+str(exc)) from exc
            raise
        if not torch.isfinite(ranks).all():raise FloatingPointError('DIVERGED: nonfinite ranks')
        result[side] = [int(x) for x in ranks.tolist()]
    return result

def side_ranks(model,facts,filters,side,batch_size=128):
    """One direction for upstream periodic eval, preserving its RNG sampling."""
    nr=model.sizes[1]//2;device=next(model.parameters()).device;targets=defaultdict(list)
    q=[tuple(map(int,x)) for x in facts]
    if side=='lhs':q=[(o,r+nr,s,t) for s,r,o,t in q]
    for s,r,o,t in q:targets[s,r,t].append(o)
    targets={k:iter(v) for k,v in targets.items()}
    class CopyFilters(dict):
        def __getitem__(self,key):
            target=next(targets[key]);return [int(v) for v in super().__getitem__(key) if int(v)!=target]
    model.eval()
    if not q:return []
    try:
        ranks=model.get_ranking(torch.tensor(q,dtype=torch.long,device=device),CopyFilters(filters[side]),
            batch_size=batch_size,chunk_size=model.sizes[2])
    except AssertionError as exc:
        if any(word in str(exc).lower() for word in ('nan','inf')):raise FloatingPointError('DIVERGED: '+str(exc)) from exc
        raise
    if not torch.isfinite(ranks).all():raise FloatingPointError('DIVERGED: nonfinite ranks')
    return [int(v) for v in ranks.tolist()]

def median_one_table(rows):
    out=[]
    for side in ('rhs','lhs','both'):
        for n in (*N_BINS,'>=6','all'):
            for d in (*D_BINS,'all'):
                group=[r for r in rows if (side=='both' or r['direction']==side) and
                    (n=='all' or (n=='>=6' and r['n_R']>=6) or nbin(r['n_R'])==n) and
                    (d=='all' or dbin(r['delta_R_days'])==d)]
                vals=[float(np.median(r['retrain_ranks'])) for r in group]
                out.append(dict(direction=side,n_R_bin=n,delta_R_bin=d,n_queries=len(vals),
                    retrain_median_rank_one_ratio=float(np.mean(np.asarray(vals)==1)) if vals else None,
                    retrain_rank_median=float(np.median(vals)) if vals else None))
    return out


def metrics(ranks):
    all_ranks = np.asarray(ranks['rhs']+ranks['lhs'],dtype=float)
    if not len(all_ranks):
        return {k:None for k in ('mrr','hits1','hits3','hits10')}
    return dict(mrr=float(np.mean(1/all_ranks)),
                **{f'hits{k}':float(np.mean(all_ranks<=k)) for k in (1,3,10)})


def gap_stats(rank_u, rank_r, ddof=1):
    if not rank_r or min([rank_u,*rank_r])<1:
        raise ValueError('Positive ranks and nonempty retraining ensemble required')
    lr=np.log(np.asarray(rank_r,dtype=float))
    signed=float(math.log(rank_u)-np.mean(lr))
    std=float(np.std(lr,ddof=ddof)) if len(lr)>ddof else None
    return dict(gap=abs(signed),signed_gap=signed,
                cover_minmax=min(rank_r)<=rank_u<=max(rank_r),
                cover_log2sd=(abs(signed)<=2*std) if std is not None else None,
                insufficient=(signed < -2*std) if std is not None else None,
                excessive=(signed > 2*std) if std is not None else None,
                below_retrain_mean=signed<0,above_retrain_mean=signed>0,
                retrain_log_mean=float(np.mean(lr)),retrain_log_sd=std,
                retrain_log_lower=float(np.mean(lr)-2*std) if std is not None else None,
                retrain_log_upper=float(np.mean(lr)+2*std) if std is not None else None,
                retrain_min=min(rank_r),retrain_max=max(rank_r))


def compare_queries(facts, annotations_rows, u, refs, ddof):
    rows=[]
    for i,(q,a) in enumerate(zip(facts,annotations_rows)):
        for side in ('rhs','lhs'):
            r=[x[side][i] for x in refs]
            rows.append(dict(zip(('s','r','o','t'),q),n=a[0],delta_days=a[1],n_R=a[2],delta_R_days=a[3],
                             direction=side,rank_U=u[side][i],retrain_ranks=r,**gap_stats(u[side][i],r,ddof)))
    return rows


def strata(rows):
    out=[]
    for side in ('rhs','lhs','both'):
        for n in N_BINS:
            for d in D_BINS:
                group=[r for r in rows if nbin(r['n_R'])==n and dbin(r['delta_R_days'])==d
                       and (side=='both' or r['direction']==side)]
                item=dict(direction=side,n_R_bin=n,delta_R_bin=d,n_queries=len(group))
                for key in ('gap','signed_gap','cover_minmax','cover_log2sd','insufficient','excessive'):
                    values=[r[key] for r in group if r[key] is not None]
                    item[key]=float(np.mean(values)) if values else None
                out.append(item)
    return out


def local_sample(retained, deleted, days, cap, seed, window=30):
    occurrences=defaultdict(list)
    for s,r,o,t in deleted:
        for entity in set((s,o)):
            occurrences[entity].append(days[t])
    eligible=[q for q in retained if any(abs(days[q[3]]-t)<=window
              for e in set((q[0],q[2])) for t in occurrences.get(e,[]))]
    rng=random.Random(seed)
    return sorted(rng.sample(eligible,min(cap,len(eligible)))),len(eligible)


def auc_sample(deleted, test, train, days, seed):
    # Matching n is measured in ORIGINAL train, with same-day occurrences
    # excluded for both D and test queries, exactly as specified.
    train_set=set(train)
    negatives=sorted(set(test)-train_set)
    d_stat=annotations(deleted,train,days)
    n_stat=annotations(negatives,train,days)
    rng=random.Random(seed)
    dp={b:[] for b in N_BINS}
    npool={b:[] for b in N_BINS}
    for q,(n,_) in zip(deleted,d_stat): dp[nbin(n)].append(q)
    for q,(n,_) in zip(negatives,n_stat): npool[nbin(n)].append(q)
    pos,neg,audit=[],[],[]
    for b in N_BINS:
        size=min(len(dp[b]),len(npool[b]))
        pos.extend(rng.sample(dp[b],size))
        neg.extend(rng.sample(npool[b],size))
        audit.append(dict(n_bin=b,deleted_available=len(dp[b]),test_available=len(npool[b]),matched_each=size,
                          deleted_excluded=len(dp[b])-size))
    return pos,neg,audit


def scores(model,facts,batch_size):
    device=next(model.parameters()).device
    out=[]
    model.eval()
    with torch.no_grad():
        for begin in range(0,len(facts),batch_size):
            q=torch.tensor(facts[begin:begin+batch_size],device=device,dtype=torch.long)
            out.extend(model.score(q).reshape(-1).cpu().tolist())
    if not all(math.isfinite(x) for x in out):
        raise FloatingPointError('DIVERGED: nonfinite scores')
    return out


def auc(model,pos,neg,batch_size):
    if not pos or not neg: return None
    return float(roc_auc_score([1]*len(pos)+[0]*len(neg),scores(model,pos+neg,batch_size)))


def write_evaluation(out,rows,summary):
    import json
    out.mkdir(parents=True,exist_ok=True)
    fields=list(rows[0]) if rows else ['s','r','o','t','direction','gap']
    table(out/'facts.csv',fields,[[json.dumps(r[k]) if k=='retrain_ranks' else r[k] for k in fields] for r in rows])
    layers=strata(rows)
    table(out/'strata.csv',list(layers[0]),[[r[k] for k in layers[0]] for r in layers])
    from common import dict_table
    dict_table(out/'retrain_median_one.csv',median_one_table(rows))
    from heatmap import render
    for side in ('rhs','lhs','both'):
        for metric in ('gap','cover_minmax','cover_log2sd','insufficient','excessive'):
            grid=[[next(r[metric] for r in layers if r['direction']==side and r['n_R_bin']==n and r['delta_R_bin']==d)
                   for d in D_BINS] for n in N_BINS]
            render(out/(metric+'_'+side+'.png'),grid,metric,side)
    emit(out/'result.json',summary)
