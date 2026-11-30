"""Bidirectional filtered band loss, retention CE and forward teacher KL."""
from bisect import bisect_left, bisect_right
from collections import defaultdict
import copy
import math
import numpy as np
import torch
from torch.nn import functional as F
from common import seed_all

def queries(facts,nr):
    x=torch.as_tensor(facts,dtype=torch.long).reshape(-1,4)
    inv=x.clone(); inv[:,0],inv[:,2]=x[:,2],x[:,0]; inv[:,1]+=nr
    return torch.cat((x,inv))

def masks(q,filters,nr):
    result=[]
    for s,r,o,t in q.tolist():
        side='rhs' if r<nr else 'lhs'
        # to_skip.pickle stores numpy uint64 ids; torch cannot index with uint64, so cast to Python int.
        result.append(sorted({int(x) for x in filters[side].get((s,r,t),())}|{int(o)}))
    return result

def band_loss(logits,answer,blocked,lo,hi,margin=.1,return_ranks=False):
    target=logits.gather(1,answer[:,None]).squeeze(1)
    competitors=logits.detach().clone()
    for i,ids in enumerate(blocked):competitors[i,ids]=-torch.inf
    # c_k is a competitor order statistic. Sorting has no gradient.
    ordered=competitors.sort(dim=1,descending=True).values
    n=torch.isfinite(ordered).sum(dim=1)
    lo=torch.as_tensor(lo,device=logits.device,dtype=torch.long)
    hi=torch.as_tensor(hi,device=logits.device,dtype=torch.long)
    # Impossible lower bounds remain explicit and prevent early-stop success.
    lower_index=(lo-2).clamp(0,logits.shape[1]-1)
    upper_index=(hi-1).clamp(0,logits.shape[1]-1)
    c_lo=ordered.gather(1,lower_index[:,None]).squeeze(1)
    c_hi=ordered.gather(1,upper_index[:,None]).squeeze(1)
    lower=torch.where(lo>1,F.relu(target-c_lo+margin),torch.zeros_like(target))
    upper=torch.where(hi<=n,F.relu(c_hi-target+margin),torch.zeros_like(target))
    losses=lower+upper
    if return_ranks:
        return losses,1+(competitors>=target[:,None]).sum(dim=1)
    return losses

def pools(R,D,days):
    entity=defaultdict(list); sr=defaultdict(set)
    for s,r,o,t in D:
        entity[s].append(days[t]); entity[o].append(days[t]); sr[s,r].add(t)
    entity={e:sorted(ts) for e,ts in entity.items()}
    def nearby(e,t):
        ts=entity.get(e,()); return bisect_left(ts,t-30)<bisect_right(ts,t+30)
    local=[q for q in R if nearby(q[0],days[q[3]]) or nearby(q[2],days[q[3]])]
    same=[q for q in R if (q[0],q[1]) in sr and any(q[3]!=t for t in sr[q[0],q[1]])]
    if not local or not same:raise ValueError('Cannot satisfy exact half local / same-(s,r)-other-time sampling')
    return local,same

def same_directed_queries(R,D,nr):
    times=defaultdict(set)
    for s,r,o,t in queries(D,nr).tolist():times[s,r].add(t)
    return torch.as_tensor([q for q in queries(R,nr).tolist() if
        (q[0],q[1]) in times and any(q[3]!=t for t in times[q[0],q[1]])],dtype=torch.long).reshape(-1,4)

def unlearn(model,D,R,days,filters,mu,sigma,cfg):
    seed_all(cfg['seed']); rng=np.random.default_rng(cfg['seed'])
    device=next(model.parameters()).device; nr=model.sizes[1]//2
    teacher=copy.deepcopy(model).eval()
    for p in teacher.parameters():p.requires_grad_(False)
    optimizer=torch.optim.Adagrad(model.parameters(),lr=cfg['learning_rate'])
    dq=queries(D,nr); rq=queries(R,nr);blocked=masks(dq,filters,nr)
    from gate import intervals
    lo,hi=intervals(mu,sigma,cfg['z'])
    local,same=pools(R,D,days)
    same_queries=same_directed_queries(R,D,nr)
    if not len(same_queries):raise ValueError('No directed same-query other-time KL pool')
    half=cfg.get('batch_size',1000)//2
    if half<1:raise ValueError('Batch must contain two halves')
    def retain_batch(pool,directed=False):
        if directed:
            a=pool[rng.integers(len(pool),size=half)]
            b=rq[rng.integers(len(rq),size=half)]
            return torch.cat((a,b)).to(device)
        a=[pool[i] for i in rng.integers(len(pool),size=half)]
        b=[R[i] for i in rng.integers(len(R),size=half)]
        q=queries(a+b,nr)
        # Sample both directions with equal probability; fixed 2*half size.
        idx=rng.integers(2,size=2*half)*2*half+np.arange(2*half)
        return q[idx].to(device)
    checks=[]; stopped=False
    model.train()
    for step in range(1,cfg['steps']+1):
        ids=rng.choice(len(dq),size=min(2*half,len(dq)),replace=False)
        q=dq[ids].to(device); logits=model(q)[0]
        if cfg['variant']=='weighted_ga':
            weights=1-np.exp(-np.maximum(0,mu[ids]-cfg['z']*sigma[ids]))
            forget=-(torch.as_tensor(weights,device=device,dtype=logits.dtype)*F.cross_entropy(logits,q[:,2],reduction='none')).mean()
        else:
            forget=band_loss(logits,q[:,2],[blocked[i] for i in ids],lo[ids],hi[ids],cfg['margin']).mean()
        loss=forget
        if cfg['lambda_R']:
            r=retain_batch(local); loss=loss+cfg['lambda_R']*F.cross_entropy(model(r)[0],r[:,2])
        if cfg['lambda_KL']:
            r=retain_batch(same_queries,directed=True)
            with torch.no_grad():p0=F.softmax(teacher(r)[0],dim=1)
            loss=loss+cfg['lambda_KL']*F.kl_div(F.log_softmax(model(r)[0],dim=1),p0,reduction='batchmean')
        if not torch.isfinite(loss):raise FloatingPointError('DIVERGED: nonfinite objective')
        optimizer.zero_grad(); loss.backward(); optimizer.step()
        if step%10==0:
            all_inside=True
            with torch.no_grad():
                for start in range(0,len(dq),cfg.get('check_batch_size',128)):
                    end=min(len(dq),start+cfg.get('check_batch_size',128)); x=dq[start:end].to(device)
                    _,ranks=band_loss(model(x)[0],x[:,2],blocked[start:end],lo[start:end],hi[start:end],cfg['margin'],True)
                    ranks=ranks.cpu().numpy()
                    if not np.all((ranks>=lo[start:end]) & (ranks<=hi[start:end])):all_inside=False
            checks.append(dict(step=step,all_queries_in_band=all_inside))
            if all_inside:stopped=True;break
    return model,dict(steps_run=step,early_stopped=stopped,checks=checks,
        local_pool=len(local),same_sr_other_time_pool=len(same_queries),sampling='half per pool; with replacement; bidirectional')
