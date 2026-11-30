"""Public unlearn(model,D,R,cfg) and the phase2a UnlearningMethod interface."""
from abc import ABC,abstractmethod
import contextlib,itertools,random
from bisect import bisect_left,bisect_right
from collections import defaultdict
import numpy as np
import torch
from torch.nn import functional as F
from common import seed_all,state_hash
from data import History,snapshots,tuples
from adapters import REGCNAdapter,directed_logits
import model_agnostic as core
from gate_objective import band_loss,filtered_ranks
from legacy_method import pools,same_directed_queries

DOMAIN=('GradientTransformation','GraphDPO','ZeroFisher')
GATES=('full','no_fixed','ridge','oracle')
def names(c):
    result=list(GATES if c['gate_version']=='v2' else ('full','ridge','oracle'))+list(DOMAIN)
    # v5: optional subset (gate-only rerun); history_only and imported baselines are unaffected.
    only=c.get('only_methods')
    return [m for m in result if m in only] if only else result
def grid(c,m):
    if m in GATES:
        g=c['gate'];keys=['lr','z']+(['tau'] if c['gate_version']=='v2' else [])
        return [dict(zip(keys,v)) for v in itertools.product(*(g[k] for k in keys))]
    keys=list(c['grids'][m]);return [dict(zip(keys,v)) for v in itertools.product(*(c['grids'][m][k] for k in keys))]
class UnlearningMethod(ABC):
    @abstractmethod
    def run(self,engine,initial_state,retained,deleted,candidate,seed,bridge):...

class _GradientCache(dict):
    def __init__(self,requests,adapter,history):super().__init__();self.requests=requests;self.adapter=adapter;self.history=history
    def __getitem__(self,key):
        drop=set(self.requests[int(key)]['facts']);self.adapter.set_history([q for q in self.history if q not in drop])
        return super().__getitem__(key)
class SimulationCache(dict):
    def __init__(self,requests,adapter,history):super().__init__();self.requests=requests;self.adapter=adapter;self.history=history
    def update(self,*args,**kwargs):
        values=dict(*args,**kwargs)
        if 'gradients' in values:
            wrapped=_GradientCache(self.requests,self.adapter,self.history);wrapped.update(values['gradients']);values['gradients']=wrapped
        return super().update(values)
def domain_unlearn(adapter,D,R,cfg):
    if cfg['method']!='GradientTransformation':return dict(GraphDPO=core.graphdpo,ZeroFisher=core.zerofisher)[cfg['method']](adapter,D,R,cfg)
    original=core.initial_gradient;history=cfg['history_rows'];requests=core.simulate_requests(cfg['simulation_pool'],cfg['requests'],cfg['request_fractions'],cfg['simulation_seed'])
    cache=cfg.get('_simulation_cache')
    if not isinstance(cache,SimulationCache):cache=SimulationCache(requests,adapter,history);cfg['_simulation_cache']=cache
    cache.adapter=adapter;cache.history=history
    if 'gradients' not in cache:cache['gradients']=_GradientCache(requests,adapter,history)
    elif isinstance(cache['gradients'],_GradientCache):cache['gradients'].adapter=adapter
    def gradient(a,params,drop):
        ds=set(map(tuple,drop));a.set_history([q for q in history if q not in ds]);return original(a,params,drop)
    # Scope is a single worker, never concurrent. Source kernel stays byte-identical.
    core.initial_gradient=gradient
    try:
        result=core.gradient_transformation(adapter,D,R,cfg)
        # The kernel replaces the cache on first fingerprint miss. Wrap it after
        # training so subsequent configurations restore each simulation history.
        current=cache.get('gradients',{})
        if not isinstance(current,_GradientCache):
            wrapped=_GradientCache(requests,adapter,history);wrapped.update(current);cache['gradients']=wrapped
        return result
    finally:core.initial_gradient=original;adapter.set_history(history)

def blocked_for(q,truth,device):
    rows=[]
    for s,r,o,t in q.detach().cpu().tolist():rows.append(sorted(set(map(int,truth.get((int(s),int(r),int(t)),())))|{int(o)}))
    width=max(map(len,rows));a=np.repeat(q[:,2].detach().cpu().numpy()[:,None],width,axis=1).astype(np.int64)
    for i,row in enumerate(rows):a[i,:len(row)]=row
    return torch.as_tensor(a,device=device,dtype=torch.int64)

def local_pool(R,D):
    dates=defaultdict(list)
    for s,r,o,t in D:dates[int(s)].append(int(t));dates[int(o)].append(int(t))
    dates={e:sorted(ts) for e,ts in dates.items()}
    def near(e,t):
        ts=dates.get(int(e),());return bisect_left(ts,int(t)-30)<bisect_right(ts,int(t)+30)
    return [q for q in R if near(q[0],q[3]) or near(q[2],q[3])]

def gate_unlearn(engine,D,R,cfg):
    seed_all(cfg['seed']);rng=np.random.default_rng(cfg['seed']);history=History(R,engine.c['history_length']);model=engine.model
    adapter=REGCNAdapter(engine,cfg['history_rows']);teacher={k:p.detach().clone() for k,p in adapter.parameters().items()}
    dq=adapter.directed(D);rq=adapter.directed(R);same=same_directed_queries(R,D,engine.nr).to(engine.device)
    local=local_pool(R,D)
    local_snap=snapshots(local);keep_snap=snapshots(R);first=min(keep_snap)
    local_times=[t for t in local_snap if t>first];random_times=[t for t in keep_snap if t>first]
    if not local_times or not len(same):raise ValueError('Exact local/random retention or KL pool unavailable')
    drop_times=sorted(set(map(int,dq[:,3].cpu().tolist())));di={t:torch.nonzero(dq[:,3]==t).flatten() for t in drop_times}
    ptime=np.array([len(di[t]) for t in drop_times],dtype=float);ptime/=ptime.sum()
    lo,hi=[np.asarray(x,dtype=np.int64) for x in cfg['bounds']];blocked=blocked_for(dq,cfg['truth'],engine.device)
    # v5: optionally update only the named embedding tables (entity / relation),
    # keeping shared RGCN, GRU, gate and decoder weights fixed, as in TNTComplEx
    # where every parameter is a per-entity or per-relation row.
    pnames=cfg.get('gate_params')
    if pnames:
        named=dict(model.named_parameters());missing=[n for n in pnames if n not in named]
        if missing:raise ValueError('gate_params not found in RE-GCN: '+','.join(missing))
        trainable=[named[n] for n in pnames]
    else:trainable=list(model.parameters())
    opt=torch.optim.Adam(trainable,lr=cfg['lr']);checks=[];stopped=False
    half=max(1,int(cfg['batch_size'])//2)
    # v4 cost fix: each distinct timestamp in a KL batch needs its own RE-GCN
    # history encoding (teacher and student). v3 drew 2*half queries uniformly
    # over all timestamps (~100 encodings per step). v4 first draws at most
    # kl_timestamps timestamps per pool, weighted by eligible queries, then draws
    # the same number of queries uniformly (with replacement) inside them.
    kl_k=max(1,int(cfg.get('kl_timestamps',4)))
    def time_index(a):
        ts=a[:,3].detach().cpu().numpy();uniq=np.unique(ts)
        groups=[np.nonzero(ts==u)[0].astype(np.int64) for u in uniq]
        sizes=np.array([len(g) for g in groups],dtype=float)
        return groups,sizes/sizes.sum()
    same_groups,same_p=time_index(same);rq_groups,rq_p=time_index(rq)
    def choose_kl(a,groups,p):
        k=min(kl_k,len(groups))
        picked=rng.choice(len(groups),size=k,replace=False,p=p)
        pool=np.concatenate([groups[int(i)] for i in picked])
        ids=pool[rng.integers(len(pool),size=half)]
        return a[torch.as_tensor(ids,device=engine.device,dtype=torch.int64)]
    for step in range(1,cfg['steps']+1):
        model.zero_grad(set_to_none=True);t=int(rng.choice(drop_times,p=ptime));available=di[t].cpu().numpy()
        ids=rng.choice(available,size=min(2*half,len(available)),replace=False).astype(np.int64);ix=torch.as_tensor(ids,device=engine.device)
        logits=directed_logits(engine,history,dq[ix]);forget=band_loss(logits,dq[ix,2],blocked[ix],lo[ids],hi[ids],cfg['margin'],w_hi=cfg.get('w_hi',1.)).mean()
        if not torch.isfinite(forget):raise FloatingPointError('DIVERGED: gate band')
        forget.backward();loss_value=float(forget.detach())
        # One native retained snapshot per half; local rows all satisfy the
        # shared-entity <=30-day rule. Time sampling is weighted by eligible facts.
        for pool,times in ((local_snap,local_times),(keep_snap,random_times)):
            probabilities=np.array([len(pool[t]) for t in times],float);probabilities/=probabilities.sum()
            rt=int(rng.choice(times,p=probabilities));rows=pool[rt];cap=cfg['retention_snapshot_cap']
            if len(rows)>cap:rows=rows[rng.choice(len(rows),cap,replace=False)]
            model.train();native=model.get_loss(engine.history_graphs(history,rt),torch.as_tensor(rows,device=engine.device,dtype=torch.int64),engine.static,engine.cuda)
            retain=(engine.args.task_weight*native[0]+(1-engine.args.task_weight)*native[1]+native[2]).sum()*.5*cfg['lambda_R']
            if not torch.isfinite(retain):raise FloatingPointError('DIVERGED: gate retention')
            retain.backward();loss_value+=float(retain.detach())
        # Exact half same directed query at other times, half random retained
        # directed queries; per-time backward bounds graph memory, one Adam step.
        klq=torch.cat((choose_kl(same,same_groups,same_p),choose_kl(rq,rq_groups,rq_p)))
        for kt in sorted(set(map(int,klq[:,3].cpu().tolist()))):
            q=klq[klq[:,3]==kt]
            with torch.no_grad():p0=F.softmax(adapter.logits(teacher,q),dim=1)
            kl=F.kl_div(F.log_softmax(directed_logits(engine,history,q),dim=1),p0,reduction='batchmean')*len(q)/len(klq)*cfg['lambda_KL']
            if not torch.isfinite(kl):raise FloatingPointError('DIVERGED: gate KL')
            kl.backward();loss_value+=float(kl.detach())
        if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.parameters()):raise FloatingPointError('DIVERGED: gate gradient')
        opt.step();core.finite(model)
        if step%cfg['check_every']==0:
            inside=True
            with torch.no_grad():
                for t in drop_times:
                    ix=di[t];ranks=filtered_ranks(directed_logits(engine,history,dq[ix]),dq[ix,2],blocked[ix]).cpu().numpy();ii=ix.cpu().numpy()
                    if not np.all((ranks>=lo[ii])&(ranks<=hi[ii])):inside=False
            checks.append(dict(step=step,all_queries_in_band=inside))
            if inside:stopped=True;break
    return dict(steps_run=step,early_stopped=stopped,checks=checks,last_loss=loss_value,new_Adam=True,history='B',margin=cfg['margin'],
                kl_timestamps_per_pool=kl_k,kl_sampling='v4: k timestamps per pool weighted by eligible queries, then uniform with replacement',
                updated_parameters=list(pnames) if pnames else 'all')

def unlearn(model,D,R,cfg):
    engine=cfg['engine'];D=tuples(np.asarray(D,dtype=np.int64));R=tuples(np.asarray(R,dtype=np.int64))
    if set(D)&set(R) or not D or not R:raise ValueError('Nonempty disjoint D/R required')
    seed_all(cfg['seed']);engine.model.eval()
    if cfg['method'] in DOMAIN:
        audit=domain_unlearn(REGCNAdapter(engine,cfg['history_rows']),D,R,cfg)
    elif cfg['method'] in GATES:audit=gate_unlearn(engine,D,R,cfg)
    elif cfg['method']=='history_only':audit=dict(history='B',parameters_changed=False)
    else:raise ValueError('Unknown method')
    model._unlearn_audit=audit;return model

class Method(UnlearningMethod):
    def __init__(self,name,cfg):self.name=name;self.cfg=cfg
    def run(self,engine,initial_state,retained,deleted,candidate,seed,bridge):
        seed_all(seed);engine.model.load_state_dict(initial_state);bridge('initial',state_hash(engine.model))
        cfg=dict(self.cfg,**candidate,method=self.name,seed=seed,engine=engine)
        unlearn(engine.model,deleted,retained,cfg);return engine.model._unlearn_audit
