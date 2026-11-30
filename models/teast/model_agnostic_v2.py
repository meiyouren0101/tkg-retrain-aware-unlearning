"""Portable unlearning math: only the score/parameter adapter is model-specific."""
from collections import defaultdict
import copy,hashlib,json,math,random
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

def diagonal_fisher(adapter,facts,batch_size=8):
    """Mean per-query squared CE gradients, covering every directed fact.

    Batching changes only memory use, not the empirical Fisher estimator.
    Functional logits make this independent of model architecture and names.
    """
    params=adapter.parameters();q=adapter.directed(facts);n=int(len(q))
    if n==0:raise ValueError('Fisher requires a nonempty query set')
    total={k:torch.zeros_like(p) for k,p in params.items()}
    training=adapter.model.training;adapter.model.eval()
    def ce_one(values,row):
        return F.cross_entropy(adapter.logits(values,row.unsqueeze(0)),row[2].reshape(1))
    grad_one=torch.func.grad(ce_one)
    try:
        for start in range(0,n,int(batch_size)):
            g=torch.func.vmap(grad_one,in_dims=(None,0),randomness='error')(params,q[start:start+int(batch_size)])
            with torch.no_grad():
                for k,value in g.items():total[k].add_(value.square().sum(0).detach())
            del g
        for k in total:
            total[k].div_(n)
            if not torch.isfinite(total[k]).all():raise FloatingPointError('DIVERGED: nonfinite SSD Fisher')
    finally:adapter.model.train(training)
    return total

def ssd(adapter,D,R,cfg):
    """Eq.(4): select by strict Fisher ratio, dampen once, no optimizer."""
    import time
    params=adapter.parameters();full=sorted(D+R);deleted=sorted(D)
    # The caller owns this cache per original checkpoint/shard. Keys contain
    # the untouched parameter digest and exact data, never dampened weights.
    cache=cfg.get('_fisher_cache',{})
    base=hashlib.sha256(flatten(p.detach() for p in params.values()).cpu().numpy().tobytes()).hexdigest()
    measured={};reused={};importance={}
    for label,facts in (('full',full),('deleted',deleted)):
        data_sha=hashlib.sha256(np.asarray(facts,dtype=np.int64).tobytes()).hexdigest();key=(base,data_sha,int(cfg['fisher_batch_size']))
        reused[label]=key in cache
        if key not in cache:
            if adapter.device.type=='cuda':torch.cuda.synchronize()
            start=time.perf_counter();values=diagonal_fisher(adapter,facts,int(cfg['fisher_batch_size']))
            if adapter.device.type=='cuda':torch.cuda.synchronize()
            cache[key]=(values,time.perf_counter()-start)
        importance[label],measured[label]=cache[key]
    alpha=float(cfg['alpha']);lam=float(cfg['lambda']);selected=0;changed=0;elements=0
    with torch.no_grad():
        for name,p in params.items():
            fd=importance['deleted'][name];ff=importance['full'][name];mask=fd>alpha*ff
            # Divide only selected entries: fd>0 there, so 0/0 is avoided
            # without adding an epsilon or altering the specified ratio.
            factor=torch.clamp(lam*ff[mask]/fd[mask],max=1.)
            old=p[mask].clone();p[mask]=old*factor
            selected+=int(mask.sum());changed+=int((old!=p[mask]).sum());elements+=p.numel()
    finite(adapter.model)
    return dict(no_optimizer=True,gradient_updates=0,alpha=alpha,dampening_lambda=lam,selected_parameters=selected,
        changed_parameters=changed,total_parameters=elements,fisher_estimator='mean squared per-query CE gradient',
        fisher_queries=dict(full=2*len(full),deleted=2*len(D)),fisher_includes_complete_training_set=True,
        fisher_batch_size=int(cfg['fisher_batch_size']),fisher_cache_reused=reused,fisher_seconds=measured)

def random_labeling(adapter,D,R,cfg):
    """Fixed false answers, bidirectional CE, one equally weighted R CE per step."""
    from sampling import Corruptor
    params=adapter.parameters();rng=np.random.default_rng(int(cfg['seed']))
    d=adapter.directed(D);r=adapter.directed(R)
    truth=adapter.directed(D+R).cpu().tolist();sampler=Corruptor(truth,int(adapter.n_entities),int(cfg['seed']))
    wrong=d.detach().clone()
    for i,(s,rel,o,t) in enumerate(d.cpu().tolist()):
        wrong[i,2]=int(sampler.draw(sampler.tail[int(s),int(rel),int(t)]|{int(o)}))
    # Sanity-check both directions against original training truth only.
    assert not set(map(tuple,wrong.cpu().tolist())) & sampler.truth
    opt=torch.optim.Adagrad(params.values(),lr=float(cfg['lr']));adapter.model.train();trace=[]
    for step in range(int(cfg['steps'])):
        ix=torch.as_tensor(rng.integers(len(wrong),size=min(int(cfg['batch_size']),len(wrong))),device=adapter.device,dtype=torch.int64)
        ir=torch.as_tensor(rng.integers(len(r),size=min(int(cfg['batch_size']),len(r))),device=adapter.device,dtype=torch.int64)
        q=wrong[ix];keep=r[ir]
        loss_D=F.cross_entropy(adapter.logits(params,q),q[:,2]);loss_R=F.cross_entropy(adapter.logits(params,keep),keep[:,2])
        loss=loss_D+loss_R
        if not torch.isfinite(loss):raise FloatingPointError('DIVERGED: random-label objective')
        opt.zero_grad();loss.backward();opt.step();finite(adapter.model)
        trace.append(dict(step=step+1,ce_wrong=float(loss_D.detach()),ce_retained=float(loss_R.detach())))
    return dict(trace=trace,steps=int(cfg['steps']),optimizer_steps=int(cfg['steps']),retention_steps=int(cfg['steps']),new_Adagrad=True,
        label_policy='one fixed uniformly sampled false answer per directed deletion query; original train truth filtering',
        wrong_labels_sha256=hashlib.sha256(wrong.cpu().numpy().tobytes()).hexdigest(),wrong_query_count=len(wrong),
        wrong_query_examples=wrong[:min(10,len(wrong))].cpu().tolist(),retention_weight=1.)

def finite(model):
    if not all(torch.isfinite(p).all() for p in model.parameters()):raise FloatingPointError('DIVERGED: nonfinite parameters')

def pairwise_dpo(winner,loser,ref_winner,ref_loser,beta=1.):
    delta=F.logsigmoid(winner)-F.logsigmoid(ref_winner)-F.logsigmoid(loser)+F.logsigmoid(ref_loser)
    return -F.logsigmoid(beta*delta).mean()

def graph_margin(adapter,params,positive,negative,ratio,margin):
    """Public GraphDPO: mean negative energy before hinge, normalized by B*(k+1)."""
    pos=adapter.score(params,positive);neg=adapter.score(params,negative).reshape(ratio,-1).mean(0)
    return F.relu(margin-pos+neg).sum()/(len(pos)*(ratio+1))

def boundary(D,R,disliked=None):
    endpoints={int(q[i]) for q in D for i in (0,2)} if disliked is None else set(disliked)
    replay=[q for q in R if q[0] in endpoints or q[2] in endpoints]
    neighbors=defaultdict(set)
    for s,r,o,t in R:neighbors[s].add(o);neighbors[o].add(s)
    distill=set().union(*(neighbors[e] for e in endpoints)) if endpoints else set()
    return replay,neighbors,distill

def graphdpo(adapter,D,R,cfg):
    from sampling import Corruptor
    model=adapter.model;params=adapter.parameters();teacher={k:p.detach().clone() for k,p in params.items()}
    rng=np.random.default_rng(cfg['seed'])
    sampler=Corruptor(adapter.directed(D+R).cpu().tolist(),adapter.n_entities,cfg['seed'])
    head=rng.random(len(D))<.5
    disliked={q[0] if head[i] else q[2] for i,q in enumerate(D)}
    replay,neighbors,distill=boundary(D,R,disliked)
    cap=min(len(replay),math.ceil(cfg['replay_fraction']*(len(D)+len(R))))
    if cap<len(replay):replay=[replay[i] for i in sorted(rng.choice(len(replay),cap,replace=False))]
    winners=[]
    for i,(s,r,o,t) in enumerate(D):
        y=s if head[i] else o;preferred=sampler.draw(set(neighbors[y])|{y})
        winners.append((preferred,r,o,t) if head[i] else (s,r,preferred,t))
    loser_rows=adapter.directed(D).cpu().tolist();winner_rows=adapter.directed(winners).cpu().tolist()
    opt=torch.optim.Adam(params.values(),lr=cfg['lr']);trace=[];b=cfg['batch_size']
    for step in range(cfg['steps']):
        ids=rng.integers(len(loser_rows),size=min(b,len(loser_rows)))
        q=adapter.tensor([loser_rows[int(i)] for i in ids]);lhs=adapter.tensor([winner_rows[int(i)] for i in ids])
        with torch.no_grad():rw=adapter.score(teacher,lhs);rl=adapter.score(teacher,q)
        dpo=pairwise_dpo(adapter.score(params,lhs),adapter.score(params,q),rw,rl,cfg['beta'])
        # Preserve the source's additional preferred-fact margin, including the
        # deleted fact as one of its ten negatives (the other nine are corruptions).
        negative=q.cpu().tolist()+sampler.negatives(lhs.cpu().tolist(),cfg['negative_ratio']-1)
        preferred_margin=graph_margin(adapter,params,lhs,negative,cfg['negative_ratio'],cfg['margin'])
        dl=adapter.distill(params,teacher,distill)
        loss=preferred_margin+cfg['dpo_weight']*dpo+cfg['distill_weight']*dl
        if not torch.isfinite(loss):raise FloatingPointError('DIVERGED: GraphDPO objective')
        opt.zero_grad();loss.backward();opt.step();finite(model)
        replay_loss=loss.detach()*0
        if replay:
            rb=[replay[int(i)] for i in rng.integers(len(replay),size=min(b,len(replay)))]
            rb=adapter.directed(rb).cpu().tolist()
            neg=sampler.negatives(rb,cfg['negative_ratio'])
            replay_loss=graph_margin(adapter,params,rb,neg,cfg['negative_ratio'],cfg['margin'])
            if not torch.isfinite(replay_loss):raise FloatingPointError('DIVERGED: GraphDPO replay objective')
            opt.zero_grad();replay_loss.backward();opt.step();finite(model)
        trace.append(dict(step=step+1,loss=float(loss.detach()+replay_loss.detach()),preferred_margin=float(preferred_margin.detach()),
            dpo=float(dpo.detach()),replay=float(replay_loss.detach()),distill=float(dl.detach())))
    return dict(trace=trace,boundary_replay_facts=len(replay),distill_entities=len(distill),disliked_entities=sorted(disliked),
        preference_pairs=len(loser_rows),out_boundary_graph='retained train, all timestamps',new_Adam=True,
        optimizer_steps=cfg['steps']*(2 if replay else 1),preferred_margin=True,separate_replay_update=True)

class MixerBlock(nn.Module):
    def __init__(self,tokens,channels,hidden):
        super().__init__();self.norm1=nn.LayerNorm(channels);self.norm2=nn.LayerNorm(channels)
        self.token=nn.Sequential(nn.Linear(tokens,hidden),nn.GELU(),nn.Linear(hidden,tokens))
        self.channel=nn.Sequential(nn.Linear(channels,hidden),nn.GELU(),nn.Linear(hidden,channels))
    def forward(self,x):
        x=x+self.token(self.norm1(x).transpose(-1,-2)).transpose(-1,-2)
        return x+self.channel(self.norm2(x))

class GradientMixer(nn.Module):
    def __init__(self,tokens=32,channels=32,hidden=32):
        super().__init__();self.tokens=tokens;self.channels=channels
        self.layers=nn.Sequential(MixerBlock(tokens,channels,hidden),MixerBlock(tokens,channels,hidden))
    def forward(self,gradient):
        n=gradient.numel();width=self.tokens*self.channels
        x=F.pad(gradient,(0,(-n)%width)).reshape(-1,self.tokens,self.channels)
        return self.layers(x).reshape(-1)[:n]

def flatten(values):return torch.cat([p.reshape(-1) for p in values])
def unpack(vector,params):
    out={};start=0
    for k,p in params.items():out[k]=vector[start:start+p.numel()].reshape(p.shape);start+=p.numel()
    if start!=vector.numel():raise ValueError('Update layout differs from parameter layout')
    return out

def simulate_requests(train,count,fractions,seed):
    """Alternating event/pattern requests, exclusively supplied training facts."""
    rng=random.Random(seed);groups=defaultdict(list)
    for q in sorted(set(map(tuple,train))):groups[q[:3]].append(q)
    keys=sorted(groups);requests=[]
    for i in range(count):
        kind='event' if i%2==0 else 'pattern';target=max(1,round(len(train)*fractions[(i//2)%len(fractions)]))
        order=keys.copy();rng.shuffle(order);facts=[]
        for key in order:
            facts.extend([rng.choice(groups[key])] if kind=='event' else groups[key])
            if len(facts)>=target:break
        # Whole patterns can overshoot the simulation budget; real sets unchanged.
        if len(facts)==len(train):facts=groups[order[0]].copy() if kind=='pattern' else facts[:1]
        requests.append(dict(kind=kind,facts=sorted(facts),target=target))
    return requests

def cmd(a,b,order=2):
    if not len(a) or not len(b):raise ValueError('CMD requires nonempty samples')
    a=a.reshape(len(a),-1);b=b.reshape(len(b),-1);ma=a.mean(0);mb=b.mean(0)
    loss=torch.linalg.vector_norm(ma-mb)
    for k in range(2,order+1):loss=loss+torch.linalg.vector_norm(((a-ma)**k).mean(0)-((b-mb)**k).mean(0))
    return loss

def gt_loss(adapter,params,deleted,retained,negative_retained,validation,negative_validation,counterpart,cfg):
    zero=adapter.score(params,deleted)
    ul=F.softplus(zero).mean()  # BCE logits, desired label zero.
    rr=adapter.score(params,retained);rn=adapter.score(params,negative_retained)
    re=(F.softplus(-rr).mean()+F.softplus(rn).mean())*.5
    re_prediction=torch.cat((rr.sigmoid(),rn.sigmoid()))
    vp=torch.cat((adapter.score(params,validation).sigmoid(),adapter.score(params,negative_validation).sigmoid()))
    reg=cmd(re_prediction,vp,cfg['moment_order'])
    counterpart_prediction=adapter.score(params,counterpart).sigmoid()
    ulg=cmd(torch.zeros_like(counterpart_prediction),counterpart_prediction,cfg['moment_order'])
    total=re+cfg['alpha']*reg+cfg['beta']*ul+cfg['gamma']*ulg
    return total,dict(retention=re,regularization=reg,unlearning=ul,unlearning_generalization=ulg)

def initial_gradient(adapter,base,deleted):
    # Eq.5, averaged across the entire request in bounded memory.
    total={k:torch.zeros_like(p) for k,p in base.items()};batch=512
    for i in range(0,len(deleted),batch):
        q=deleted[i:i+batch];loss=F.softplus(adapter.score(base,q)).sum()/len(deleted)
        g=torch.autograd.grad(loss,tuple(base.values()))
        for k,v in zip(base,g):total[k]+=v.detach()
    return flatten(total.values())

def gradient_transformation(adapter,D,R,cfg):
    from sampling import Corruptor
    model=adapter.model;params=adapter.parameters();base={k:p.detach().clone().requires_grad_(True) for k,p in params.items()}
    mixer=GradientMixer(cfg['tokens'],cfg['channels'],cfg['hidden']).to(adapter.device)
    audit={};state=cfg.get('transformer_state')
    if state is not None:mixer.load_state_dict(state)
    else:
        pool=cfg['simulation_pool'];validation=cfg['validation']
        if not pool or not validation:raise ValueError('GT needs training-only simulation pool and validation predictions')
        requests=simulate_requests(pool,cfg['requests'],cfg['request_fractions'],cfg['simulation_seed'])
        rng=np.random.default_rng(cfg['seed']);sampler=Corruptor(cfg.get('training_truth',pool),adapter.n_entities,cfg['seed'])
        cache=cfg.get('_simulation_cache',{});cache_key=hashlib.sha256(flatten(p.detach() for p in base.values()).cpu().numpy().tobytes()).hexdigest()
        if cache.get('key')!=cache_key:cache.clear();cache.update(key=cache_key,gradients={})
        opt=torch.optim.Adam(mixer.parameters(),lr=cfg['lr']);trace=[]
        for epoch in range(cfg['epochs']):
            for j in rng.permutation(len(requests)):
                request=requests[int(j)];deleted=request['facts'];ds=set(deleted);retained=[q for q in pool if q not in ds]
                if not retained:raise ValueError('Simulated request leaves empty retained set')
                if int(j) not in cache['gradients']:cache['gradients'][int(j)]=initial_gradient(adapter,base,deleted).cpu()
                g=cache['gradients'][int(j)].to(adapter.device)
                update=unpack(cfg['output_scale']*mixer(g),base);changed={k:p.detach()+update[k] for k,p in base.items()}
                def sample(q):return [q[int(i)] for i in rng.integers(len(q),size=min(cfg['batch_size'],len(q)))]
                d=sample(deleted);r=sample(retained);v=sample(validation)
                nr=sampler.negatives(r);nv=sampler.negatives(v)
                counterpart=sampler.negatives(d)
                loss,parts=gt_loss(adapter,changed,d,r,nr,v,nv,counterpart,cfg)
                if not torch.isfinite(loss):raise FloatingPointError('DIVERGED: GT training objective')
                opt.zero_grad();loss.backward();opt.step()
                trace.append(dict(epoch=epoch+1,request=int(j),loss=float(loss.detach()),**{k:float(v.detach()) for k,v in parts.items()}))
        audit=dict(request_count=len(requests),request_kinds=[r['kind'] for r in requests],
            requests_sha256=hashlib.sha256(json.dumps(requests,sort_keys=True).encode()).hexdigest(),trace=trace,
            initial_gradient_cache_entries=len(cache['gradients']),trained_on_real_request=False)
    real_gradient=initial_gradient(adapter,base,D)
    with torch.no_grad():delta=unpack(cfg['output_scale']*mixer(real_gradient),params)
    with torch.no_grad():
        for k,p in params.items():p.add_(delta[k])
    finite(model);model._transformer_state={k:p.detach().cpu().clone() for k,p in mixer.state_dict().items()}
    return dict(**audit,reused_transformer=state is not None,mixer_layers=2,mixer_tokens=cfg['tokens'],mixer_channels=cfg['channels'])

def zo_gradient(adapter,facts,epsilon,generator):
    """ZO.py: row-shared scaled Gaussian perturbation and mean raw energy."""
    params=adapter.parameters();grads=[]
    with torch.no_grad():
        for p in params.values():
            original=p.detach().clone();noise=torch.randn(p.shape[1],generator=generator,dtype=p.dtype)*epsilon
            noise=noise.to(p.device).unsqueeze(0).expand_as(p)
            try:
                p.copy_(original+noise);plus=-adapter.score(params,facts).mean()
                p.copy_(original-noise);minus=-adapter.score(params,facts).mean()
                grads.append(((plus-minus)/(2*epsilon)*noise).mean(0))
            finally:p.copy_(original)
    return grads

def woodfisher(gradients,gamma):
    vv=sum((v*v).sum() for v in gradients)
    return [v/gamma+gamma**-2*v*vv/(1+gamma**-1*vv) for v in gradients]

def zerofisher(adapter,D,R,cfg):
    from sampling import Corruptor
    allfacts=D+R
    def batch(facts,offset):
        rng=np.random.default_rng(cfg['sampling_seed']+offset)
        sampler=Corruptor(facts,adapter.n_entities,cfg['sampling_seed']+offset)
        n=max(1,len(facts)//cfg['nbatches']);pos=[facts[int(i)] for i in rng.integers(len(facts),size=n)]
        return pos+sampler.negatives(pos,cfg['negative_entities'],bernoulli=True)
    full=batch(allfacts,0);retained=batch(R,1);g=torch.Generator(device='cpu').manual_seed(cfg['seed'])
    gf=zo_gradient(adapter,full,cfg['epsilon'],g);gr=zo_gradient(adapter,retained,cfg['epsilon'],g)
    # Preserve the audited official code, including its published-code quirks.
    v=[a-2*b for a,b in zip(gf,gr)];h=[x.clone() for x in v];hv=woodfisher(gf,cfg['gamma'])
    for _ in range(cfg['iteration']):h=[a+(1-cfg['damp'])*b-c/cfg['scale'] for a,b,c in zip(v,h,hv)]
    with torch.no_grad():
        for p,update in zip(adapter.parameters().values(),h):p.add_(update/cfg['scale'])
    finite(adapter.model)
    return dict(full_batch_facts=len(full),retained_batch_facts=len(retained),first_batch_only=True,zero_backprop=True,
        native_quirks='row-shared epsilon-scaled directions; full-2*retained; plus-sign WoodFisher; fixed full hv',
        initial_gradient_norms=[float(x.norm()) for x in gf],update_norms=[float(x.norm()/cfg['scale']) for x in h])
