"""Vectorized implementation of the unchanged v1 band/retention/KL objective."""
import copy
import numpy as np
import torch
from torch.nn import functional as F
from common import seed_all
from legacy_method import queries,masks,pools,same_directed_queries

def padded_masks(q,filters,nr,device):
    lists=masks(q,filters,nr);width=max(map(len,lists),default=1)
    # Pad with the row's answer, already in its mask. No extra sentinel entity.
    result=np.repeat(q[:,2].numpy().astype(np.int64)[:,None],width,axis=1)
    for i,ids in enumerate(lists):result[i,:len(ids)]=np.asarray(ids,dtype=np.int64)
    return torch.as_tensor(result,dtype=torch.int64,device=device)

def competitors(logits,blocked):
    return logits.detach().clone().scatter_(1,blocked.to(device=logits.device,dtype=torch.int64),-torch.inf)

def filtered_ranks(logits,answer,blocked):
    target=logits.gather(1,answer.to(dtype=torch.int64)[:,None])
    return 1+(competitors(logits,blocked)>=target).sum(1)

def band_loss(logits,answer,blocked,lo,hi,margin=.1,return_ranks=False,k_max=None,w_hi=1.):
    answer=answer.to(device=logits.device,dtype=torch.int64)
    lo=torch.as_tensor(lo,device=logits.device,dtype=torch.int64);hi=torch.as_tensor(hi,device=logits.device,dtype=torch.int64)
    target=logits.gather(1,answer[:,None]).squeeze(1);comp=competitors(logits,blocked)
    n=torch.isfinite(comp).sum(1)
    k=min(logits.shape[1],int(hi.max().item())+1 if k_max is None else int(k_max))
    ordered=torch.topk(comp,k=k,dim=1,largest=True,sorted=True).values
    a=(lo-2).clamp(0,k-1);b=(hi-1).clamp(0,k-1)
    c_lo=ordered.gather(1,a[:,None]).squeeze(1);c_hi=ordered.gather(1,b[:,None]).squeeze(1)
    lower=torch.where(lo>1,F.relu(target-c_lo+margin),torch.zeros_like(target))
    upper=torch.where(hi<=n,F.relu(c_hi-target+margin),torch.zeros_like(target))
    losses=lower+float(w_hi)*upper
    if return_ranks:return losses,1+(comp>=target[:,None]).sum(1)
    return losses

def unlearn(model,D,R,days,filters,bounds,cfg):
    seed_all(int(cfg['seed']));rng=np.random.default_rng(int(cfg['seed']))
    device=next(model.parameters()).device;nr=int(model.sizes[1]//2)
    teacher=copy.deepcopy(model).eval()
    for p in teacher.parameters():p.requires_grad_(False)
    optimizer=torch.optim.Adagrad(model.parameters(),lr=float(cfg['learning_rate']))
    d_cpu=queries(D,nr);dq=d_cpu.to(device);rq=queries(R,nr).to(device)
    blocked=padded_masks(d_cpu,filters,nr,device)
    lo_np,hi_np=(np.asarray(x,dtype=np.int64) for x in bounds)
    lo=torch.as_tensor(lo_np,dtype=torch.int64,device=device);hi=torch.as_tensor(hi_np,dtype=torch.int64,device=device)
    local,_=pools(R,D,days);localq=queries(local,nr).to(device)
    same=same_directed_queries(R,D,nr).to(device)
    if not len(same):raise ValueError('No directed same-query other-time KL pool')
    half=int(cfg.get('batch_size',1000)//2)
    def ids(pool,n):return torch.as_tensor(rng.integers(int(len(pool)),size=int(n)),device=device,dtype=torch.int64)
    def retain_batch(kl=False):
        if kl:return torch.cat((same[ids(same,half)],rq[ids(rq,half)]))
        # Same fact/direction sampling law as v1, with all arrays prebuilt.
        ai=rng.integers(len(local),size=half);bi=rng.integers(len(R),size=half)
        direction=rng.integers(2,size=2*half)
        a=torch.as_tensor(ai+direction[:half]*len(local),device=device,dtype=torch.int64)
        b=torch.as_tensor(bi+direction[half:]*len(R),device=device,dtype=torch.int64)
        return torch.cat((localq[a],rq[b]))
    checks=[];stopped=False;model.train();controller=None
    if cfg.get('utility_early_stop'):
        from utility import Rollback
        controller=Rollback(model,cfg['original_valid_mrr'],cfg.get('utility_threshold',.008))
    for step in range(1,int(cfg['steps'])+1):
        chosen=rng.choice(len(dq),size=min(2*half,len(dq)),replace=False).astype(np.int64)
        ix=torch.as_tensor(chosen,device=device,dtype=torch.int64);q=dq[ix];logits=model(q)[0]
        k_max=min(int(model.sizes[2]),int(hi_np[chosen].max())+1)
        loss=band_loss(logits,q[:,2],blocked[ix],lo[ix],hi[ix],float(cfg['margin']),k_max=k_max,w_hi=cfg.get('w_hi',1.)).mean()
        if cfg['lambda_R']:
            r=retain_batch();loss=loss+float(cfg['lambda_R'])*F.cross_entropy(model(r)[0],r[:,2])
        if cfg['lambda_KL']:
            r=retain_batch(True)
            with torch.no_grad():p0=F.softmax(teacher(r)[0],dim=1)
            loss=loss+float(cfg['lambda_KL'])*F.kl_div(F.log_softmax(model(r)[0],dim=1),p0,reduction='batchmean')
        if not torch.isfinite(loss):raise FloatingPointError('DIVERGED: nonfinite objective')
        optimizer.zero_grad();loss.backward();optimizer.step()
        if not all(torch.isfinite(p).all() for p in model.parameters()):raise FloatingPointError('DIVERGED: nonfinite parameters')
        if step%25==0:
            if controller:
                mode=model.training
                score=cfg['valid_evaluator'](model)
                model.train(mode)
                if controller.observe(step,model,score):break
            all_inside=torch.ones((),dtype=torch.bool,device=device)
            with torch.no_grad():
                for start in range(0,len(dq),int(cfg.get('check_batch_size',128))):
                    end=min(len(dq),start+int(cfg.get('check_batch_size',128)));x=dq[start:end]
                    ranks=filtered_ranks(model(x)[0],x[:,2],blocked[start:end])
                    all_inside &= ((ranks>=lo[start:end]) & (ranks<=hi[start:end])).all()
            inside=bool(all_inside.item());checks.append(dict(step=step,all_queries_in_band=inside))
            if inside:stopped=True;break
    return model,dict(steps_run=step,effective_steps=controller.accepted_step if controller and controller.stopped else step,
        utility_rollback=controller.stopped if controller else False,utility_checks=controller.checks if controller else [],
        early_stopped=stopped,checks=checks,check_every=25,
        local_pool=len(local),same_sr_other_time_pool=len(same),mask_shape=list(blocked.shape),sampling='same as v1; prebuilt device tensors')
