"""RandomLabeling definitions extracted byte-for-byte from the delivered v2 core."""

import hashlib

import numpy as np

import torch

from torch.nn import functional as F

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
