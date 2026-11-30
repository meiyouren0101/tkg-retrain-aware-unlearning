"""TNTComplEx score bridge. No changes to the vendor or training algorithm."""
from collections import defaultdict
import numpy as np
import torch
from torch.nn import functional as F

class TNTAdapter:
    def __init__(self,model):
        self.model=model;self.n_entities=model.sizes[0];self.n_relations=model.sizes[1]//2
        self.rank=model.rank;self.device=next(model.parameters()).device
    def parameters(self):return dict(self.model.named_parameters())
    def tensor(self,facts):return torch.as_tensor(np.asarray(facts,dtype=np.int64),dtype=torch.long,device=self.device).reshape(-1,4)
    def directed(self,facts):
        q=self.tensor(facts);inv=q.clone();inv[:,0]=q[:,2];inv[:,2]=q[:,0];inv[:,1]+=self.n_relations
        return torch.cat((q,inv))
    def logits(self,params,facts):
        """Functional full-entity decoder; supports per-query torch.func grads."""
        x=self.tensor(facts) if not torch.is_tensor(facts) else facts.to(self.device,dtype=torch.int64)
        w=[params[f'embeddings.{i}.weight'] for i in range(4)]
        a,b=F.embedding(x[:,0],w[0]).chunk(2,1)
        e,f=F.embedding(x[:,1],w[1]).chunk(2,1)
        g,h=F.embedding(x[:,3],w[2]).chunk(2,1)
        u,v=F.embedding(x[:,1],w[3]).chunk(2,1)
        c,d=w[0].chunk(2,1);rr=e*g-f*h+u;ri=f*g+e*h+v
        return (a*rr-b*ri)@c.T+(b*rr+a*ri)@d.T
    def score(self,params,facts):
        x=self.tensor(facts) if not torch.is_tensor(facts) else facts.to(self.device,dtype=torch.long)
        # Dense embedding gradients are needed by the learned update, not a
        # change to model weights, logits, architecture or training hyperparams.
        w=[params[f'embeddings.{i}.weight'] for i in range(4)]
        lhs=F.embedding(x[:,0],w[0]);rhs=F.embedding(x[:,2],w[0])
        rel=F.embedding(x[:,1],w[1]);tm=F.embedding(x[:,3],w[2]);rnt=F.embedding(x[:,1],w[3])
        a,b=lhs.chunk(2,1);c,d=rhs.chunk(2,1);e,f=rel.chunk(2,1);g,h=tm.chunk(2,1);u,v=rnt.chunk(2,1)
        rr=e*g-f*h+u;ri=f*g+e*h+v
        return ((a*rr-b*ri)*c+(b*rr+a*ri)*d).sum(1)
    def distill(self,params,teacher,entities):
        loss=next(iter(params.values())).sum()*0
        ids=torch.as_tensor(sorted(entities),dtype=torch.long,device=self.device)
        if len(ids):loss=F.smooth_l1_loss(params['embeddings.0.weight'][ids],teacher['embeddings.0.weight'][ids],reduction='sum')
        # TNT has dynamic/static relation tables and a time table.
        for i in (1,2,3):loss=loss+F.smooth_l1_loss(params[f'embeddings.{i}.weight'],teacher[f'embeddings.{i}.weight'],reduction='sum')
        return loss

def safe_filters(filters):
    return {side:{tuple(map(int,k)):[int(x) for x in v] for k,v in mapping.items()} for side,mapping in filters.items()}
