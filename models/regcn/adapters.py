"""Functional RE-GCN bridge on a deletion-free history; model bytes unchanged."""
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.func import functional_call
from data import History,tuples

def directed_logits(engine,history,facts,selected=False):
    """Directed (already inverse-augmented) queries, preserving input order."""
    x=torch.as_tensor(facts,dtype=torch.int64,device=engine.device).reshape(-1,4)
    engine.model.eval();parts=[];positions=[]
    for t in sorted(set(map(int,x[:,3].detach().cpu().tolist()))):
        ids=torch.nonzero(x[:,3]==t,as_tuple=False).flatten()
        ent,rel=engine.encode(history,t)
        scores=engine.model.decoder_ob(ent,rel,x[ids,:3],mode='test')
        parts.append(scores.gather(1,x[ids,2,None]).squeeze(1) if selected else scores);positions.append(ids)
    if not parts:return engine.model.dynamic_emb.new_empty((0,engine.nn))
    order=torch.cat(positions);return torch.cat(parts)[torch.argsort(order)]

class _Forward(nn.Module):
    def __init__(self,engine,adapter):
        super().__init__();self.model=engine.model;self.engine=engine;self.adapter=adapter
    def forward(self,x,selected=False):return directed_logits(self.engine,self.adapter.history,x,selected)

class REGCNAdapter:
    def __init__(self,engine,retained):
        self.engine=engine;self.model=engine.model;self.n_entities=engine.nn;self.n_relations=engine.nr
        self.device=engine.device;self.rank=engine.args.n_hidden
        self.shapes={k:tuple(p.shape) for k,p in self.model.named_parameters()}
        # All source kernels assume matrices, including ZeroFisher's row-shared
        # perturbation. Leaf aliases share storage; no parameter is added to RE-GCN.
        self.matrices={k:nn.Parameter(p.detach().reshape(self.matrix_shape(p.shape)),requires_grad=p.requires_grad)
                       for k,p in self.model.named_parameters()}
        self.buffers={k:v.detach().clone() for k,v in self.model.named_buffers()}
        self.set_history(retained);self.wrapper=_Forward(engine,self)
    @staticmethod
    def matrix_shape(shape):
        return (int(shape[0]),int(math.prod(shape[1:]))) if len(shape)>=2 else (1,int(math.prod(shape)))
    def set_history(self,retained):
        self.history=History(retained,self.engine.c['history_length'])
    def parameters(self):return self.matrices
    def tensor(self,facts):return torch.as_tensor(facts if torch.is_tensor(facts) else np.asarray(facts,dtype=np.int64),dtype=torch.int64,device=self.device).reshape(-1,4)
    def directed(self,facts):
        q=self.tensor(facts);inv=q[:,[2,1,0,3]].clone();inv[:,1]+=self.n_relations
        return torch.cat((q,inv))
    def logits(self,params,facts,selected=False):
        mapped={'model.'+k:v.reshape(self.shapes[k]) for k,v in params.items()}
        mapped.update({'model.'+k:v.clone() for k,v in self.buffers.items()})
        result=functional_call(self.wrapper,mapped,(self.tensor(facts),selected),strict=True)
        # Relation decoder and other loss-only parameters have exact zero score
        # derivatives. Explicit zero paths keep the unmodified GT kernel's layout.
        return result+sum(v.sum()*0 for v in params.values())
    def score(self,params,facts):
        return self.logits(params,facts,selected=True)
    def distill(self,params,teacher,entities):
        ids=torch.as_tensor(sorted(map(int,entities)),device=self.device,dtype=torch.int64)
        total=next(iter(params.values())).sum()*0
        for k,p in params.items():
            if k=='dynamic_emb':
                if len(ids):total=total+F.smooth_l1_loss(p[ids],teacher[k][ids],reduction='sum')
            else:total=total+F.smooth_l1_loss(p,teacher[k],reduction='sum')
        return total
