"""Functional TeAST decoder, exactly preserving upstream phase/scaling math."""
import sys
from pathlib import Path
import torch
from torch.nn import functional as F
from adapters import TNTAdapter
sys.path.insert(0,str(Path(__file__).parent/'vendor/teast'))
from models import TeAST

class TeASTAdapter(TNTAdapter):
    def representation(self,params,x):
        w=[params[f'embeddings.{i}.weight'] for i in range(4)]
        a,b=F.embedding(x[:,0],w[0]).chunk(2,1)
        rel=F.embedding(x[:,1],w[1]);e,f=rel[:,:self.rank]/(1/self.model.pi),rel[:,self.rank:]/(1/self.model.pi)
        g,h=F.embedding(x[:,3],w[2]).chunk(2,1)
        phase=F.embedding(x[:,3],w[3]).abs();u,v=phase[:,:self.rank].sin(),phase[:,self.rank:].sin()
        rt0,rt1,rt2,rt3=e*g+u,f*g+u,e*h+v,f*h+v
        rr,ri=rt0-rt3,rt1+rt2
        return a*rr-b*ri,b*rr+a*ri,w[0]
    def logits(self,params,facts):
        x=self.tensor(facts) if not torch.is_tensor(facts) else facts.to(self.device,dtype=torch.int64)
        a,b,right=self.representation(params,x);c,d=right.chunk(2,1);return a@c.T+b@d.T
    def score(self,params,facts):
        x=self.tensor(facts) if not torch.is_tensor(facts) else facts.to(self.device,dtype=torch.int64)
        a,b,w=self.representation(params,x);c,d=F.embedding(x[:,2],w).chunk(2,1);return (a*c+b*d).sum(1)
    # Four-table distillation from TNTAdapter covers all TeAST parameters:
    # entities, relations, timestamp modulus and timestamp phase.

def adapter(model):return TeASTAdapter(model)
def load_model(path,device,model_name='TeAST'):
    p=torch.load(path,map_location='cpu',weights_only=False)
    if p.get('model_name')!='TeAST' or model_name!='TeAST':raise ValueError('TeAST checkpoint required')
    m=TeAST(tuple(p['sizes']),int(p['rank']),no_time_emb=p['no_time_emb']).to(device);m.load_state_dict(p['state_dict']);return m,p
