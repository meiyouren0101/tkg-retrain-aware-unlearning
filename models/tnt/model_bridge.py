"""TComplEx functional bridge; TNTAdapter is copied without modification."""
import sys
from pathlib import Path
import torch
from torch.nn import functional as F
from adapters import TNTAdapter
sys.path.insert(0,str(Path(__file__).parent/'vendor/tkbc/tkbc'))
from models import TNTComplEx,TComplEx

class TComplExAdapter(TNTAdapter):
    def logits(self,params,facts):
        x=self.tensor(facts) if not torch.is_tensor(facts) else facts.to(self.device,dtype=torch.int64)
        w=[params[f'embeddings.{i}.weight'] for i in range(3)]
        a,b=F.embedding(x[:,0],w[0]).chunk(2,1)
        e,f=F.embedding(x[:,1],w[1]).chunk(2,1)
        g,h=F.embedding(x[:,3],w[2]).chunk(2,1)
        c,d=w[0].chunk(2,1);rr=e*g-f*h;ri=f*g+e*h
        return (a*rr-b*ri)@c.T+(b*rr+a*ri)@d.T
    def score(self,params,facts):
        x=self.tensor(facts) if not torch.is_tensor(facts) else facts.to(self.device,dtype=torch.int64)
        w=[params[f'embeddings.{i}.weight'] for i in range(3)]
        a,b=F.embedding(x[:,0],w[0]).chunk(2,1);c,d=F.embedding(x[:,2],w[0]).chunk(2,1)
        e,f=F.embedding(x[:,1],w[1]).chunk(2,1);g,h=F.embedding(x[:,3],w[2]).chunk(2,1)
        rr=e*g-f*h;ri=f*g+e*h
        return ((a*rr-b*ri)*c+(b*rr+a*ri)*d).sum(1)
    def distill(self,params,teacher,entities):
        ids=torch.as_tensor(sorted(entities),dtype=torch.int64,device=self.device)
        loss=next(iter(params.values())).sum()*0
        if len(ids):loss=F.smooth_l1_loss(params['embeddings.0.weight'][ids],teacher['embeddings.0.weight'][ids],reduction='sum')
        for i in (1,2):loss=loss+F.smooth_l1_loss(params[f'embeddings.{i}.weight'],teacher[f'embeddings.{i}.weight'],reduction='sum')
        return loss

def adapter(model):return TComplExAdapter(model) if isinstance(model,TComplEx) else TNTAdapter(model)

def load_model(path,device,model_name):
    p=torch.load(path,map_location='cpu',weights_only=False)
    expected=3 if model_name=='TComplEx' else 4
    if len([k for k in p['state_dict'] if k.startswith('embeddings.')])!=expected:raise ValueError('Backbone/checkpoint mismatch')
    if model_name=='TComplEx' and p.get('model_name')!='TComplEx':raise ValueError('TComplEx checkpoint marker missing')
    cls=TComplEx if model_name=='TComplEx' else TNTComplEx
    model=cls(tuple(map(int,p['sizes'])),int(p['rank']),no_time_emb=bool(p['no_time_emb'])).to(device)
    model.load_state_dict(p['state_dict']);return model,p
