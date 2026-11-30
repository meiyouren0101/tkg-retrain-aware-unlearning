"""KG SCRUB and SalUn. Official image scripts are never imported or executed."""
import copy,hashlib,math
import numpy as np
import torch
from torch.nn import functional as F
from common import seed_all
from rl_reference import random_labeling,finite
NAMES=('SCRUB','SalUn')
def grid(c,m):return c['grids'][m]
def directed(model,facts):
 x=torch.as_tensor(np.asarray(facts,dtype=np.int64),device=next(model.parameters()).device,dtype=torch.int64).reshape(-1,4)
 inv=x[:,[2,1,0,3]].clone();inv[:,1]+=model.sizes[1]//2;return torch.cat((x,inv))
def logits(model,q):
 value=model(q)
 if not isinstance(value,(tuple,list)) or len(value) not in (3,4):raise ValueError('Expected tkbc/TeAST three/four forward values')
 return value[0]
def kl_teacher_student(student,teacher,temperature=1.):
 return F.kl_div(F.log_softmax(student/temperature,dim=1),F.softmax(teacher.detach()/temperature,dim=1),reduction='batchmean')*temperature**2
def scrub(model,D,R,cfg):
 teacher=copy.deepcopy(model).eval()
 for p in teacher.parameters():p.requires_grad_(False)
 teacher_hash={k:p.detach().clone() for k,p in teacher.state_dict().items()}
 d=directed(model,D);r=directed(model,R);opt=torch.optim.Adagrad(model.parameters(),lr=float(cfg['lr']));trace=[];steps=0;b=int(cfg['batch_size'])
 model.train()
 for epoch in range(1,int(cfg['epochs'])+1):
  for phase,q in ([('max',d)] if epoch<=int(cfg['max_epochs']) else [])+[('min',r)]:
   order=torch.randperm(len(q),device=q.device);losses=[]
   for start in range(0,len(q),b):
    x=q[order[start:start+b]]
    with torch.no_grad():t=logits(teacher,x)
    s=logits(model,x);kl=kl_teacher_student(s,t,cfg.get('temperature',1.))
    loss=-kl if phase=='max' else float(cfg['alpha'])*kl+float(cfg['gamma'])*F.cross_entropy(s,x[:,2])
    if not torch.isfinite(loss):raise FloatingPointError('DIVERGED: SCRUB objective')
    opt.zero_grad();loss.backward();check_gradients(model);opt.step();finite(model);steps+=1;losses.append(float(loss.detach()))
   trace.append(dict(epoch=epoch,phase=phase,batches=len(losses),loss_mean=float(np.mean(losses))))
 assert all(torch.equal(p,teacher_hash[k]) for k,p in teacher.state_dict().items())
 return dict(trace=trace,optimizer_steps=steps,epochs=int(cfg['epochs']),max_epochs=int(cfg['max_epochs']),new_Adagrad=True,teacher_frozen=True,temperature=cfg.get('temperature',1.),max_objective='-KL(teacher||student)',min_objective='alpha*KL+gamma*CE')
def check_gradients(model):
 for p in model.parameters():
  if p.grad is not None:
   g=p.grad.coalesce().values() if p.grad.is_sparse else p.grad
   if not torch.isfinite(g).all():raise FloatingPointError('DIVERGED: nonfinite gradient')
def saliency(adapter,D,r,batch_size):
 params=adapter.parameters();q=adapter.directed(D);adapter.model.eval();adapter.model.zero_grad()
 for start in range(0,len(q),int(batch_size)):
  x=q[start:start+int(batch_size)];loss=-F.cross_entropy(adapter.logits(params,x),x[:,2],reduction='sum')/len(q)
  if not torch.isfinite(loss):raise FloatingPointError('DIVERGED: saliency objective')
  loss.backward()
 gradients=[]
 for p in params.values():
  g=torch.zeros_like(p) if p.grad is None else p.grad.to_dense() if p.grad.is_sparse else p.grad
  if not torch.isfinite(g).all():raise FloatingPointError('DIVERGED: saliency gradient')
  gradients.append(g.detach().abs().reshape(-1))
 flat=torch.cat(gradients);k=math.floor(float(r)*flat.numel());order=torch.argsort(flat,descending=True,stable=True)
 chosen=torch.zeros_like(flat,dtype=torch.bool);chosen[order[:k]]=True;mask={};at=0
 for name,p in params.items():mask[name]=chosen[at:at+p.numel()].reshape(p.shape);at+=p.numel()
 adapter.model.zero_grad();return mask,dict(selected_parameters=k,total_parameters=flat.numel(),ratio=float(r),tie_policy='stable named-parameter flat index',mask_sha256=hashlib.sha256(chosen.cpu().numpy().tobytes()).hexdigest())
def salun(adapter,D,R,cfg):
 mask,audit=saliency(adapter,D,cfg['r'],cfg['batch_size']);params=adapter.parameters();before={k:p.detach().clone() for k,p in params.items()};hooks=[]
 try:
  for name,p in params.items():hooks.append(p.register_hook(lambda grad,m=mask[name]:grad*m))
  result=random_labeling(adapter,D,R,cfg)  # Byte-identical source function.
  for name,p in params.items():
   if not torch.equal(p.detach()[~mask[name]],before[name][~mask[name]]):raise RuntimeError('Masked-out parameters changed')
 finally:
  for h in hooks:h.remove()
  adapter.model.zero_grad()
 return dict(**result,saliency=audit,masked_out_parameters_unchanged=True)
def unlearn(model,D,R,cfg):
 seed_all(int(cfg['seed']));model.zero_grad();D=[tuple(map(int,q)) for q in D];R=[tuple(map(int,q)) for q in R]
 if not D or not R or set(D)&set(R):raise ValueError('Nonempty disjoint D/R required')
 audit=scrub(model,D,R,cfg) if cfg['method']=='SCRUB' else salun(cfg['adapter'],D,R,cfg)
 model._unlearn_audit=audit;return model
