"""Actual pinned RE-GCN forward, one gate update and B-history ranking on CPU."""
import numpy as np,torch
from common import ROOT,read,state_hash,emit
from regcn import Engine
from data import History,retained,tuples,filters
from methods import Method
from evaluation import rank_facts
c=read(ROOT/'config.json');c.update(smoke=True,device='cpu',n_layers=1,use_static=False);c['gate'].update(steps=1,batch_size=4,retention_snapshot_cap=4,kl_timestamps=1)
train=np.array([(s,0,(s+1)%8,t) for t in range(1,6) for s in range(8)],dtype=np.int64);D=train[(train[:,3]==4)&(train[:,0]<2)];R=retained(train,D)
data=dict(train=train,valid=train[:2].copy(),test=train[-2:].copy(),num_nodes=8,num_rels=1,static=np.empty((0,3),dtype=np.int64));e=Engine(c,data);e.new_model(0);initial={k:v.detach().clone() for k,v in e.model.state_dict().items()};before=state_hash(e.model)
cfg=dict(c['gate'],lambda_KL=5,w_hi=2,history_rows=tuples(R),truth=filters(data),bounds=(np.full(2*len(D),2),np.full(2*len(D),4)))
v=Method('full',cfg).run(e,initial,R,D,dict(lr=.001,z=.35,tau=.8),0,lambda *_:None);rank=rank_facts(e,D,History(R,1),data)
assert before!=state_hash(e.model);assert not(set(tuples(D))&set(History(R,1).rows));assert all(x>=1 for side in ('rhs','lhs') for x in rank['filtered'][side]);assert v['updated_parameters']==['dynamic_emb','emb_rel']
import sys
sys.path.append(str(ROOT.parent))
from method import fit,bounds
from predictors import structural
from decisions import categories
rows=[dict(q=(i,0,i+40,1),direction='rhs',n_R=(0,2,8)[i%3],features=dict(bias=1.,log_nR=np.log1p(i%3),rep_near=.2,log_dR=.3,pair_near=.1),mu=np.log(2+i%4),sd=.2,fixed_label=i%4==0,ranks=[2,3],entity_count=100) for i in range(30)]
rows=structural(rows,tuples(R));ch=categories(dict(local_method='combination',global_parameters=dict(structural=True,quantiles=[.3,.7],w_hi=2)));bundle=fit(rows,ch);target,pred=bounds(bundle,rows,100,dict(z=.35,tau=.8));assert len(target[0])==30
from final_worker import config_for
outer=read(ROOT.parent/'config.json')
for ds in ('icews14s','icews18','yago'):
 cc=config_for(outer,ds);assert all(k in cc for k in ('n_layers','use_static','time_unit','raw_time_stride'))
print('PASS: native RE-GCN CPU update, B-history ranks, M2/M3 fit and all dataset recipes')
