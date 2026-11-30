"""Final global components with V4 objective; all model updates remain in RAM."""
import copy,pickle,math,time
from pathlib import Path
import numpy as np
import torch
from common import read,emit,seed_all,digest
from predictors import structural,time_cdf,relative_rows,fit as screen_fit
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits
DROP={'no_time_dist':('log_qnear','rep_near','pair_near','log_dR'),'no_temporal':('log_qnear','log_nR','has_rep','rep_near','pair_near','log_dR')}
def effective(choice,variant):
 v=copy.deepcopy(choice)
 for m in ('M1','M2','M3'):
  if variant=='drop_'+m:v['components']=[x for x in v['components'] if x!=m]
 v['scope']=v.get('scope') if 'M1' in v['components'] else None;v['structural']='M2' in v['components'];v['quantiles']=v.get('quantiles') if 'M3' in v['components'] else None
 if variant in ('ridge','no_gate'):v['quantiles']=None
 return v
def strip(rows,variant):
 rows=copy.deepcopy(rows)
 for r in rows:
  for k in DROP.get(variant,()):r['features'].pop(k,None)
 return rows
def fit(rows,choice,variant='full',relative=False,cdf=None):
 import gate
 ch=effective(choice,variant);rows=strip(rows,variant)
 if relative:rows=relative_rows(rows,cdf) if cdf is not None else copy.deepcopy(rows)
 mode='M4' if relative else 'M3' if ch['quantiles'] else 'M2' if ch['structural'] else 'V4'
 b=screen_fit(rows,mode,ch['quantiles'])
 if relative and ch['quantiles']:
  g=b['gate'];sc=b['scaler'];X=np.array([[r['features'][k] for k in sc['keys']] for r in rows]);X=(X-np.array(sc['mean']))/np.array(sc['scale']);X=np.clip(X,g['clip_min'],g['clip_max']);y=np.array([r['mu'] for r in rows]);models=[]
  for q in ch['quantiles']:
   with threadpool_limits(limits=4):models.append(HistGradientBoostingRegressor(loss='quantile',quantile=q,max_iter=200,learning_rate=.05,max_leaf_nodes=15,early_stopping=False,random_state=0).fit(X,y))
  b.update(quantile_models=models,quantiles=ch['quantiles'])
 b.update(variant=variant,choice=ch,relative=relative,constant=dict(mu=float(np.mean([r['mu'] for r in rows])),sd=float(np.std([r['mu'] for r in rows],ddof=0))))
 return b
def bounds(bundle,rows,N,cfg,cdf=None,oracle=False):
 import gate
 if oracle:
  mu=np.array([r['mu'] for r in rows]);sd=np.array([r['sd'] for r in rows]);p=np.zeros(len(rows));a=mu-cfg['z']*sd;b=mu+cfg['z']*sd
 else:
  rows=strip(rows,bundle.get('variant','full'));rows=relative_rows(rows,cdf,targets=False) if bundle.get('relative') else rows
  sc=bundle.get('scaler')
  if sc:
   rows=copy.deepcopy(rows)
   for r in rows:
    for k,m,s in zip(sc['keys'],sc['mean'],sc['scale']):r['features'][k]=(r['features'][k]-m)/s
  variant=bundle.get('variant','full');g=bundle['gate'];mu,sd,p=gate.predict(g,rows,'ridge' if variant=='ridge' else 'hgb')
  if variant=='no_gate':mu=np.full(len(rows),bundle['constant']['mu']);sd=np.full(len(rows),bundle['constant']['sd']);p=np.zeros(len(rows))
  if bundle.get('quantile_models') and variant not in ('ridge','no_gate'):
   X=np.clip(np.array([[r['features'][k] for k in g['keys']] for r in rows]),g['clip_min'],g['clip_max'])
   with threadpool_limits(limits=4):lower,upper=[m.predict(X) for m in bundle['quantile_models']]
   a=np.minimum(lower,upper);b=np.maximum(lower,upper);mu=(a+b)/2
  else:a=mu-cfg['z']*sd;b=mu+cfg['z']*sd
  if bundle.get('relative'):shift=math.log(N);mu=mu+shift;a=a+shift;b=b+shift
  if variant not in ('no_fixed','no_gate'):
   fixed=p>=cfg['tau'];a[fixed]=0.;b[fixed]=0.
 lo=np.maximum(1,np.ceil(np.exp(np.clip(a,-700,40)))).astype(np.int64);hi=np.maximum(lo,np.floor(np.exp(np.clip(b,-700,40))).astype(np.int64))
 return (lo,hi),dict(mu=mu,sd=sd,p=p,log_lo=a,log_hi=b)
def prepare(ctx,x,bundle,choice,cfg,variant='full',oracle=False):
 from features import query_rows
 ch=effective(choice,variant);rows=query_rows(x['D'],x['R'],ctx.data['days'],x['refs'])
 if ch['structural']:rows=structural(rows,x['R'])
 target,pred=bounds(bundle,rows,ctx.data['num_nodes'],cfg,ctx.cdf,oracle or variant=='oracle')
 return rows,target,pred
def apply(ctx,x,bundle,choice,cfg,bridge,variant='full',oracle=False,prepared=None):
 from gate_method import unlearn
 from local_update import install
 ch=effective(choice,variant);rows,target,pred=prepared if prepared is not None else prepare(ctx,x,bundle,choice,cfg,variant,oracle);hooks=[];allowed=None
 if ch['scope']:hooks,allowed=install(ctx.model,x['D'],x['R'],ch['scope'],ctx.b['kind'])
 try:
  config=dict(cfg)
  if variant=='no_retain':config.update(lambda_R=0.,lambda_KL=0.)
  config['w_hi']=ch.get('w_hi',1) if ch.get('quantiles') else 1.
  start=time.perf_counter();_,info=unlearn(ctx.model,x['D'],x['R'],ctx.data['days'],ctx.data['filters'],target,config)
  if next(ctx.model.parameters()).is_cuda:torch.cuda.synchronize()
  return dict(info,allowed_rows=allowed,variant=variant,components=ch['components'],w_hi=config['w_hi']),dict(wall_seconds=time.perf_counter()-start),rows,target,pred
 finally:
  for h in hooks:h.remove()
