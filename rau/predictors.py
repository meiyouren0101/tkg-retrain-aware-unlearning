"""Predeclared M2 structure, M3 conditional quantiles and M4 LODO transforms."""
from collections import defaultdict,Counter
import copy,math,pickle
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits

def structural(rows,R):
 edges=set(q[:3] for q in R);adj=defaultdict(Counter);rel=Counter();sr=defaultdict(set)
 for s,r,o in edges:
  adj[s][o]+=1
  if s!=o:adj[o][s]+=1
  rel[r]+=1;sr[s,r].add(o)
 result=copy.deepcopy(rows)
 for row in result:
  s,r,o,t=row['q'];a=adj[s];b=adj[o];common=(a.keys()&b.keys())-{s,o}
  row['features'].update(static_log_degree_s=math.log1p(sum(a.values())),static_log_degree_o=math.log1p(sum(b.values())),
   static_relation_frequency=rel[r],static_distinct_o_sr=len(sr[s,r]),static_log_twohop=math.log1p(sum(a[x]*b[x] for x in common)),static_direct=float(o in a))
 return result

def time_cdf(data):
 ts=sorted({data['days'][q[3]] for q in data['train'] if abs(data['days'][q[3]])<10**8});counts=Counter()
 for i,t in enumerate(ts):counts.update(t-u for u in ts[:i])
 if not counts:return dict(distances=[0.],cdf=[1.])
 keys=sorted(counts);total=sum(counts.values());return dict(distances=keys,cdf=(np.cumsum([counts[k] for k in keys])/total).tolist())

def relative_rows(rows,cdf,targets=True):
 result=copy.deepcopy(rows)
 for row in result:
  f=row['features']
  for key in ('rep_near','pair_near','log_dR'):
   value=f[key]
   if key!='log_dR' and value==0:continue
   distance=math.expm1(value) if key=='log_dR' else 1/value-1
   ix=np.searchsorted(cdf['distances'],distance,side='right')-1
   percentile=0. if ix<0 else cdf['cdf'][ix]
   f[key]=percentile
  if targets and 'mu' in row:row['mu']-=math.log(row['entity_count'])
 return result

def fit(rows,mode,quantiles=None):
 import gate
 rows=copy.deepcopy(rows);scaler=None
 if mode=='M4':
  keys=list(rows[0]['features']);X=np.array([[r['features'][k] for k in keys] for r in rows]);mean=X.mean(0);sd=X.std(0);sd[sd==0]=1
  if 'bias' in keys:mean[keys.index('bias')]=0;sd[keys.index('bias')]=1
  scaler=dict(keys=keys,mean=mean.tolist(),scale=sd.tolist())
  for r in rows:
   for k,m,s in zip(keys,mean,sd):r['features'][k]=(r['features'][k]-m)/s
  # Group shared ICEWS14 facts together across backbones; distinguish datasets.
  groups={}
  for r in rows:
   key=(r['dataset_name'],*r['q'][:3]);i=groups.setdefault(key,len(groups));r['q']=(i,0,0,r['q'][3])
 g=gate.fit(rows,random_state=0);bundle=dict(mode=mode,gate=g,scaler=scaler)
 if mode=='M3':
  X=np.clip(np.array([[r['features'][k] for k in g['keys']] for r in rows]),g['clip_min'],g['clip_max']);y=np.array([r['mu'] for r in rows]);regs=[]
  for q in quantiles:
   with threadpool_limits(limits=4):regs.append(HistGradientBoostingRegressor(loss='quantile',quantile=q,max_iter=200,learning_rate=.05,max_leaf_nodes=15,early_stopping=False,random_state=0).fit(X,y))
  bundle.update(quantiles=quantiles,quantile_models=regs)
 return bundle

def predict(bundle,rows,N,cdf=None):
 import gate
 mode=bundle['mode'];rows=relative_rows(rows,cdf,targets=False) if mode=='M4' else copy.deepcopy(rows)
 sc=bundle.get('scaler')
 if sc:
  for r in rows:
   for k,m,s in zip(sc['keys'],sc['mean'],sc['scale']):r['features'][k]=(r['features'][k]-m)/s
 g=bundle['gate'];mu,sd,p=gate.predict(g,rows)
 if mode=='M3':
  X=np.clip(np.array([[r['features'][k] for k in g['keys']] for r in rows]),g['clip_min'],g['clip_max'])
  with threadpool_limits(limits=4):a,b=[m.predict(X) for m in bundle['quantile_models']]
  lower=np.minimum(a,b);upper=np.maximum(a,b);mu=(lower+upper)/2
 else:
  if mode=='M4':mu=mu+math.log(N)
  lower=mu-.35*sd;upper=mu+.35*sd
 fixed=p>=.8;lower[fixed]=0.;upper[fixed]=0.
 lo=np.maximum(1,np.ceil(np.exp(np.clip(lower,-700,40)))).astype(np.int64)
 hi=np.maximum(lo,np.floor(np.exp(np.clip(upper,-700,40))).astype(np.int64))
 return dict(mu=mu,sd=sd,probability=p,log_lo=lower,log_hi=upper,lo=lo,hi=hi)

def quality(rows,pred):
 from diagnostics import corr
 out=[]
 for name,fn in [('all',lambda n:True),('0',lambda n:n==0),('1-5',lambda n:1<=n<=5),('>=6',lambda n:n>=6),('6-20',lambda n:6<=n<=20),('>20',lambda n:n>20)]:
  ids=np.array([i for i,r in enumerate(rows) if fn(r['n_R'])],dtype=np.int64);mu=np.array([r['mu'] for r in rows])
  out.append(dict(n_R_group=name,n_queries=len(ids),spearman=corr(pred['mu'][ids],mu[ids]) if len(ids) else None,
   interval_coverage=float(np.mean((pred['log_lo'][ids]<=mu[ids])&(mu[ids]<=pred['log_hi'][ids]))) if len(ids) else None,
   retrain_rank_coverage=float(np.mean([np.mean((np.log(rows[i]['ranks'])>=pred['log_lo'][i])&(np.log(rows[i]['ranks'])<=pred['log_hi'][i])) for i in ids])) if len(ids) else None))
 return out
