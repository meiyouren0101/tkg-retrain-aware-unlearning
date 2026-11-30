"""V1 features plus undirected multigraph paths, clipped calibration-only gates."""
from collections import defaultdict,Counter
import math
import pickle
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
import sklearn
from sklearn.base import clone
from threadpoolctl import threadpool_limits
import legacy_gate as v1
from common import emit

group=v1.group
def spearman(a,b):
    if len(a)<2 or len(set(np.asarray(a).tolist()))<2 or len(set(np.asarray(b).tolist()))<2:return None
    return v1.spearman(a,b)

def index(retained):
    I=v1.index(retained);adj=defaultdict(Counter)
    for s,r,o,t in retained:
        adj[int(s)][int(o)]+=1
        if s!=o:adj[int(o)][int(s)]+=1
    I['adj']=adj;return I

def features(q,direction,I):
    f=v1.features(q,direction,I);s,r,o,t=q
    a,b=I['adj'].get(s,{}),I['adj'].get(o,{})
    common=(a.keys() & b.keys())-{s,o}
    f['log_twohop']=math.log1p(sum(int(a[x])*int(b[x]) for x in common))
    f['log_common_neighbors']=math.log1p(len(common))
    return f

def gate_rows(D,R,days,refs):
    ordered=sorted(days)
    if any(days[b]-days[a]!=b-a for a,b in zip(ordered,ordered[1:])):raise ValueError('Time IDs must be daily')
    I=index(R);rows=[]
    for side in ('rhs','lhs'):
        for q in D:
            ranks=[int(x) for x in refs[q,side]];lr=np.log(ranks)
            mu=float(np.mean(lr));sd=float(np.std(lr,ddof=1))
            rows.append(dict(q=q,direction=side,n_R=len(I['sro'][q[:3]]),features=features(q,side,I),
                             ranks=ranks,mu=mu,sd=sd,fixed_label=bool(mu-2*sd<=0)))
    return rows

def grouped_folds(rows,n_splits=5,seed=0):
    """Shuffle sorted unique (s,r,o) groups, then assign groups round-robin.

    Direction, timestamp and calibration-set origin never enter the group key.
    This definition is independent of sklearn's GroupKFold version.
    """
    triples=[tuple(int(v) for v in r['q'][:3]) for r in rows]
    unique=sorted(set(triples))
    if len(unique)<n_splits:raise ValueError('Five-fold cross-fitting requires at least five unique triples')
    order=np.random.default_rng(int(seed)).permutation(len(unique))
    assignment={unique[int(i)]:int(j%n_splits) for j,i in enumerate(order)}
    return np.asarray([assignment[t] for t in triples],dtype=np.int64)

def fit(rows,random_state=0):
    keys=list(rows[0]['features']);X=np.asarray([[r['features'][k] for k in keys] for r in rows],dtype=np.float64)
    low,high=X.min(0),X.max(0);X=np.clip(X,low,high);y=np.asarray([r['mu'] for r in rows]);labels=np.array([r['fixed_label'] for r in rows],dtype=np.int64)
    # No standardization, matching v1. Constant bias is omitted for classifier,
    # whose unpenalized intercept is fitted explicitly (C=1, L2, lbfgs).
    clf_ids=[i for i,k in enumerate(keys) if k!='bias']
    with threadpool_limits(limits=4):
        reg=HistGradientBoostingRegressor(random_state=int(random_state),max_iter=200,learning_rate=.05,max_leaf_nodes=15,early_stopping=False).fit(X,y)
        classifier=LogisticRegression(C=1.,solver='lbfgs',max_iter=2000,random_state=int(random_state)).fit(X[:,clf_ids],labels) if len(set(labels.tolist()))==2 else None
        mu=reg.predict(X)
    penalty=np.eye(len(keys));penalty[keys.index('bias'),keys.index('bias')]=0
    ridge=np.linalg.solve(X.T@X+penalty,X.T@y)
    sigma_in_sample={kind:{g:(float(np.std((y-pred)[[group(r['n_R'])==g for r in rows]],ddof=0)) if any(group(r['n_R'])==g for r in rows) else None) for g in ('0','1-5','>=6')}
           for kind,pred in (('hgb',mu),('ridge',X@ridge))}
    folds=grouped_folds(rows,n_splits=5,seed=0)
    oof={kind:np.empty(len(rows),dtype=np.float64) for kind in ('hgb','ridge')}
    oof_probability=np.empty(len(rows),dtype=np.float64);ranges=[]
    for fold in range(5):
        train=folds!=fold;held=folds==fold
        # Compute clipping ranges solely from this fold's training rows.
        fold_low,fold_high=X[train].min(0),X[train].max(0)
        xt=np.clip(X[train],fold_low,fold_high);xh=np.clip(X[held],fold_low,fold_high)
        with threadpool_limits(limits=4):
            fold_reg=clone(reg).fit(xt,y[train]);oof['hgb'][held]=fold_reg.predict(xh)
            fold_clf=LogisticRegression(C=1.,solver='lbfgs',max_iter=2000,random_state=int(random_state)).fit(xt[:,clf_ids],labels[train]) if len(set(labels[train].tolist()))==2 else None
            oof_probability[held]=fold_clf.predict_proba(xh[:,clf_ids])[:,1] if fold_clf is not None else float(labels[train][0])
        fold_ridge=np.linalg.solve(xt.T@xt+penalty,xt.T@y[train]);oof['ridge'][held]=xh@fold_ridge
        ranges.append(dict(fold=int(fold),training_rows=int(train.sum()),held_out_rows=int(held.sum()),clip_min=fold_low.tolist(),clip_max=fold_high.tolist()))
    sigma={kind:{g:(float(np.std((y-pred)[[group(r['n_R'])==g for r in rows]],ddof=0)) if any(group(r['n_R'])==g for r in rows) else None) for g in ('0','1-5','>=6')}
           for kind,pred in oof.items()}
    if not all(v is None or np.isfinite(v) for d in sigma.values() for v in d.values()):raise ValueError('Nonfinite populated residual group')
    return dict(keys=keys,clip_min=low.tolist(),clip_max=high.tolist(),regressor=reg,classifier=classifier,
                classifier_ids=clf_ids,constant_class=int(labels[0]) if classifier is None else None,
                ridge=ridge.tolist(),sigma=sigma,sigma_source='five_fold_grouped_cross_fit_residuals',sigma_in_sample=sigma_in_sample,
                cross_fit=dict(n_splits=5,seed=0,group_key=['s','r','o'],fold_ids=folds.tolist(),training_ranges=ranges,
                               predictions={k:v.tolist() for k,v in oof.items()},fixed_probability=oof_probability.tolist()),
                sklearn_version=sklearn.__version__,random_state=int(random_state))

def predict(gate,rows,kind='hgb'):
    X=np.clip(np.asarray([[r['features'][k] for k in gate['keys']] for r in rows],dtype=np.float64),gate['clip_min'],gate['clip_max'])
    with threadpool_limits(limits=4):
        mu=gate['regressor'].predict(X) if kind=='hgb' else X@np.asarray(gate['ridge'])
        p=gate['classifier'].predict_proba(X[:,gate['classifier_ids']])[:,1] if gate['classifier'] is not None else np.full(len(rows),gate['constant_class'],dtype=float)
    values=[gate['sigma'][kind][group(r['n_R'])] for r in rows]
    if any(v is None for v in values):raise ValueError('No calibration supply for requested n_R group')
    sd=np.array(values,dtype=float)
    return mu,sd,p

def intervals(mu,sd,p,z,tau=None):
    lo,hi=v1.intervals(np.asarray(mu),np.asarray(sd),float(z))
    if tau is not None:
        fixed=np.asarray(p)>=float(tau);lo[fixed]=1;hi[fixed]=1
    return lo.astype(np.int64),hi.astype(np.int64)

def _diagnostic_results(rows,predictions,probability):
    labels=np.array([r['fixed_label'] for r in rows]);out={}
    for kind,mu in predictions.items():
        p=probability;by={}
        for name in ('all','0','1-5','>=6','6-20','>20'):
            ids=np.array([i for i,r in enumerate(rows) if name=='all' or (name=='>=6' and r['n_R']>=6) or v1.diagnostic_group(r['n_R'])==name],dtype=np.int64)
            y=labels[ids];branches={}
            for tau in (.5,.6,.7,.8):
                selected=p[ids]>=tau;tp=int(np.sum(selected & y));fp=int(np.sum(selected & ~y));neg=int(np.sum(~y));pos=int(np.sum(y));n_selected=int(np.sum(selected))
                branches[str(tau)]=dict(selected=n_selected,tp=tp,fp=fp,positive=pos,negative=neg,
                    precision=tp/n_selected if n_selected else None,recall=tp/pos if pos else None,
                    false_positive_rate=fp/neg if neg else None,false_discovery_rate=fp/n_selected if n_selected else None)
            by[name]=dict(n=len(ids),spearman=spearman(mu[ids],[rows[i]['mu'] for i in ids]) if len(ids) else None,branch=branches)
        out[kind]=by
    return out

def diagnostics(gate,rows):
    predictions={}
    for kind in ('hgb','ridge'):
        mu,sd,p=predict(gate,rows,kind);predictions[kind]=mu
    within=_diagnostic_results(rows,predictions,p)
    cross=gate['cross_fit']
    oof=_diagnostic_results(rows,{k:np.asarray(v) for k,v in cross['predictions'].items()},np.asarray(cross['fixed_probability']))
    return dict(scope='calibration_in_sample_diagnostic_only',results_scope='in_sample',
                label='mean(log(rank))-2*sample_SD(log(rank)) <= 0',results=within,sigma_in_sample=gate['sigma_in_sample'],
                cross_fit=dict(scope='out_of_fold_grouped_by_sro',n_splits=5,seed=0,group_key=['s','r','o'],
                               results=oof,sigma=gate['sigma'],residual_ddof=0,training_ranges=cross['training_ranges']))

def save(gate,out,rows):
    out.mkdir(parents=True,exist_ok=True)
    (out/'gate.pkl').write_bytes(pickle.dumps(gate,protocol=4))
    meta={k:v for k,v in gate.items() if k not in ('regressor','classifier')}
    meta.update(hgb=dict(max_iter=200,learning_rate=.05,max_leaf_nodes=15,early_stopping=False),classifier=dict(C=1,solver='lbfgs',max_iter=2000,fit_intercept=True),residual_ddof=0,ridge_lambda=1)
    emit(out/'gate_parameters.json',meta);emit(out/'calibration_diagnostics.json',diagnostics(gate,rows))

def load(path):
    gate=pickle.loads(path.read_bytes())
    if gate['sklearn_version']!=sklearn.__version__:raise ValueError('Refit gate with current existing sklearn environment')
    return gate
