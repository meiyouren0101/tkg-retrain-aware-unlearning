"""Data-only gates. Feature formulas copied verbatim from the CPU reference."""
from collections import defaultdict
import math
import statistics
import numpy as np

# Import only the reference's definitions, never its hard-coded experiment I/O.
from pathlib import Path
_source = (Path(__file__).parent/'gate_feasibility_reference.py').read_text(encoding='utf-8')
_ns = dict(defaultdict=defaultdict, math=math)
exec(_source[_source.index('def index('):_source.index('def load_rows(')], _ns)
index, features = _ns['index'], _ns['features']

TIME_KEYS = {'log_qnear','log_nR','has_rep','rep_near','pair_near','log_dR'}
DISTANCE_KEYS = {'rep_near','pair_near','log_dR'}

def group(n):
    return '0' if n == 0 else '1-5' if n <= 5 else '>=6'

def diagnostic_group(n):
    return '0' if n == 0 else '1-5' if n <= 5 else '6-20' if n <= 20 else '>20'

def matrix(rows, kind, keys=None):
    if keys is None:
        keys = [k for k in rows[0]['features'] if
                not (kind == 'static' and k in TIME_KEYS) and
                not (kind == 'no_delta' and k in DISTANCE_KEYS)]
    return np.asarray([[r['features'][k] for k in keys] for r in rows], dtype=np.float64), keys

def fit(rows, kind='full'):
    X, keys = matrix(rows,kind)
    low, high = X.min(axis=0), X.max(axis=0)
    X = np.clip(X,low,high)
    y = np.asarray([r['mu'] for r in rows])
    penalty = np.eye(len(keys)); penalty[keys.index('bias'),keys.index('bias')] = 0
    w = np.linalg.solve(X.T@X + penalty, X.T@y)
    residual = y-X@w
    # Reference uses population residual SD, not the phase1 evaluation SD.
    sigma = {g:float(np.std([e for e,r in zip(residual,rows) if group(r['n_R'])==g],ddof=0))
             for g in ('0','1-5','>=6')}
    if not all(np.isfinite(v) for v in sigma.values()):
        raise ValueError('Calibration must supply all three residual groups')
    return dict(kind=kind,keys=keys,weights=w.tolist(),clip_min=low.tolist(),clip_max=high.tolist(),
                sigma=sigma,ridge_lambda=1.0,penalize_bias=False,residual_ddof=0,
                uniform_mu=float(statistics.median(X@w)),uniform_sigma=float(np.std(residual,ddof=0)),
                calibration_queries=len(rows))

def predict(gate, rows, kind=None):
    kind = kind or gate['kind']
    if kind == 'oracle':
        return np.array([r['mu'] for r in rows]), np.array([r['sd'] for r in rows])
    if kind == 'uniform':
        return np.full(len(rows),gate['uniform_mu']), np.full(len(rows),gate['uniform_sigma'])
    X,_ = matrix(rows,kind,gate['keys'])
    X = np.clip(X,gate['clip_min'],gate['clip_max'])
    return X@np.array(gate['weights']), np.array([gate['sigma'][group(r['n_R'])] for r in rows])

def intervals(mu,sigma,z):
    # Bounds are stored before candidate-universe clipping; avoid exp overflow.
    lo = np.maximum(1,np.ceil(np.exp(np.clip(mu-z*sigma,-700,40)))).astype(np.int64)
    hi = np.maximum(lo,np.floor(np.exp(np.clip(mu+z*sigma,-700,40))).astype(np.int64))
    return lo,hi

def spearman(a,b):
    def rank(x):
        order=np.argsort(x,kind='stable'); out=np.empty(len(x),float); i=0
        while i<len(x):
            j=i+1
            while j<len(x) and x[order[i]]==x[order[j]]:j+=1
            out[order[i:j]]=(i+j-1)/2; i=j
        return out
    if len(a)<2 or np.std(a)==0 or np.std(b)==0:return None
    return float(np.corrcoef(rank(np.array(a)),rank(np.array(b)))[0,1])

def diagnose(gate,rows,z=.75,kind=None):
    mu,sd=predict(gate,rows,kind); lo,hi=intervals(mu,sd,z)
    # Diagnostic only: fraction of reference ranks inside the predicted band.
    result={}
    for g in ('all','0','1-5','6-20','>20'):
        ids=[i for i,r in enumerate(rows) if g=='all' or diagnostic_group(r['n_R'])==g]
        result[g]=dict(n=len(ids),spearman=spearman(mu[ids],[rows[i]['mu'] for i in ids]) if ids else None,
            reference_rank_coverage=float(np.mean([np.mean((np.array(rows[i]['ranks'])>=lo[i]) &
                (np.array(rows[i]['ranks'])<=hi[i])) for i in ids])) if ids else None)
    return result
