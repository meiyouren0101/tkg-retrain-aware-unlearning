"""Use the copied gate definitions with phase2a filtered reference ranks."""
import ast,pickle,types
import numpy as np
import gate,legacy_gate
from common import emit
from data import retained,tuples

def rows_for(reader,c,data,name,version):
    D,_=reader.prepared(name);R=tuples(retained(data['train'],D));refs=reader.refs(c,name)
    mapping={(q,side):[r['filtered'][side][i] for r in refs] for side in ('rhs','lhs') for i,q in enumerate(tuples(D))}
    rows=gate.gate_rows(tuples(D),R,{int(t):int(t) for t in data['train'][:,3]},mapping)
    if version=='v1':
        I=legacy_gate.index(R)
        for r in rows:r['features']=legacy_gate.features(r['q'],r['direction'],I)
    return rows
def fit_rows(rows,version,smoke=False):
    mod=gate if version=='v2' else legacy_gate
    present=tuple(g for g in ('0','1-5','>=6') if any(gate.group(r['n_R'])==g for r in rows))
    if smoke and len(present)<3:
        # The unchanged 8-day mini split has no >=6 calibration group. Fit only
        # observed groups, never manufacture references; production uses exact fit.
        import inspect
        tree=ast.parse(inspect.getsource(mod.fit))
        class Groups(ast.NodeTransformer):
            def visit_Tuple(self,node):
                if all(isinstance(x,ast.Constant) for x in node.elts) and tuple(x.value for x in node.elts)==('0','1-5','>=6'):
                    return ast.copy_location(ast.Tuple(elts=[ast.Constant(g) for g in present],ctx=ast.Load()),node)
                return self.generic_visit(node)
        tree=ast.fix_missing_locations(Groups().visit(tree));ns=dict(mod.__dict__);exec(compile(tree,'<smoke observed calibration groups>','exec'),ns)
        fitted=ns['fit'](rows);fitted['smoke_observed_groups_only']=list(present)
        y=np.asarray([r['mu'] for r in rows])
        if version=='v2':
            for kind in ('hgb','ridge'):
                pooled=float(np.std(y-np.asarray(fitted['cross_fit']['predictions'][kind]),ddof=0))
                for g in ('0','1-5','>=6'):
                    if g not in fitted['sigma'][kind]:fitted['sigma'][kind][g]=pooled
        else:
            pooled=fitted['uniform_sigma']
            for g in ('0','1-5','>=6'):
                if g not in fitted['sigma']:fitted['sigma'][g]=pooled
        fitted['smoke_missing_group_sigma']='pooled genuine calibration residuals; smoke only'
        return fitted
    return mod.fit(rows)
def fit_calibration(reader,c,data,out):
    rows=sum([rows_for(reader,c,data,n,c['gate_version']) for n in ('calib_event','calib_pattern')],[])
    fitted=fit_rows(rows,c['gate_version'],c.get('smoke',False))
    (out/'gate.pkl').write_bytes(pickle.dumps(fitted,protocol=4))
    emit(out/'calibration.json',dict(version=c['gate_version'],n_queries=len(rows),feature_names=fitted['keys'],
        nonconstant_features=len(fitted['keys'])-1,clip_min=fitted['clip_min'],clip_max=fitted['clip_max'],
        sigma=fitted['sigma'],sigma_source=fitted.get('sigma_source','in_sample_residuals'),
        reference_sets=['calib_event','calib_pattern'],reference_seed_base=c['retrain_seed_base'],
        smoke_observed_groups_only=fitted.get('smoke_observed_groups_only')))
    return dict(status='OK',calibration_queries=len(rows))
def bounds(fitted,rows,version,variant,candidate):
    if variant=='oracle':
        mu=np.array([r['mu'] for r in rows]);sd=np.array([r['sd'] for r in rows]);prob=np.array([float(r['fixed_label']) for r in rows])
    elif version=='v2':mu,sd,prob=gate.predict(fitted,rows,'ridge' if variant=='ridge' else 'hgb')
    else:
        mu,sd=legacy_gate.predict(fitted,rows);prob=np.zeros(len(rows))
    if version=='v1':return legacy_gate.intervals(mu,sd,candidate['z'])
    return gate.intervals(mu,sd,prob,candidate['z'],None if variant=='no_fixed' else candidate['tau'])
