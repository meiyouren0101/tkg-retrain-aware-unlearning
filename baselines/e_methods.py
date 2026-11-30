"""Reuse native baselines and byte-identical Final without changing losses."""
import importlib.util
from common import ROOT,seed_all
from e_grids import canonical
def final_pool_error(x,days):
 from legacy_method import pools
 try:pools(x['R'],x['D'],days)
 except ValueError as exc:
  if str(exc)=='Cannot satisfy exact half local / same-(s,r)-other-time sampling':return str(exc)
  raise
 return None

def update(ctx,m,x,candidate,config,cache=None):
 seed_all(ctx.s.get('seed',0));candidate=canonical(candidate)
 if m=='SSD':
  from model_agnostic_v2 import ssd
  return ssd(ctx.b['bridge'].adapter(ctx.model),x['D'],x['R'],dict(candidate,fisher_batch_size=config.get('methods',{}).get('SSD',{}).get('fisher_batch_size',8),_fisher_cache=cache if cache is not None else {}))
 if m=='SCRUB':
  from scrub_reference import scrub
  return scrub(ctx.model,x['D'],x['R'],dict(candidate,lr=candidate['learning_rate'],batch_size=1000,gamma=candidate.get('gamma',1.)))
 path=ROOT/'recipes'/ctx.ds/'generic.py';spec=importlib.util.spec_from_file_location('native_generic',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
 cfg=dict(candidate,seed=ctx.s.get('seed',0),method=m,batch_size=config.get('batch_size',1000),objective='ce_only',optimizer_policy='fresh_adagrad')
 module.unlearn(ctx.model,x['D'],x['R'],cfg)
 return dict(steps_run=candidate['steps'],fresh_Adagrad=True,objective=cfg['objective'])
