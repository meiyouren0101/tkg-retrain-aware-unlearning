"""One copied model backend per worker process; no external code imports."""
import importlib,sys
from common import ROOT
_bound=None
def bind(key):
 global _bound
 kind='teast' if key=='teast' else 'tnt'
 if _bound is not None:
  if _bound['kind']!=kind:raise RuntimeError('Different backend requires a fresh worker process')
  return _bound
 folder=ROOT/'backends'/kind;sys.path.insert(0,str(folder))
 bridge=importlib.import_module('model_bridge');ev=importlib.import_module('evaluation');deletions=importlib.import_module('deletions')
 _bound=dict(kind=kind,bridge=bridge,evaluation=ev,deletions=deletions);return _bound
