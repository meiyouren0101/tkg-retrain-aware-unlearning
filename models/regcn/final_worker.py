"""RE-GCN boundary worker: native YAGO-2b objective, portable M2/M3 predictor."""
import sys,os,argparse,json,time,pickle,hashlib,csv
from pathlib import Path
import numpy as np,torch
from common import ROOT,read,emit,digest,state_hash,cleanup,seed_all,dict_table
from transactions import Store
sys.path.append(str(ROOT.parent))
import audit
from decisions import Blocked,choose
from source import Reader as OriginalReader,FORMAL
from data import tuples,retained,History,filters,load_data
from gate_bridge import rows_for,fit_rows
from evaluation import rank_facts,metrics,compare,write_evaluation,mean
from methods import Method
from regcn import Engine
def outer_artifact(run,s,key,name):return Store(Path(run)/'stages'/s/'configs').artifact(key,name)
def final_choice(run):return read(outer_artifact(run,'B_source','B_source','method.json'))['choice']
def config_for(outer,ds):
 c=read(ROOT.parent/'protocols'/('regcn_'+ds+'.json'));base=read(ROOT/'config.json')
 if ds=='icews14s':c.update(n_layers=2,use_static=True,time_unit='day',raw_time_stride=1)
 for key in ('gate','dev_shard_size','gate_version','only_methods'):c[key]=base[key]
 c['gate']=dict(base['gate']);c['source_results']=str((ROOT.parent/outer['regcn'][ds]['reference']).resolve()/'results');c['_data_folder']=str(Path(c['source_results']).parent/'vendor/regcn/data'/c['dataset']);c['device']=outer['runtime']['device'];c['smoke']=bool(outer.get('regcn_smoke',False));return c
class Reader(OriginalReader):
 def __init__(self,c,run):
  self.c=c;self.root=Path(c['source_results']);self.run=Path(run);self.records={};self.cache={};self.models=True;self.expected={}
 def path(self,rel):
  p=(self.root/rel).resolve()
  if not p.is_relative_to(self.root.parent):raise ValueError('Unsafe source path')
  if not p.is_file():raise FileNotFoundError('Missing RE-GCN runtime source: '+str(p))
  self.records[str(p)]=audit.track(p);return p
 def ids(self,name):
  rc=self.json('config.json');count=next(x['K'] for x in rc['sets'] if x['name']==name);start=rc.get('retrain_seed_base',100);return range(start,start+count)
 def refs(self,c,name):return [read(self.artifact(f'retrain_{name}_s{k}','train','ranks_R.json')) for k in self.ids(name)]
 def data(self):
  folder=Path(self.c['_data_folder'])
  for n in ('train.txt','valid.txt','test.txt','stat.txt'):
   p=folder/n;audit.track(p)
  if self.c['use_static']:audit.track(folder/'e-w-graph.txt')
  return load_data(self.c)
 def flush(self):
  for p in self.records:audit.track(p)
def plan_jobs(parent,c,ch,sourceplan):
 def add(id,kind,gpu=False,deps=(),items=None,**extra):return dict(id=id,kind=kind,group='G5',dataset=parent['dataset'],gpu=gpu,dependencies=list(deps),items=items or [],keys=[x['key'] for x in items] if items else [kind],family='regcn',**extra)
 id=parent['id'];ds=parent['dataset'];seed_ids=sorted({int(s['seed']) for s in sourceplan if s.get('id','').startswith('original_s') and 'seed' in s}) or list(c['original_seeds']);jobs=[]
 if ch['equals_V4'] and ds=='yago':
  for m in ('full','oracle','history_only'):
   for seed in seed_ids:jobs.append(add(id+f'_{m}_s{seed}','regcn_import',deps=[id],items=[dict(key=n,name=n) for n in FORMAL],method=m,seed=seed))
  jobs.append(add(id+'_diagnostics','regcn_diagnostics',deps=[x['id'] for x in jobs]));return jobs
 fit=id+'_fit';jobs.append(add(fit,'regcn_fit',deps=[id]));tunes=[];grid=[dict(lr=lr,z=z,tau=.8) for lr in c['gate']['lr'] for z in c['gate']['z']]
 for j in range(0,len(grid),c['dev_shard_size']):
  s=add(id+f'_dev_p{j//c["dev_shard_size"]}','regcn_tune',True,[fit],[dict(key=f'g{i:03d}',name='dev',candidate=v) for i,v in enumerate(grid) if j<=i<j+c['dev_shard_size']],seed=0,method='full');jobs.append(s);tunes.append(s['id'])
 sel=id+'_select';jobs.append(add(sel,'regcn_select',deps=tunes))
 for m in ('full','oracle','history_only'):
  for seed in seed_ids:jobs.append(add(id+f'_{m}_s{seed}','regcn_formal',True,[id] if m=='history_only' else [sel],[dict(key=n,name=n) for n in FORMAL],method=m,seed=seed))
 jobs.append(add(id+'_diagnostics','regcn_diagnostics',deps=[x['id'] for x in jobs]));return jobs
def run_stage(outer,s,run,attempt):
 start=time.monotonic();c=config_for(outer,s['dataset']);reader=Reader(c,run);st=Store(Path(run)/'stages'/s['id']/'configs');ch=final_choice(run);id='G5_'+s['dataset'];kind=s['kind'];data=None;engine=None
 if s['gpu']:emit(attempt/'initial_state.json',dict(sha256=hashlib.sha256(json.dumps(dict(stage=s,choice=ch,config=c),sort_keys=True).encode()).hexdigest()))
 if kind=='regcn_discover':
  def work(out,b):
   plan=reader.json('plan.json');reader.json('config.json');jobs=plan_jobs(s,c,ch,plan);emit(out/'manifest.json',dict(jobs=jobs,M1_applied=False,M1_reason='RE-GCN updates dynamic_emb and emb_rel only; TNT/TeAST row masks do not map to recurrent/history parameters'))
   for n in ('dev',*FORMAL):reader.prepared(n);reader.refs(c,n)
   return dict(status='OK',jobs=len(jobs))
  st.run('discover',work)
 elif kind=='regcn_diagnostics':
  from final_diagnostics import summarize
  st.run(kind,lambda out,b:summarize(outer,s,run,reader,out))
 elif kind=='regcn_fit':
  def work(out,b):
   data=reader.data();rows=sum((rows_for(reader,c,data,n,'v2') for n in ('calib_event','calib_pattern')),[])
   if 'M2' in ch['components']:
    from predictors import structural
    rows=[]
    for n in ('calib_event','calib_pattern'):
     D,_=reader.prepared(n);rows+=structural(rows_for(reader,c,data,n,'v2'),tuples(retained(data['train'],D)))
   from method import fit
   v=fit(rows,dict(ch,components=[x for x in ch['components'] if x!='M1'],scope=None));(out/'predictor.pkl').write_bytes(pickle.dumps(v));return dict(status='OK',M1_applied=False,calibration_only=True)
  st.run('regcn_fit',work)
 elif kind=='regcn_select':
  def work(out,b):
   records={}
   for q in read(Path(run)/'expanded_plan.json'):
    if q['kind']=='regcn_tune' and q['dataset']==s['dataset']:
     ss=Store(Path(run)/'stages'/q['id']/'configs')
     for key in q['keys']:
      rc=ss.receipt(key)
      if rc:records[int(key[1:])]=read(ss.folder/key/rc['attempt']/'result.json')
   options=[dict(lr=lr,z=z,tau=.8) for lr in c['gate']['lr'] for z in c['gate']['z']];good=[(v['gap_mean'],i) for i,v in records.items() if v.get('status')=='OK' and abs(v['test_raw_mrr_delta'])<=.01];best=min(good) if good else None;result=dict(status='OK',selected=options[best[1]] if best else None,guard='unchanged RE-GCN 2b abs(test raw MRR-original raw MRR)<=.01',records=records);emit(out/'selection.json',result);return result
  st.run('regcn_select',work)
 elif kind=='regcn_import':
  methods=(ROOT.parent/outer['regcn'][s['dataset']]['methods']).resolve()/'results'
  for item in s['items']:
   def work(out,b):
    p=audit.verify_receipt(methods,(f'formal_{s["method"]}_s{s["seed"]}',item['name']),'result.json');v=read(p)
    for name in ('facts.csv','ranks_C.json'):
     q=audit.verify_receipt(methods,(f'formal_{s["method"]}_s{s["seed"]}',item['name']),name);(out/name).write_bytes(q.read_bytes())
    return dict(v,reused=True,source_sha256=digest(p))
   st.run(item['key'],work)
 else:
  remaining=[item for item in s['items'] if not st.receipt(item['key'])]
  if remaining:
   data=reader.data();engine=Engine(c,data);engine.load(reader.model(s['seed']));initial={k:v.detach().cpu().clone() for k,v in engine.model.state_dict().items()};cache={}
   for item in remaining:
    def work(out,bridge):
     name=item['name'];candidate=item.get('candidate') if kind=='regcn_tune' else read(outer_artifact(run,id+'_select','regcn_select','selection.json'))['selected'] if s['method']!='history_only' else {}
     if candidate is None:return dict(status='SKIPPED_NO_FEASIBLE_DEV_CONFIGURATION',metrics=None)
     engine.model.load_state_dict(initial);D,ann=reader.prepared(name);R=retained(data['train'],D);observed=retained(np.concatenate((R,data['valid'],data['test'])),D);cfg=dict(c['gate'],lambda_KL=5,w_hi=ch.get('w_hi',1.) if 'M3' in ch['components'] else 1.,history_rows=tuples(observed),truth=filters(data));rows=rows_for(reader,c,data,name,'v2')
     if s['method']!='history_only':
      if 'predictor' not in cache:cache['predictor']=pickle.loads(outer_artifact(run,id+'_fit','regcn_fit','predictor.pkl').read_bytes())
      if 'M2' in ch['components']:
       from predictors import structural
       rows=structural(rows,tuples(R))
      from method import bounds
      cfg['bounds'],_=bounds(cache['predictor'],rows,data['num_nodes'],dict(z=candidate['z'],tau=.8),oracle=s['method']=='oracle')
     tic=time.perf_counter();detail=Method(s['method'],cfg).run(engine,initial,R,D,candidate,s['seed'],bridge)
     if engine.cuda:torch.cuda.synchronize()
     cost=dict(wall_seconds=time.perf_counter()-tic);hist=History(R,c['history_length']);cr=rank_facts(engine,D,hist,data);a,b=reader.ab(name,s['seed']);refs=reader.refs(c,name);rr=compare(D,ann,a,b,cr,refs,'C',1);write_evaluation(out,rr,next(x['type'] for x in c['sets'] if x['name']==name),s['method'],s['seed']);emit(out/'ranks_C.json',cr)
     test=metrics(rank_facts(engine,data['test'],History(observed,c['history_length']),data));original=reader.training(f'original_s{s["seed"]}');refmean=float(np.mean([reader.training(f'retrain_{name}_s{k}')['test']['raw']['mrr'] for k in reader.ids(name)]));noise=[]
     logs=np.log(np.array([r['filtered']['rhs']+r['filtered']['lhs'] for r in refs]));loo=(logs.sum(0)[None,:]-logs)/(len(logs)-1);noise=float(np.abs(logs-loo).mean())
     return dict(status='OK',gap_mean=mean(rr,'gap'),gap=mean(rr,'gap'),test=test,test_raw_mrr_delta=test['raw']['mrr']-original['test']['raw']['mrr'],test_mrr_delta_from_retrain=test['raw']['mrr']-refmean,noise_floor=noise,optimization=detail,cost=cost,candidate=candidate,M1_applied=False,history='B',**{k:mean(rr,k) for k in ('cover_minmax','cover_log2sd','insufficient','excessive')})
    st.run(item['key'],work)
 reader.flush();v=dict(status='OK',seconds=time.monotonic()-start,finished_monotonic=time.monotonic(),torch_peak_reserved_mib=torch.cuda.max_memory_reserved()/2**20 if engine and engine.cuda else 0);emit(attempt/'shard_result.json',v)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--stage',required=True);p.add_argument('--attempt',type=Path,required=True);a=p.parse_args();audit.RUN=a.run;outer=read(a.run/'config.json');s=next(x for x in read(a.run/'expanded_plan.json') if x['id']==a.stage)
 try:run_stage(outer,s,a.run,a.attempt)
 except FileNotFoundError as exc:emit(a.attempt/'shard_result.json',dict(status='WAITING_DEPENDENCY',reason=str(exc),seconds=0,finished_monotonic=time.monotonic()))
