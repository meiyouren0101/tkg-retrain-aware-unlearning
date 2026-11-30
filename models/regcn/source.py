"""Only read frozen 2a inputs; audit every source file, including receipts."""
from pathlib import Path
import csv
from common import ROOT,read,emit,digest
SETS=('dev','calib_event','calib_pattern','event_0.01','pattern_0.01')
FORMAL=SETS[-2:]
IMPORTED={'FT':'FT','GA':'GA','NegGrad+':'NegGradPlus'}
def source_root(c):return (ROOT/Path(c['source_results'])).resolve()
class Reader:
    def __init__(self,c,run=None,models=True):
        self.c=c;self.root=source_root(c);self.run=Path(run) if run else None;self.models=models
        self.expected=read(ROOT/'SOURCE_EXPECTED.json',{}) if not c.get('smoke') else {};self.records={};self.cache={}
    def path(self,rel):
        p=(self.root/rel).resolve()
        if not p.is_relative_to(self.root.parent):raise ValueError('Unsafe source path')
        key=p.relative_to(self.root.parent).as_posix();stat=p.stat();sig=(stat.st_size,stat.st_mtime_ns)
        if self.cache.get(key,{}).get('signature')!=sig:
            sha=digest(p)
            if self.expected and self.expected.get(key)!=sha:raise ValueError('Source SHA differs from downloaded snapshot: '+key)
            self.cache[key]=dict(signature=sig,sha256=sha)
        fresh=str(p) not in self.records;self.records[str(p)]=self.cache[key]['sha256']
        if fresh and self.run is not None:self.flush()
        return p
    def json(self,rel):return read(self.path(rel))
    def receipt(self,sid,key):return self.json(f'stages/{sid}/configs/{key}/commit.json')
    def artifact(self,sid,key,name):
        rc=self.receipt(sid,key)
        if rc.get('status')!='OK':raise ValueError('Source not OK: '+sid+'/'+key)
        if Path(rc['attempt']).name!=rc['attempt'] or name not in rc['files']:raise ValueError('Unsafe/missing source artifact')
        p=self.path(f'stages/{sid}/configs/{key}/{rc["attempt"]}/{name}')
        if digest(p)!=rc['files'][name]:raise ValueError('Source artifact/receipt SHA mismatch: '+str(p))
        return p
    def prepared(self,name):
        from deletions import read_set
        self.path('prepared/manifest.json');p=self.path('prepared/'+name+'.tsv')
        spec=next(x for x in self.json('prepared/manifest.json')['sets'] if x['name']==name)
        if digest(p)!=spec['sha256']:raise ValueError('Source deletion SHA mismatch')
        return read_set(p.parent,name)
    def refs(self,c,name):
        return [read(self.artifact(f'retrain_{name}_s{100+i}','train','ranks_R.json')) for i in range(5 if not c.get('smoke') else c.get('fixture_K',5))]
    def ab(self,name,seed):
        x=read(self.artifact(f'AB_s{seed}',name,'ranks_AB.json'));return x['A'],x['B']
    def model(self,seed):return self.artifact(f'original_s{seed}','train','model.pt')
    def training(self,sid):return read(self.artifact(sid,'train','training.json'))
    def data(self):
        from data import load_data
        if not self.c.get('smoke'):
            for n in ('train.txt','valid.txt','test.txt','stat.txt'):self.path('../vendor/regcn/data/YAGO/'+n)
        c=dict(self.c,_data_folder=str(self.root.parent/'vendor/regcn/data/YAGO'));return load_data(c)
    def flush(self):
        if self.run is None:return
        p=self.run/'source_audit.json';old=read(p,{})
        for k,v in self.records.items():
            if k in old and old[k]!=v:raise ValueError('Frozen source changed')
        emit(p,{**old,**self.records})
    def validate(self):
        self.json('config.json');self.json('plan.json');self.json('ADMISSION_REVISION.json');self.json('memory_peaks.json')
        for name in SETS:
            D,_=self.prepared(name);rr=self.refs(self.c,name)
            if len(rr)!=5:raise ValueError('Expected five retrains')
            if any(len(r['filtered'][side])!=len(D) for r in rr for side in ('rhs','lhs')):raise ValueError('Reference alignment')
            for i in range(5):self.training(f'retrain_{name}_s{100+i}')
            for seed in self.c['original_seeds']:self.ab(name,seed)
        for seed in self.c['original_seeds']:
            self.training(f'original_s{seed}')
            if self.models:self.model(seed)
        for m,mid in IMPORTED.items():
            for seed in self.c['original_seeds']:
                for n in FORMAL:
                    rc=self.receipt(f'formal_{mid}_s{seed}',n)
                    if rc['status']=='OK':
                        for f in ('facts.csv','result.json'):self.artifact(f'formal_{mid}_s{seed}',n,f)
        self.data();self.flush();return dict(status='OK',audited=len(self.records),weights_checked=self.models)
