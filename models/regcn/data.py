"""Canonical int64 facts and causal histories in original timestamp steps."""
from collections import defaultdict,Counter
import numpy as np
from common import ROOT,config

def load_data(c):
    if c.get('smoke'):return smoke_data(c)
    folder=__import__('pathlib').Path(c.get('_data_folder',ROOT/'vendor/regcn/data'/c['dataset']))
    data={s:np.loadtxt(folder/(s+'.txt'),dtype=np.int64,ndmin=2)[:,:4] for s in ('train','valid','test')}
    for rows in data.values():
        stride=c['raw_time_stride']
        if (rows[:,3]%stride).any():raise ValueError('Timestamp is not an exact time step')
        rows[:,3]//=stride
    n,r,_=map(int,(folder/'stat.txt').read_text().split())
    static=np.loadtxt(folder/'e-w-graph.txt',dtype=np.int64,ndmin=2)[:,:3] if c['use_static'] else np.empty((0,3),dtype=np.int64)
    allq=np.concatenate([data[s] for s in ('train','valid','test')]);times=np.unique(allq[:,3])
    if not np.array_equal(times,np.arange(times[0],times[-1]+1)):raise ValueError('Expected consecutive official timestamp steps')
    if (allq[:,[0,2]]<0).any() or (allq[:,[0,2]]>=n).any() or (allq[:,1]<0).any() or (allq[:,1]>=r).any():raise ValueError('IDs outside official stat.txt')
    data.update(num_nodes=n,num_rels=r,static=static,time_unit=c['time_unit'])
    return data

def smoke_data(c=None):
    c=c or config();folder=ROOT/'vendor/regcn/data'/c['dataset']
    raw=np.loadtxt(folder/'train.txt',dtype=np.int64,ndmin=2)[:,:4]
    first=np.unique(raw[:,3])[:12];early=raw[np.isin(raw[:,3],first)]
    counts=Counter(early[:,0].tolist()+early[:,2].tolist())
    entities=sorted(e for e,_ in counts.most_common(24));emap={e:i for i,e in enumerate(entities)}
    chosen=np.array([q for q in early if int(q[0]) in emap and int(q[2]) in emap],dtype=np.int64)
    rmap={r:i for i,r in enumerate(sorted(set(map(int,chosen[:,1]))))};tmap={int(t):i+1 for i,t in enumerate(first)}
    rows=np.array([(emap[int(s)],rmap[int(r)],emap[int(o)],tmap[int(t)]) for s,r,o,t in chosen],dtype=np.int64)
    static=np.empty((0,3),dtype=np.int64)
    if c['use_static']:
        raw_static=np.loadtxt(folder/'e-w-graph.txt',dtype=np.int64,ndmin=2)[:,:3]
        raw_static=np.array([q for q in raw_static if int(q[0]) in emap],dtype=np.int64)
        wmap={w:i for i,w in enumerate(sorted(set(map(int,raw_static[:,2]))))}
        srmap={r:i for i,r in enumerate(sorted(set(map(int,raw_static[:,1]))))}
        static=np.array([(emap[int(s)],srmap[int(r)],wmap[int(o)]) for s,r,o in raw_static],dtype=np.int64)
    return dict(train=rows[rows[:,3]<=8],valid=rows[(rows[:,3]>=9)&(rows[:,3]<=10)],test=rows[rows[:,3]>=11],
        num_nodes=len(entities),num_rels=len(rmap),static=static,time_unit=c['time_unit'],
        smoke_provenance='actual '+c['dataset']+' first 12 steps; top 24 entities; compact IDs; split 8/2/2')

def tuples(array):return [tuple(map(int,q)) for q in array]

def snapshots(rows):
    out=defaultdict(list)
    for q in rows:out[int(q[3])].append(tuple(map(int,q[:3])))
    return {t:np.asarray(v,dtype=np.int64).reshape(-1,3) for t,v in out.items()}

class History:
    def __init__(self,rows,length=3):
        self.rows=tuples(rows);self.by_time=snapshots(rows);self.length=length
        self.start=min(self.by_time) if self.by_time else 0
    def at(self,t):
        return [(u,self.by_time.get(u,np.empty((0,3),dtype=np.int64)))
                for u in range(max(self.start,int(t)-self.length),int(t))]

def retained(train,deleted):
    d=set(tuples(deleted));return np.asarray([q for q in tuples(train) if q not in d],dtype=np.int64).reshape(-1,4)

def filters(data):
    out=defaultdict(set);nr=data['num_rels']
    for s,r,o,t in tuples(np.concatenate([data[k] for k in ('train','valid','test')])):
        out[s,r,t].add(int(o));out[o,r+nr,t].add(int(s))
    return {k:tuple(sorted(map(int,v))) for k,v in out.items()}
