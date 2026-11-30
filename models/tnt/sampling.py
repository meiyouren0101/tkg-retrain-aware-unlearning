"""Model-independent, train-only quadruple corruption sampler."""
from collections import defaultdict
import numpy as np

class Corruptor:
    """Train-only filtered entity corruptions, exact quadruple identity."""
    def __init__(self,facts,entities,seed=0):
        self.truth={tuple(map(int,q)) for q in facts};self.entities=entities
        self.rng=np.random.default_rng(seed);self.tail=defaultdict(set);self.head=defaultdict(set)
        self.rh=defaultdict(set);self.rt=defaultdict(set);self.count=defaultdict(int)
        for s,r,o,t in self.truth:
            self.tail[s,r,t].add(o);self.head[r,o,t].add(s)
            self.rh[r].add(s);self.rt[r].add(o);self.count[r]+=1
    def draw(self,blocked):
        ids=np.asarray(sorted(set(map(int,blocked))),dtype=np.int64)
        if len(ids)>=self.entities:raise ValueError('No valid corruption candidates')
        k=int(self.rng.integers(self.entities-len(ids)))
        return int(k+np.searchsorted(ids-np.arange(len(ids),dtype=np.int64),k,side='right'))
    def negatives(self,facts,ratio=1,bernoulli=False):
        result=[]
        for _ in range(ratio):
            for s,r,o,t in facts:
                p=len(self.rh[r])/(len(self.rh[r])+len(self.rt[r])) if bernoulli else .5
                if self.rng.random()<p:result.append((s,r,self.draw(self.tail[s,r,t]|{o}),t))
                else:result.append((self.draw(self.head[r,o,t]|{s}),r,o,t))
        assert not self.truth.intersection(result)
        return result

