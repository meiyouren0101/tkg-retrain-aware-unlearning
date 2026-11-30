"""Strict raw-MRR improvement; epochs exposed as one based."""
import math

class EarlyStopper:
    def __init__(self,patience=5,max_epochs=50):
        if patience<1 or max_epochs<1:raise ValueError('positive limits required')
        self.patience=patience;self.max_epochs=max_epochs;self.best=-math.inf
        self.best_epoch=None;self.bad=0

    def observe(self,epoch,raw_mrr):
        if not math.isfinite(raw_mrr):raise FloatingPointError('nonfinite validation raw MRR')
        improved=raw_mrr>self.best
        if improved:self.best=raw_mrr;self.best_epoch=epoch;self.bad=0
        else:self.bad+=1
        return improved,self.bad>=self.patience or epoch>=self.max_epochs

