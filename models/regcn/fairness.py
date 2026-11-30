"""Persisted short-shard yield, always before attempting the shared GPU lock."""
import time
from pathlib import Path
from common import read,emit

class Fairness:
    def __init__(self,path,clock=time.time,sleep=time.sleep,short=300,yield_seconds=90):
        self.path=Path(path);self.clock=clock;self.sleep=sleep;self.short=short;self.yield_seconds=yield_seconds
    def finished(self,seconds):
        emit(self.path,dict(duration_seconds=seconds,not_before=self.clock()+self.yield_seconds if seconds<self.short else self.clock()))
    def remaining(self):return max(0.,read(self.path,{}).get('not_before',0)-self.clock())
    def wait(self,stop=lambda:False,notify=lambda remaining:None):
        while self.remaining()>0 and not stop():
            notify(self.remaining());self.sleep(min(1,self.remaining()))
