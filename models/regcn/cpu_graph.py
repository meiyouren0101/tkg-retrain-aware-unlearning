"""Explicit smoke-only DGL API subset implemented with PyTorch index_add.

The pinned RGCN layers/model/decoder are still executed. This is not a DGL
installation and is never reachable in a CUDA/production run.
"""
import sys
import types
import torch

class Graph:
    def __init__(self):self.n=0;self.src=torch.empty(0,dtype=torch.long);self.dst=self.src;self.ndata={};self.edata={}
    def add_nodes(self,n):self.n+=int(n)
    def add_edges(self,s,d):self.src=torch.as_tensor(s,dtype=torch.long);self.dst=torch.as_tensor(d,dtype=torch.long)
    def number_of_nodes(self):return self.n
    def in_degrees(self,nodes):return torch.bincount(self.dst,minlength=self.n)[torch.as_tensor(list(nodes),dtype=torch.long)]
    def to(self,device):
        if str(device)!='cpu':raise ValueError('smoke graph accepts CPU only')
        return self
    def edges_view(self):
        return types.SimpleNamespace(src={k:v[self.src] for k,v in self.ndata.items()},
                                     dst={k:v[self.dst] for k,v in self.ndata.items()},data=self.edata)
    def apply_edges(self,f):self.edata.update(f(self.edges_view()))
    def update_all(self,msg,reduce,apply):
        messages=msg(self.edges_view());src_key,dst_key=reduce
        values=messages[src_key]
        agg=torch.zeros((self.n,*values.shape[1:]),dtype=values.dtype,device=values.device)
        self.ndata[dst_key]=agg.index_add(0,self.dst,values)
        self.ndata.update(apply(types.SimpleNamespace(data=self.ndata)))

def install():
    dgl=types.ModuleType('dgl');dgl.__version__='smoke-pytorch-api-subset';dgl.DGLGraph=Graph
    fn=types.ModuleType('dgl.function');fn.sum=lambda msg,out:(msg,out)
    data=types.ModuleType('dgl.data');utils=types.ModuleType('dgl.data.utils')
    def disabled(*a,**k):raise RuntimeError('Downloads disabled')
    utils.download=disabled;utils.extract_archive=disabled;utils.get_download_dir=lambda:'.'
    utils._get_dgl_url=lambda name:name
    dgl.function=fn;dgl.data=data;data.utils=utils
    sys.modules.update({'dgl':dgl,'dgl.function':fn,'dgl.data':data,'dgl.data.utils':utils})

