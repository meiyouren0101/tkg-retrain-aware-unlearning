"""Pinned upstream training with narrowly bounded early-stop instrumentation."""
import ast
import copy
import math
from pathlib import Path
import random
import sys
import time
import types
import numpy as np
import torch
import torch.nn.functional as F
from common import ROOT,emit,checkpoint,seed_all,state_hash,digest
from data import History,snapshots
from early_stop import EarlyStopper

ARGV=['-d','ICEWS14s','--train-history-len','3','--test-history-len','3','--dilate-len','1',
      '--lr','0.001','--n-layers','2','--evaluate-every','1','--gpu','0','--n-hidden','200',
      '--self-loop','--decoder','convtranse','--encoder','uvrgcn','--layer-norm','--weight','0.5',
      '--entity-prediction','--relation-prediction','--add-static-graph','--angle','10','--discount','1','--task-weight','0.7']

def model_argv(c):
    argv=ARGV.copy()
    for key,value in [('-d',c['dataset']),('--train-history-len',c['history_length']),
                      ('--test-history-len',c['history_length']),('--n-layers',c['n_layers'])]:
        argv[argv.index(key)+1]=str(value)
    if not c['use_static']:argv.remove('--add-static-graph')
    return argv

def replace_once(source,old,new):
    if source.count(old)!=1:raise RuntimeError('Pinned vendor anchor mismatch: '+old[:100])
    return source.replace(old,new)

class Engine:
    def __init__(self,c,data):
        self.c=c;self.data=data;self.device=torch.device(c['device'])
        self.cuda=self.device.type=='cuda';self.nr=data['num_rels'];self.nn=data['num_nodes'];self.model=None
        if not self.cuda:
            if not c.get('smoke'):raise ValueError('CPU backend is explicit smoke-only')
            from cpu_graph import install
            install()
        sys.path.insert(0,str(ROOT/'vendor/regcn'))
        if not self.cuda:
            # One device-only source substitution for the upstream unconditional
            # .cuda() in UnionRGCNLayer; on-disk vendor bytes stay unchanged.
            import importlib.util
            path=ROOT/'vendor/regcn/rgcn/layers.py'
            mod=types.ModuleType('rgcn.layers');mod.__file__=str(path)
            code=path.read_text(encoding='utf-8')
            code=replace_once(code,'torch.arange(0, g.number_of_nodes(), dtype=torch.long).cuda()',
                              "torch.arange(0, g.number_of_nodes(), dtype=torch.long).to('cpu')")
            sys.modules['rgcn.layers']=mod;exec(compile(code,str(path),'exec'),mod.__dict__)
        from rgcn import utils
        from src.rrgcn import RecurrentRGCN
        self.utils=utils;self.model_class=RecurrentRGCN
        source=(ROOT/'vendor/regcn/src/main.py').read_text(encoding='utf-8')
        tree=ast.parse(source)
        main=next(n for n in tree.body if isinstance(n,ast.If) and isinstance(n.test,ast.Compare))
        parser_nodes=[]
        for n in main.body:
            if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='args' for t in n.targets):break
            parser_nodes.append(n)
        ns={'__name__':'phase2a_argparse','__file__':str(ROOT/'vendor/regcn/src/main.py')}
        import argparse
        ns['argparse']=argparse
        exec(compile(ast.Module(body=parser_nodes,type_ignores=[]),'<pinned parser>','exec'),ns)
        self.args=ns['parser'].parse_args([*model_argv(c),'--n-epochs',str(c['max_epochs'])])
        if not self.cuda:self.args.gpu=-1
        self.num_words=self.static_rels=0;self.static=None
        if self.args.add_static_graph:
            self.static_triples=np.array(data['static'],dtype=np.int64,copy=True)
            self.num_words=len(np.unique(self.static_triples[:,2]));self.static_rels=len(np.unique(self.static_triples[:,1]))
            self.static_triples[:,2]+=self.nn
            self.static=self.graph(self.static_triples,self.nn+self.num_words,self.static_rels)
        self.graph_cache={}

    def graph(self,triples,n=None,r=None):
        g=self.utils.build_sub_graph(n or self.nn,r or self.nr,np.asarray(triples,dtype=np.int64).reshape(-1,3),self.cuda,0 if self.cuda else 'cpu')
        # Upstream np.array([]) would give an empty float index on CUDA.
        g.r_to_e=torch.as_tensor(g.r_to_e,dtype=torch.int64) if self.cuda else [int(x) for x in g.r_to_e]
        return g

    def history_graphs(self,history,t):
        # Immutable graph topology is reused within this process. RGCN overwrites
        # only working node fields; parameters and autograd outputs are not cached.
        result=[]
        for u,rows in history.at(t):
            key=(u,rows.tobytes())
            if key not in self.graph_cache:self.graph_cache[key]=self.graph(rows)
            result.append(self.graph_cache[key])
        return result

    def new_model(self,seed):
        seed_all(seed);a=self.args
        m=self.model_class(a.decoder,a.encoder,self.nn,self.nr,self.static_rels,self.num_words,a.n_hidden,a.opn,
             sequence_len=a.train_history_len,num_bases=a.n_bases,num_basis=a.n_basis,num_hidden_layers=a.n_layers,
             dropout=a.dropout,self_loop=a.self_loop,skip_connect=a.skip_connect,layer_norm=a.layer_norm,
             input_dropout=a.input_dropout,hidden_dropout=a.hidden_dropout,feat_dropout=a.feat_dropout,
             aggregation=a.aggregation,weight=a.weight,discount=a.discount,angle=a.angle,use_static=a.add_static_graph,
             entity_prediction=a.entity_prediction,relation_prediction=a.relation_prediction,use_cuda=self.cuda,
             gpu=0 if self.cuda else 'cpu',analysis=a.run_analysis)
        self.model=m.to(self.device)
        return m

    def load(self,path,seed=0):
        if self.model is None:self.new_model(seed)
        payload=torch.load(path,map_location=self.device,weights_only=False)
        self.model.load_state_dict(payload['state_dict']);self.model.eval()
        return payload

    def encode(self,history,t):
        glist=self.history_graphs(history,t)
        if glist:
            evolves,_,rel,_,_=self.model.forward(glist,self.static,self.cuda)
            ent=F.normalize(evolves[-1]) if self.model.layer_norm else evolves[-1]
        else:
            # First observed day has no past. Use the same static initialization
            # as upstream forward, with unevolved relation embeddings.
            if self.model.use_static:
                g=self.static;g.ndata['h']=torch.cat((self.model.dynamic_emb,self.model.words_emb),dim=0)
                self.model.statci_rgcn_layer(g,[])
                ent=g.ndata.pop('h')[:self.nn]
            else:ent=self.model.dynamic_emb
            ent=F.normalize(ent) if self.model.layer_norm else ent
            rel=self.model.emb_rel
        return ent,rel

    def bidirectional(self,triples):
        q=torch.as_tensor(np.asarray(triples,dtype=np.int64).reshape(-1,3),device=self.device,dtype=torch.long)
        inv=q[:,[2,1,0]].clone();inv[:,1]+=self.nr
        return torch.cat((q,inv))

    def entity_loss(self,history,t,triples):
        q=self.bidirectional(triples)
        if not len(q):raise ValueError('Empty baseline CE batch')
        ent,rel=self.encode(history,t)
        score=self.model.decoder_ob(ent,rel,q)
        return F.cross_entropy(score,q[:,2])

    def scores(self,history,t,triples,batch_size=256):
        self.model.eval()
        with torch.no_grad():
            ent,rel=self.encode(history,t)
            q=self.bidirectional(triples)
            for start in range(0,len(q),batch_size):
                scores=self.model.decoder_ob(ent,rel,q[start:start+batch_size],mode='test')
                if not torch.isfinite(scores).all():raise FloatingPointError('nonfinite entity scores')
                yield start,scores

    def train(self,train,seed,out,bridge):
        """Exact upstream losses/order/Adam/clipping; every-epoch raw early stop."""
        from evaluation import rank_facts,metrics
        out=Path(out);out.mkdir(parents=True,exist_ok=True)
        m=self.new_model(seed);bridge('initial',state_hash(m))
        optimizer=torch.optim.Adam(m.parameters(),lr=self.args.lr,weight_decay=1e-5)
        stop=EarlyStopper(self.c['patience'],self.c['max_epochs'])
        history=History(train,self.c['history_length']);train_snaps=snapshots(train);times=sorted(train_snaps)
        eval_history=history;rows=[];start=time.monotonic()
        for epoch in range(1,self.c['max_epochs']+1):
            m.train();order=list(range(len(times)));random.shuffle(order);losses=[];tick=time.monotonic()
            for i in order:
                if i==0:continue
                t=times[i]
                output=torch.as_tensor(train_snaps[t],dtype=torch.long,device=self.device)
                # Daily timeline is retained, including emptied snapshots.
                loss_e,loss_r,loss_static=m.get_loss(self.history_graphs(history,t),output,self.static,self.cuda)
                loss=self.args.task_weight*loss_e+(1-self.args.task_weight)*loss_r+loss_static
                if not torch.isfinite(loss).all():raise FloatingPointError('nonfinite training loss')
                losses.append(float(loss.item()));loss.backward()
                norm=torch.nn.utils.clip_grad_norm_(m.parameters(),self.args.grad_norm)
                if not torch.isfinite(norm):raise FloatingPointError('nonfinite training gradient')
                optimizer.step();optimizer.zero_grad()
            train_seconds=time.monotonic()-tick
            valid_history=History(np.concatenate((train,self.data['valid'])),self.c['history_length'])
            ranks=rank_facts(self,self.data['valid'],valid_history,self.data)
            valid=metrics(ranks);improved,done=stop.observe(epoch,valid['raw']['mrr'])
            if improved:checkpoint(out/'model.pt',dict(state_dict=m.state_dict(),epoch=epoch,validation=valid,seed=seed))
            rows.append(dict(epoch=epoch,loss=float(np.mean(losses)),validation_raw_mrr=valid['raw']['mrr'],
                             validation_filtered_mrr=valid['filtered']['mrr'],improved=improved,
                             bad_epochs=stop.bad,train_seconds=train_seconds,wall_seconds=time.monotonic()-tick))
            emit(out/'epochs.json',rows);print(f'Epoch {epoch} raw {valid["raw"]["mrr"]:.6f} best {stop.best_epoch}',flush=True)
            if done:break
        checkpoint(out/'final.pt',dict(state_dict=m.state_dict(),epoch=len(rows),seed=seed,role='final'))
        self.load(out/'model.pt')
        test_history=History(np.concatenate((train,self.data['valid'],self.data['test'])),self.c['history_length'])
        q=self.data['test'][:self.c['test_limit']] if self.c['test_limit'] else self.data['test']
        test=metrics(rank_facts(self,q,test_history,self.data))
        result=dict(status='OK',seed=seed,best_epoch=stop.best_epoch,completed_epochs=len(rows),
                    best_validation_raw_mrr=stop.best,test=test,checkpoint_sha256=digest(out/'model.pt'),final_checkpoint_sha256=digest(out/'final.pt'),
                    checkpoint_roles={'model.pt':'best_validation_raw','final.pt':'last_completed_epoch'},
                    seconds=time.monotonic()-start,validation_every_epoch=True,smoke=self.c.get('smoke',False))
        emit(out/'training.json',result);return result
