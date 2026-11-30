"""RAU's two filter views. Hold out full-filter truth until scoring."""
import pickle
from copy import copy
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch

from fx_common import CALIB, JOB, require, emit, read, digest, signature, dict_table
from common import seed_all, state_hash
from backend import bind
from authority import EXPECTED_GATE
from predictors import structural
import method
import rankcap

def train_index(train, D, nr):
    """Build A directly from the original training split for the requested keys."""
    keys={"rhs":{(s,r,t) for s,r,o,t in D},"lhs":{(o,r+nr,t) for s,r,o,t in D}}
    out={side:{k:set() for k in group} for side,group in keys.items()}
    for s,r,o,t in train:
        for side,k,a in (("rhs",(s,r,t),o),("lhs",(o,r+nr,t),s)):
            if k in out[side]:out[side][k].add(a)
    require(all(o in out["rhs"][s,r,t] and s in out["lhs"][o,r+nr,t] for s,r,o,t in D),"Deletion absent from original train")
    return {side:{k:sorted(v) for k,v in m.items()} for side,m in out.items()}

def aligned_old(ref,D):
    order=[tuple(q) for q in ref.get("facts",D)]
    idx={q:i for i,q in enumerate(order)}
    require(len(idx)==len(D)==len(order) and set(D)==set(idx),"Historical reference/request mismatch")
    return {s:[int(ref["deleted"][s][idx[q]]) for q in D] for s in ("rhs","lhs")}

def calibrate_one(ctx,D,index,checkpoint):
    model,payload=ctx.b["bridge"].load_model(checkpoint,ctx.device,ctx.model_name)
    del payload
    with torch.no_grad():
        ranks=ctx.b["evaluation"].rank_queries(model,D,index,ctx.batch)
    return ranks

def fit_predictor(data,calibrations,choice,folder):
    from features import query_rows
    fit_rows=[]; labels=[]
    for name,D,old,new in calibrations:
        deleted=set(D);retained=[q for q in data["train"] if q not in deleted]
        old_rows=query_rows(D,retained,data["days"],[dict(deleted=r) for r in old])
        new_rows=query_rows(D,retained,data["days"],[dict(deleted=r) for r in new])
        require(len(old)==len(new)==5,"Expected five calibration references")
        new_rows=structural(new_rows,retained)
        for a,b in zip(old_rows,new_rows):
            require(a["q"]==b["q"] and a["direction"]==b["direction"],"Calibration identity mismatch")
            fit_rows.append(b)
            labels.append(dict(request=name,**dict(zip(("s","r","o","t"),b["q"])),direction=b["direction"],n_R=b["n_R"],
                ranks_C0=a["ranks"],ranks_A=b["ranks"],mu_C0=a["mu"],mu_A=b["mu"],sigma_C0=a["sd"],sigma_A=b["sd"],
                anchor_C0=a["fixed_label"],anchor_A=b["fixed_label"],ranks_changed=a["ranks"]!=b["ranks"],
                label_changed=any(a[k]!=b[k] for k in ("mu","sd","fixed_label")),abs_mu_change=abs(a["mu"]-b["mu"])))
    pred=method.fit(fit_rows,choice)
    folds=pred["gate"]["cross_fit"]["fold_ids"]
    for row,fold in zip(labels,folds):row["fold"]=fold
    folder.mkdir(exist_ok=True,parents=True)
    dict_table(folder/"labels.csv",labels)
    (folder/"predictor.pkl").write_bytes(pickle.dumps(pred,protocol=4))
    bins=pred["gate"]["sigma"]["hgb"]
    report=dict(mode=pred["mode"],observations=len(labels),queries_by_request={n:sum(r["request"]==n for r in labels) for n in CALIB},
                sigma=bins,group_counts={k:sum((str(r["n_R"]) if r["n_R"]==0 else "1-5" if r["n_R"]<=5 else ">=6")==k for r in labels) for k in bins},
                feature_keys=pred["gate"]["keys"],fold_sha256=signature(folds),feature_sha256=signature([r["features"] for r in fit_rows]),
                hyperparameters=pred["gate"]["regressor"].get_params(),random_state=pred["gate"]["random_state"])
    # sklearn may return non-JSON scalars for some releases.
    emit(folder/"fit.json",report)
    return pred

def run_rau(ctx,x,bundle,lr,seed,formal,folder):
    from features import query_rows
    ctx.model.load_state_dict(ctx.original)
    ctx.model.zero_grad()
    seed_all(seed)
    cfg=dict(ctx.gate,learning_rate=lr,seed=seed)
    D,R=x["D"],x["R"]
    rows=query_rows(D,R,ctx.data["days"])
    rows=structural(rows,R)
    require(all("mu" not in r and "ranks" not in r for r in rows),"Formal truth present in prediction inputs")
    raw,pred=method.bounds(bundle,rows,ctx.data["num_nodes"],cfg)
    train_ctx=copy(ctx)
    train_ctx.data=dict(ctx.data,filters=train_index(ctx.data["train"],D,ctx.data["num_rels"]))
    target,changes=rankcap.project(rows,raw,train_ctx.data)
    lookup={(tuple(r["q"]),r["direction"]):i for i,r in enumerate(rows)}
    changed={r["query_index"] for r in changes}
    info,cost,_,_,_=method.apply(train_ctx,dict(D=D,R=R),bundle,ctx.choice,cfg,lambda *_:None,prepared=(rows,target,pred))
    if not all(torch.isfinite(p).all() for p in ctx.model.parameters()):raise FloatingPointError("DIVERGED: nonfinite parameters")
    ev=ctx.b["evaluation"];full=ctx.data["filters"]
    with torch.no_grad():
        u=ev.rank_queries(ctx.model,D,full,ctx.batch)
        split=ctx.data["test" if formal else "valid"]
        utility=ev.metrics(ev.rank_queries(ctx.model,split,full,ctx.batch))["mrr"]
    facts=ev.compare_queries(D,x["ann"],u,[r["deleted"] for r in x["refs"]],1)
    gap=float(np.mean([r["gap"] for r in facts]))
    if not formal:return dict(status="OK",request="dev",original_seed=seed,learning_rate=lr,dev_valid_mrr=utility,dev_gap=gap)
    import sys
    sys.path.insert(0,str(JOB/"ig"))
    from ig_method import inferability
    score=inferability(D,R)["scores"]
    for r in facts:
        j=lookup[tuple(r[k] for k in ("s","r","o","t")),r["direction"]]
        r.update(seed=seed,pred_mu=float(pred["mu"][j]),sigma_hat=float(pred["sd"][j]),p=float(pred["p"][j]),
                 pred_lo=int(target[0][j]),pred_hi=int(target[1][j]),raw_lo=int(raw[0][j]),raw_hi=int(raw[1][j]),
                 cap_trigger=int(j in changed),retrain_log_ranks=np.log(r["retrain_ranks"]).tolist(),igpu_score=float(score[j]))
    dict_table(folder/"facts.csv",facts)
    retrain=float(np.mean([r["test_metrics"]["mrr"] for r in x["refs"]]))
    return dict(status="OK",seed=seed,learning_rate=lr,gap=gap,test_mrr=utility,retrain_mrr=retrain,delta=utility-retrain,
                abs_delta=abs(utility-retrain),under=float(np.mean([r["insufficient"] for r in facts])),
                over=float(np.mean([r["excessive"] for r in facts])),steps=info["steps_run"],early_stopped=info["early_stopped"],
                cap_triggers=len(changes),queries=len(facts),request_order_sha256=signature(D),update_s=cost["wall_seconds"])

def prediction_only(ctx,x,bundle):
    """Metrics that remain identifiable when a cell has no formal RAU output."""
    import sys
    sys.path.insert(0,str(JOB/"ig"))
    from ig_method import inferability
    from features import query_rows
    from gate import group
    from fx_metrics import rho,avg
    D,R=x["D"],x["R"]
    rows=structural(query_rows(D,R,ctx.data["days"]),R)
    g=bundle["gate"]
    require(bundle["mode"]=="M2" and bundle.get("scaler") is None,"Unexpected FX predictor mode")
    feats=np.clip([[r["features"][k] for k in g["keys"]] for r in rows],g["clip_min"],g["clip_max"])
    pred=g["regressor"].predict(feats)
    sd=[g["sigma"]["hgb"][group(r["n_R"])] for r in rows]
    truth=np.concatenate([np.log([r["deleted"][side] for r in x["refs"]]).mean(0) for side in ("rhs","lhs")])
    score=inferability(D,R)["scores"]
    counts=dict(unique_queries=len(rows),pooled_rows=3*len(rows))
    return dict(predq=dict(**counts,spearman=rho(pred,truth),mae=avg(abs(pred-truth)),
                           coverage=None if None in sd else avg(abs(pred-truth)<=.35*np.array(sd))),
                ig=dict(**counts,spearman=rho(score,truth)))

class Production:
    def __init__(self,ds,seed,device,needs_original=True):
        import source,authority
        from v_plan import config
        self.ds=ds;self.paths=[];self.device=device;self.c=config();self.b=bind(ds)
        self.data=source.data(self.c,ds,self.paths)
        self.model_name=self.c["settings"][ds]["model"];self.batch=self.c["evaluation"]["batch_size"]
        authority_data=authority.final_inputs(self.c,ds,self.paths,False)
        self.choice=authority_data["choice"];self.gate=dict(EXPECTED_GATE)
        if needs_original:
            self.model,payload=self.b["bridge"].load_model(source.original(self.c,ds,seed,self.paths),device,self.model_name)
            del payload
            self.original={k:v.detach().cpu().clone() for k,v in self.model.state_dict().items()}
    def case(self,name):
        from v_science import case
        return case(self,name)
