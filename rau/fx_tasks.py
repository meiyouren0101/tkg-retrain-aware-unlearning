"""Committed calibration forwards, development grid and frozen formal runs."""
import json
import pickle
from pathlib import Path
from fx_common import (BASE, V, CALIB, GRID, SETS, REQUESTS, unit, require, done, commit, csvrows,
                       read,emit,digest,signature)
from fx_science import Production, aligned_old, train_index, calibrate_one, fit_predictor, run_rau, prediction_only
from selection_rule import choose
from source_reference import tab
import fx0_inventory as inv

def expected_development(ds):
    csv=V/"inputs/dev_retrain_valid_mrr.csv"
    meta=read(V/"inputs/dev_retrain_valid_mrr_meta.json")
    require(digest(csv)==meta["sha256"],"V validation reference table changed")
    refs={int(r["retrain_id"]):r["valid_mrr"] for r in csvrows(csv) if r["setting"]==ds}
    return meta["settings"][ds]["expected_ids"],refs

def run_calibration(ctx,run,binding,items):
    packs=[]
    for name in CALIB:
        data=items[name]
        D=data["D"]
        require(len(set(D))==len(D)>0,"Duplicate or empty calibration request")
        filters=train_index(ctx.data["train"],D,ctx.data["num_rels"])
        provenance=unit(run,"filter_index",ctx.ds,name)
        if not done(provenance,binding):
            indices={side:[[list(key),values] for key,values in sorted(mapping.items())]
                     for side,mapping in filters.items()}
            emit(provenance/"index.json",dict(source="original_train",request_order_sha256=signature(D),
                 filter_sha256=signature(indices),directed_rows={side:len(D) for side in filters}))
            commit(provenance,["index.json"],binding)
        before=[]; after=[]
        for seed,(path,old) in enumerate(data["pairs"]):
            dest=unit(run,"ranks",ctx.ds,name,seed)
            if not done(dest,binding):
                ranks=calibrate_one(ctx,D,filters,path)
                emit(dest/"ranks.json",ranks)
                commit(dest,["ranks.json"],binding)
            before.append(aligned_old(old,D));after.append(read(dest/"ranks.json"))
        packs.append((name,D,before,after))
    dest=unit(run,"fit",ctx.ds)
    if not done(dest,binding):
        fit_predictor(ctx.data,packs,ctx.choice,dest)
        commit(dest,["predictor.pkl","labels.csv","fit.json"],binding)

def collect_inputs(ctx,pre):
    items={}
    for name in CALIB:
        pairs=[];D=None
        for ds,req,seed,ref,*_ in inv.ROWS:
            if (ds,req)!=(ctx.ds,name):continue
            require(seed==len(pairs),"Calibration seed order mismatch")
            p=BASE/ref
            rr=next(d for d in p.parents if d.name=="results")
            if D is None:
                request=rr/"prepared"/(name+".tsv")
                require(digest(request)==pre["files"][str(request)],"Calibration request changed")
                D=tab(request)
            item=pre["checkpoints"][f"{ds}/{req}/{seed}"]
            ck=Path(item["path"])
            require(digest(ck)==item["sha256"] and digest(p)==item["reference_sha256"],
                    f"FX0_STOP changed calibration input: {ds}/{req}/{seed}")
            pairs.append((ck,read(p)))
        items[name]=dict(D=D,pairs=pairs)
    return items

def evaluate_unit(ctx,x,bundle,lr,seed,formal,dest,binding):
    if not done(dest,binding):
        dest.mkdir(exist_ok=True,parents=True)
        try:
            result=run_rau(ctx,x,bundle,lr,seed,formal,dest)
        except FloatingPointError as exc:
            result=dict(status="DIVERGED",reason=str(exc))
        except ValueError as exc:
            if str(exc)!="No calibration supply for requested n_R group":raise
            result=dict(status="INCOMPLETE",reason=str(exc))
        emit(dest/"result.json",result)
        files=["result.json"]
        if formal and result["status"]=="OK":files.append("facts.csv")
        commit(dest,files,binding)
    return read(dest/"result.json")

def run_grid(ctx,run,binding,reference):
    fit=unit(run,"fit",ctx.ds)
    require(done(fit,binding),"Uncommitted predictor")
    bundle=pickle.loads((fit/"predictor.pkl").read_bytes())
    x=ctx.case("dev")
    measurements={}
    for idx,lr in enumerate(GRID):
        dest=unit(run,"grid",ctx.ds,idx)
        row=evaluate_unit(ctx,x,bundle,lr,0,False,dest,binding)
        measurements[str(idx)]=dict(row,request="dev",original_seed=0)
    ids,refs=reference
    decision=choose(ids,refs,[str(i) for i in range(len(GRID))],measurements)
    i=decision["selected"]
    decision.update(learning_rate=None if i is None else GRID[int(i)],predictor_sha256=digest(fit/"predictor.pkl"),
                    reference_ids=list(ids),reference_mrr=refs,measurements=measurements)
    dest=unit(run,"decision",ctx.ds)
    if done(dest,binding):
        require(read(dest/"decision.json")==json.loads(json.dumps(decision)),"Decision replay differs")
    else:
        emit(dest/"decision.json",decision);commit(dest,["decision.json"],binding)

def freeze(run,binding,sets):
    decisions={}
    for ds in sets:
        dest=unit(run,"decision",ds)
        require(done(dest,binding),"Missing development decision "+ds)
        decisions[ds]=read(dest/"decision.json")
    payload=dict(binding=binding,decisions=decisions)
    folder=run/"freeze"
    if done(folder,binding):
        require(read(folder/"selection.json")==payload,"Existing selection freeze differs")
    else:
        emit(folder/"selection.json",payload);commit(folder,["selection.json"],binding)

def formal_run(ctx,run,binding,seed,requests):
    folder=run/"freeze"
    require(done(folder,binding),"Missing verified selection freeze")
    decision=read(folder/"selection.json")["decisions"][ctx.ds]
    fit=unit(run,"fit",ctx.ds)
    require(done(fit,binding) and digest(fit/"predictor.pkl")==decision["predictor_sha256"],"Frozen predictor changed")
    bundle=pickle.loads((fit/"predictor.pkl").read_bytes())
    for req in requests:
        dest=unit(run,"formal",ctx.ds,req,seed)
        if decision["learning_rate"] is None:
            if not done(dest,binding):
                emit(dest/"result.json",dict(status=decision["status"],reason="No selected learning rate"))
                commit(dest,["result.json"],binding)
        else:evaluate_unit(ctx,ctx.case(req),bundle,decision["learning_rate"],seed,True,dest,binding)
        if read(dest/"result.json")["status"]!="OK":
            free=unit(run,"prediction_only",ctx.ds,req)
            if not done(free,binding):
                emit(free/"quality.json",prediction_only(ctx,ctx.case(req),bundle))
                commit(free,["quality.json"],binding)

def execute(stage,run,attempt):
    import audit
    from fx_common import JOB
    audit.RUN=attempt
    pre=read(JOB/"preflight/ready.json")
    config=read(run/"binding.json")
    require(config["inputs"]==pre["id"],"Preflight identity mismatch")
    binding=signature(config)
    ds,seed,kind=stage["dataset"],stage["seed"],stage["kind"]
    ctx=Production(ds,seed,"cuda",kind!="calib")
    if kind=="calib":run_calibration(ctx,run,binding,collect_inputs(ctx,pre))
    elif kind=="dev":run_grid(ctx,run,binding,expected_development(ds))
    else:formal_run(ctx,run,binding,seed,("event_0.01",) if config["smoke"] else REQUESTS)
    for name,h in read(attempt/"source_audit/files.json",{}).items():
        require(pre["files"].get(name)==h,"Source differs from preflight: "+name)
