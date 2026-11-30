"""Generate a verified portable report from the committed formal run."""
from collections import Counter,defaultdict
from fractions import Fraction
import json
import os
from pathlib import Path
import shutil
import tempfile
import zipfile
import numpy as np

from fx_common import (JOB,SEAL,SETS,REQUESTS,GRID,SEEDS,CALIB,read,emit,csvrows,dict_table,digest,
                       require,signature,done,unit,verify)
from fx_metrics import alternatives,detailed,verdicts,strata,BINS,avg

def note(summary,tables,decisions):
    def span(rows,k,digits=2):
        vals=[r[k] for r in rows if r.get(k) is not None]
        return (f"{min(vals):.{digits}f}–{max(vals):.{digits}f}" if vals else "null")
    def write_table(file,keys):
        return "\n".join("| "+" | ".join(str(x.get(k)) if x.get(k) is not None else "null" for k in keys)+" |" for x in tables[file])
    cells=tables["fx3_cells"]; alt=tables["table6_altmetrics"]; q=tables["table2_predq"]
    boot=[r for r in tables["table5_bootstrap"] if r["pool"]=="table4_with_IGPU"]
    event=[r for r in tables["strata_under"] if r["stratum"]=="0" and r["request"]=="event_0.01"]
    fig=[r for r in tables["fig3_teast_strata"] if r["series"]=="FX" and r["stratum"]=="0"]
    yes=sum(r["mean_abs_delta"] is not None and r["mean_abs_delta"]<=.01 for r in cells)
    valid=sum(r["reduction_pct"] is not None for r in cells)
    desc=[f"# FX 主表回填报告\n\n口径按 {SEAL} 封存。有效主表降幅 {valid}/12 格。表内 null 表示对应数据缺失或统计量未定义。",
          f"## 摘要、引言、表 4、结论\n\n校准重训标签及 RAU 遗忘更新使用原始训练划分的双向过滤集合。开发选参沿用完整过滤的 dev 差距和验证集 MRR，最终以完整过滤统一评分。可计算的主表降幅范围为 {span(cells,'reduction_pct')}%，{yes}/12 格确认满足效用约束。逐格值、资格和分母见 table4_row.csv。",
          f"## 表 2 和图 1\n\n同一 1% 请求上，预测器与重训平均对数排名的 Spearman 为 {span(q,'spearman',3)}，MAE 为 {span(q,'mae',3)}，原始预测区间覆盖率为 {span(q,'coverage',3)}。图 1 如在示意中标出预测质量，从对应设置与请求的下表取值。\n\n| 设置 | 请求 | ρ | MAE | 覆盖率 |\n|---|---|---:|---:|---:|\n"+write_table("table2_predq",["dataset","request","spearman","mae","coverage"]),
          f"## 表 5\n\n固定表 4 的最优合格基线，按整条三元组配对重抽 4000 次。可计算格的 95% 降幅区间下端为 {span(boot,'lo_pct')}%。TeAST 事件格主栏相对 IGPU。补充栏用原十基线中的最优合格者，见 table5_bootstrap.csv。",
          f"## 表 6、第 7.1 节\n\n对各指标分别选择含 IGPU 在内的最优合格基线。48 项比较中严格胜 {sum(r['strict_win'] is True for r in alt)} 项，平、负和缺失在 table6_altmetrics.csv 逐项给出。12 格相对 IGPU 的降幅为 {span(cells,'vs_igpu_pct')}%。IGPU 的 S 与同批评估查询 μ 的有符号 Spearman 为 {span(tables['igpu_spearman_eval'],'spearman',3)}。",
          f"## 第 4 节 MAD 表与第 5.3 节命题 2\n\n逐事实目标的差距相对全局常数目标下界降低 {span(tables['mad_ours'],'percent_below_constant')}%。中心误差为 {span(tables['decomposition'],'center',3)}，半宽为 {span(tables['decomposition'],'width',3)}，优化残差为 {span(tables['decomposition'],'residual',4)}。三项之和为实测差距的 {span(tables['decomposition'],'bound_over_G',3)} 倍。",
          f"## 第 7.2 节和两张图\n\n六个设置的事件请求中，n_R=0 层欠遗忘比例为 {span(event,'under',4)}（比例单位）。TeAST 事件零重复层欠/过遗忘分别为 {span(fig,'under',4)}、{span(fig,'over',4)}。现稿图 2 用 fig3_teast_strata.csv，采用 μ±2σ；图注相应修订。低于或高于全部参照排名的比例单列。现稿图 3 使用 fx2_lr.csv 中 YAGO 的五项 RAU 开发点，纵横轴注明所用的开发 G 和验证效用。",
          "## S6 偏离记录及外推范围\n\nF 只改变遗忘阶段候选过滤，三条预测均成立，原计划保留主表原值。作者依据外部模拟审稿意见，在获得 FX 结果前封存了新的论文处理规则。主表及所列依赖数字改用 FX，旧表与 F 对照并列移入 S6。消融、敏感性、目标形状、数据模型对比和扩展实验仍沿用原口径，结论的实测范围限于 FX 的六个设置和两种 1% 请求。",
          "## 封存预测\n"]
    for k,d in decisions.items():
        status={True:"支持",False:"未支持",None:"无法判定"}[d["passed"]]
        missed=[r["dataset"]+"/"+r["request"]+("/"+r["metric"] if r["metric"] else "") for r in d["observations"] if r["supported"] is not True]
        desc.append(f"{k} {status}。已支持 {d['support']}/{d['total']}，未知 {d['unknown']}。" + (" 未获支持或缺失的组合为 "+", ".join(missed)+"。" if missed else ""))
    desc.append("## 图 1、表 6 数字对照\n\n图 1 主表降幅取 "+span(cells,"reduction_pct")+"%，满足效用的格数为 "+str(yes)+"/12；预测器 ρ 取 "+span(q,"spearman",3)+"。命题 2 的中心误差、半宽和残差分别取 "+span(tables["decomposition"],"center",3)+"、"+span(tables["decomposition"],"width",3)+"、"+span(tables["decomposition"],"residual",4)+"。")
    for metric in ("hits1_agreement","hits10_agreement","top10_rate_difference","logrank_w1"):
        rr=[r for r in alt if r["metric"]==metric]
        desc.append(f"{metric} 的 RAU 范围为 {span(rr,'rau',4)}；逐格最优合格基线范围为 {span(rr,'best_value',4)}。")
    for req in REQUESTS:
        vals=[r["reduction_pct"] for r in cells if r["request"]==req and r["reduction_pct"] is not None]
        desc.append(f"{req} 在 {len(vals)}/6 个有降幅的设置上，平均降幅为 "+(f"{avg(vals):.2f}%。" if vals else "null。"))
    (summary/"CONCLUSION_zh.md").write_text("\n\n".join(desc)+"\n",encoding="utf-8")

def build(run,out,preflight=None):
    last=read(run/"DONE.json")
    cfg=read(run/"binding.json");binding=signature(cfg)
    require(last and last["binding"]==binding and cfg["smoke"] is False,"Production FX run is incomplete")
    require(done(run/"freeze",binding),"Missing selection freeze")
    summary=out/"summary";summary.mkdir(parents=True)
    hist=read(JOB/"history/cells.json")
    pre=preflight if preflight is not None else read(JOB/"preflight/ready.json")
    require(pre["id"]==cfg["inputs"],"Completed run does not match preflight")
    oracle=read(JOB/"history/oracle_strata.json")
    decisions=read(run/"freeze/selection.json")["decisions"]
    T=defaultdict(list);rng=np.random.default_rng(20261115);facts_files=[]
    def add(table,ds,req,row):T[table].append(dict(dataset=ds,request=req,**row))
    for ds in SETS:
        fit=unit(run,"fit",ds);require(done(fit,binding),"Fit receipt missing")
        for row in csvrows(fit/"labels.csv"):
            T["fx1_labels"].append(dict(dataset=ds,**row))
        for name in CALIB:
            group=[r for r in T["fx1_labels"] if r["dataset"]==ds and r["request"]==name]
            add("fx1_label_summary",ds,name,dict(queries=len(group),
                fraction_ranks_changed=avg([r["ranks_changed"]=="True" for r in group]),
                fraction_labels_changed=avg([r["label_changed"]=="True" for r in group]),
                anchor_flips=sum(r["anchor_A"]!=r["anchor_C0"] for r in group),
                mean_abs_mu_change=avg([float(r["abs_mu_change"]) for r in group])))
        d=decisions[ds];old=hist[ds+"__"+REQUESTS[0]]["old_lr"]
        refs=[Fraction(str(v)) for v in d["reference_mrr"].values()]
        vref=sum(refs)/len(refs)
        for i,lr in enumerate(GRID):
            row=d["measurements"][str(i)]
            v=row.get("dev_valid_mrr")
            add("fx2_lr",ds,"dev",dict(lr=lr,old_lr=old,selected_lr=d["learning_rate"],selected=d["selected"]==str(i),decision=d["status"],
                changed=(old!=d["learning_rate"] if d["learning_rate"] is not None else None),
                valid_mrr=v,retrain_mean_valid_mrr=float(vref),abs_delta_valid=abs(v-float(vref)) if v is not None else None,
                feasible=abs(Fraction(str(v))-vref)<=Fraction(1,100) if v is not None else None,dev_gap=row.get("dev_gap"),status=row["status"]))
        for req in REQUESTS:
            h=hist[ds+"__"+req];raw=[];results=[]
            for seed in SEEDS:
                folder=unit(run,"formal",ds,req,seed)
                require(done(folder,binding),"Missing formal receipt")
                result=read(folder/"result.json");results.append(result)
                add("fx3_runs",ds,req,dict(result,seed=seed))
                if result["status"]=="OK":
                    f=folder/"facts.csv";rows=csvrows(f);raw.append(rows)
                    require(abs(avg([float(r["gap"]) for r in rows])-result["gap"])<1e-10 and sum(int(r["cap_trigger"]) for r in rows)==result["cap_triggers"],"Formal facts summary mismatch")
                    facts_files.append((f,f"facts/{ds}/{req}/seed_{seed}/facts.csv"))
            complete=len(raw)==3
            missing=sorted({r.get("reason",r["status"]) for r in results if r["status"]!="OK"})
            g=avg([r["gap"] for r in results]) if complete else None
            u=avg([abs(r["delta"]) for r in results]) if complete else None
            b=h["denominator"];ig=h["methods"]["IGPU"]
            red=100*(1-g/b) if g is not None and b>0 else None
            oldred=100*(1-h["historical_gap"]/b) if b>0 else None
            cell=dict(rau_gap=g,mean_abs_delta=u,mark=None if u is None else "†" if u>.01 else "",baseline=h["baseline"],denominator=b,
                      reduction_pct=red,historical_gap=h["historical_gap"],historical_reduction_pct=oldred,
                      abs_difference_pp=100*abs(g-h["historical_gap"])/b if red is not None else None,
                      igpu_gap=ig["gap"],igpu_eligible=ig["utility"]<=.01,vs_igpu_pct=100*(1-g/ig["gap"]) if g is not None and ig["gap"]>0 else None,
                      complete_seeds=len(raw),reason=missing or None)
            for k in ("under","over","steps","cap_triggers"):
                cell["mean_"+k]=avg([r[k] for r in results]) if complete else None
            cell["cap_by_seed"]=[r.get("cap_triggers") for r in results]
            add("fx3_cells",ds,req,cell);add("table4_row",ds,req,cell)
            with np.load(JOB/"history"/f"{ds}__{req}.npz",allow_pickle=False) as a:
                data=dict(a)
            m=detailed(data,raw,h,rng) if complete else {}
            if not complete:
                fallback=unit(run,"prediction_only",ds,req)
                require(done(fallback,binding),"Missing predictor-only receipt for "+ds+"/"+req)
                m.update(read(fallback/"quality.json"))
            if complete:require(abs(m["gap"]-g)<1e-10,"Cell gap mismatch")
            for alt in alternatives(m.get("U"),data,h):add("table6_altmetrics",ds,req,alt)
            for name,part,keys in (("table2_predq","predq",("spearman","mae","coverage")),("igpu_spearman_eval","ig",("spearman",)),
                                  ("mad_ours","mad",("mad","conditional_mad","rau_gap","percent_below_constant")),
                                  ("decomposition","dec",("center","width","residual","G","bound_over_G"))):
                add(name,ds,req,m.get(part,dict.fromkeys(keys)|{"reason":missing}))
            for row in m.get("bootstrap",[dict(pool=p,baseline=h[k],lo_pct=None,hi_pct=None,reason=missing) for p,k in (("table4_with_IGPU","baseline"),("original_ten","best10"))]):
                add("table5_bootstrap",ds,req,row)
            strata_rows=m.get("strata",[dict(stratum=b,under=None,over=None,queries=None,reason=missing) for b in BINS])
            for row in strata_rows:
                old_stratum=h["historical_strata"][row["stratum"]]
                add("strata_under",ds,req,dict(row,historical_under=old_stratum["under"],historical_over=old_stratum["over"]))
            if ds=="teast" and req=="event_0.01":
                for row in strata_rows:add("fig3_teast_strata",ds,req,dict(row,series="FX"))
                if complete:
                    methods=[mm for mm in h["methods"] if mm!="IGPU" and all(f"{mm}_{s}" in data for s in SEEDS)]
                    profiles=[strata(np.stack([data[f"{mm}_{s}"] for s in SEEDS]),data["R"],m["n_R"]) for mm in methods]
                    for i,bin_name in enumerate(BINS):
                        peers=[p[i] for p in profiles]
                        for label,fn in (("median",np.median),("minimum",np.min),("maximum",np.max)):
                            add("fig3_teast_strata",ds,req,dict(series="ten_"+label,stratum=bin_name,
                                **{k:(float(fn([x[k] for x in peers])) if len(peers)==10 and all(x[k] is not None for x in peers) else None) for k in ("under","over")},methods=len(peers)))
                for bin_name,values in oracle.items():
                    if bin_name in BINS:add("fig3_teast_strata",ds,req,dict(stratum=bin_name,series="historical_oracle",under=values[0],over=values[1],queries=values[2]))
    for name,rows in T.items():dict_table(summary/(name+".csv"),rows)
    pred=verdicts(T["fx3_cells"],T["table6_altmetrics"],T["table2_predq"])
    emit(summary/"predictions.json",pred);note(summary,T,pred)
    files=dict(pre["files"])
    for audit in run.glob("stages/*/attempt_*/source_audit/files.json"):
        for p,h in read(audit).items():
            require(files.get(p,h)==h,"Source drift in receipts: "+p);files[p]=h
    calibration_sources={}
    for ds in SETS:
        fit=unit(run,"fit",ds)
        calibration_sources[ds]={"fit":read(fit/"fit.json"),"predictor_sha256":digest(fit/"predictor.pkl"),
                                 "indices":{}}
        for req in CALIB:
            idx=unit(run,"filter_index",ds,req)
            require(done(idx,binding),"Missing calibration index receipt")
            calibration_sources[ds]["indices"][req]=read(idx/"index.json")
    emit(summary/"source_audit.json",dict(input_files=files,history=read(JOB/"history/archive_sources.json"),
        calibration=calibration_sources,checkpoints=pre["checkpoints"],package_manifest_sha256=pre["package"]))
    for name in ("PROTOCOL.md","PREDICTIONS.txt","FROZEN.json","FX0_AUDIT.md","FX0_4090.log"):
        shutil.copyfile(JOB/name,summary/name)
    shutil.copyfile(run/"freeze/selection.json",summary/"selection_freeze.json")
    emit(summary/"protocol.json",dict(job="FX",seal=SEAL,binding=cfg,selection_sha256=digest(run/"freeze/selection.json"),
         filters=dict(calibration="A",unlearning="A",development_scoring="C0",formal_scoring="C0"),facts_present=len(facts_files),
         facts_expected=36,versions=pre["versions"],deviation_from_F="Main table adopts FX regardless of outcome."))
    with zipfile.ZipFile(out/"facts.zip","w",zipfile.ZIP_DEFLATED,compresslevel=5) as z:
        for p,n in facts_files:z.write(p,n)
    index={n:digest(p) for p,n in facts_files};emit(summary/"facts_manifest.json",index)
    return pred

def main():
    verify()
    run=JOB/"results"
    with tempfile.TemporaryDirectory(dir=JOB) as tmp:
        out=Path(tmp);pred=build(run,out)
        zipfile_path=out/"FX_report.zip"
        entries=[out/"facts.zip",*sorted((out/"summary").iterdir())]
        sums="".join(f"{digest(p)}  {p.relative_to(out).as_posix()}\n" for p in entries)
        with zipfile.ZipFile(zipfile_path,"w",zipfile.ZIP_DEFLATED,compresslevel=4) as z:
            for p in entries:z.write(p,p.relative_to(out).as_posix())
            z.writestr("SHA256SUMS",sums)
        with zipfile.ZipFile(zipfile_path) as z:require(z.testzip() is None,"Damaged report")
        final=JOB/"FX_report.zip";os.replace(zipfile_path,final)
        (JOB/"FX_report.zip.sha256").write_bytes(f"{digest(final)}  FX_report.zip\n".encode())
        print("FX_REPORT_READY",final,digest(final),{k:v["passed"] for k,v in pred.items()})
if __name__=="__main__":main()
