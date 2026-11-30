# 论文表图与公开文件对照

本文档按英文 v6.13 的 LaTeX 标签登记。`results/summary/` 是最终跨运行汇总，`results/fx/` 是训练集口径主实验，Release 附件 `rau-main-per-fact-v1.zip` 保存主表逐事实排名。

## 正文

| 标签 | 内容 | 作业 | 公开文件 |
|---|---|---|---|
| `tab:settings` | 六个补全设置 | V、FX | `jobs/V/`、`results/fx/source_audit.json` |
| `tab:main` | 12 格主表 | FX、C | `results/summary/table4_methods.csv`、`table4_row.csv`、逐事实 Release |
| `tab:alt` | 替代指标、PIT、覆盖率、能量距离 | FX、VY、E2 | `table6_altmetrics.csv`、`pit_baselines_all6.csv`、`range_coverage_all6.csv`、E2 汇总 |
| `tab:robust` | 其他请求和模型 | F1、F3、F5、F6、F9 | `F1_independent_requests.csv`、`F3_robustness.csv`、`F5_sequences_continued.csv`、`F6_constructed.csv`、`F9_GDELT.csv` |
| `tab:privacy` | LiRA 与 U-LiRA | F4、E1、E2 | `F4_lira.csv` 与 rev_extra 汇总 |
| `tab:cost` | 时间与校准预算 | timing、D | `budget.csv`、timing 报告 |
| `tab:ablation` | ICEWS14 消融 | A、F7 | `ablation_rows.csv`、`F7_ablation_paper.csv` |
| `tab:mad` | 常数目标下界 | FX | `mad_ours.csv` |
| `tab:regcn` | RE-GCN | F10 | `F10_RE_GCN.csv` |
| `fig:overview` | 方法总览 | 方法定义与 FX 诊断 | `figures/overview/` |
| `fig:strata` | 重复层欠遗忘与过遗忘 | FX | `fig3_teast_strata.csv`、`figures/data_figures/fig_strata_fx_ref.py` |
| `fig:boundary` | FT 边界诊断 | F10、F9、主表 | `fig6_data.csv`、`figures/data_figures/fig_boundary_final.py` |

## 补充材料

| 标签 | 内容 | 作业 | 公开文件 |
|---|---|---|---|
| `tab:gridsel` | 原网格与扩展网格配置 | V、C | `selection_C.csv`、`table4_methods.csv` |
| `tab:full` | RAU 12 格逐种子结果 | FX | `results/fx/fx3_runs.csv`、`fx3_cells.csv` |
| `tab:fx` | 原口径、F-A 与 FX | F、FX | `jobs/F/`、`results/fx/fx3_cells.csv` |
| `tab:final-old-new` | 最终流水线前后 | FX、C | `changed_cells.csv`、`table4_row.csv` |
| `tab:protocols` | 各结果过滤与硬件口径 | 全部封存作业 | `jobs/*/PROTOCOL.md`、`jobs/*/SEALS.txt` |
| `tab:preregfull`、`tab:preregfull2` | 封存预测总表 | 全部封存作业 | `jobs/*/PREDICTIONS.txt`、`results/summary/predictions.json` |
| `tab:rbkt` | 加入保留项和 KL 项的基线、KT | F7 | `F7_ablation_paper.csv`、`F7_ablation_sensitivity.csv` |
| `tab:ir` | 独立请求 | F1 | `F1_independent_requests.csv` |
| `tab:liratpr` | 低 FPR LiRA | F4 | `F4_lira.csv` |
| `tab:ulira-full` | TNT-ICEWS14 U-LiRA | E1 | rev_extra E1 汇总与封存文件 |
| `tab:med` | 预测器绝对误差损失 | rev_extra | rev_extra 汇总与封存文件 |
| `tab:preregrev` | 附加控制实验预测 | rev_extra | `jobs/rev_extra/` |
| `tab:pit` | 六设置 PIT 与 split-half oracle | FX、VY | `pit_baselines_all6.csv`、逐事实 Release、`scripts/rank_diagnostics.py` |
| `tab:layererr` | 重复层预测误差 | FX | `strata_under.csv`、`table2_predq.csv` |
| `tab:preregsum` | 预测结论计数 | final_all、rev_extra | `predictions.json`、封存预测文件 |
| `tab:timing` | 专用 L40S 时间 | timing | timing 报告 |
| `tab:boot` | 4000 次层次自助法 | FX | `table5_bootstrap.csv` |
| `tab:grid` | 扩大网格 | C | `selection_C.csv`、`table4_methods.csv` |
| `tab:target` | 区间目标与点目标 | A | `target_shape.csv` |
| `tab:dmm` | 替代预测器 | M | `jobs/M/`、DMM 报告 |
| `tab:sensitivity` | 默认参数敏感性 | F7 | `F7_ablation_sensitivity.csv` |
| `tab:adv` | 构造型请求 | F6 | `F6_constructed.csv` |
| `tab:gdelt` | GDELT | F9 | `F9_GDELT.csv`、`jobs/GDELT/` |
| `tab:predq` | 预测器质量 | FX | `table2_predq.csv` |
| `fig:seq` | 连续遗忘 | F5 | `F5_sequences_continued.csv`、`figures/data_figures/fig_seq_final.py` |
| `fig:cost` | 校准预算 | D | `budget.csv`、`figures/data_figures/fig_budget.py` |
| `tab:within` | 层内 Spearman | FX | `table2_predq.csv`、`strata_under.csv` |
| `fig:pareto` | 开发请求差距与效用 | C | `selection_C.csv`、`figures/data_figures/pareto_points.csv` |
| `tab:s10` | 扰动目标 | rev_extra | rev_extra 汇总 |
| `tab:gridext` | 基线扩展网格 | C | `selection_C.csv` |
| `tab:ul62` | 另外两个设置的 U-LiRA | E2 | rev_extra E2 汇总 |
| `tab:prereg62` | E1 封存预测 | E1 | rev_extra 封存文件 |
| `tab:abl3` | 另三个设置消融 | E2 | rev_extra E2 汇总 |
| `tab:sens3` | 另三个设置敏感性 | E2 | rev_extra E2 汇总 |
| `tab:tero2` | TeRo 开发候选 | T2 | rev_extra TeRo 汇总 |
| `tab:prereg63` | E2、T2 封存预测 | E2、T2 | rev_extra 封存文件 |
| `tab:ed` | 能量距离 | E2 | rev_extra E2 汇总 |
| `tab:paired` | U-LiRA 配对自助法 | E2 | rev_extra E2 汇总 |
| `tab:cover` | 六设置 LOO 范围覆盖率 | FX、VY | `range_coverage_all6.csv`、逐事实 Release |
| `tab:transmit` | 预测误差向逐事实差距传导 | FX | `decomposition.csv`、逐事实 Release |

## 文件完整性说明

主表的最终逐事实包由 FX 的 RAU `facts.csv`、冻结的历史排名和 C 作业中重选配置的正式排名合并。构建时逐项校验原归档 commit 中的 SHA-256，并再次从合并结果重算 12 格主表差距。封存的协议和预测文件按原字节复制，其哈希列在对应 `SEALS.txt`。
