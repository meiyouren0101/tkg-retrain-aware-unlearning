# C1　历史开发评分与可用证据

审计范围为 FX 主表六设置、RAU、十种比较方法及 IGPU。核查对象为本地上游源码、已校验的 FX、V 和 IG 报告、F 的逐法审计。文中所说的历史完整过滤表为 train、valid、test 三者同键答案的并集。L40S 上实际存在哪些权重，另由只读逐文件盘点给出。

| 方法 | 更新或辅助拟合 | 旧开发 G 与验证 MRR | 源码入口 |
|---|---|---|---|
| RAU（FX） | FX 标签和目标损失、停止检查、排名截断用原始 train | 两项均用完整过滤；dev 重训排名和验证参照同为旧口径 | FX/fx_science.py 第 74–106 行、FX/fx_tasks.py 的 expected_development |
| FT | 保留集交叉熵 | 两项均用完整过滤 | V/e_methods.py；V/v_science.py 第 127–158 行 |
| GA | 删除集负交叉熵 | 同上 | 同上 |
| NegGrad+ | 保留集与删除集交叉熵 | 同上 | 同上 |
| SSD | train、D 的 Fisher 统计 | 同上 | V/backends/tnt/model_agnostic_v2.py 的 ssd，TeAST 同类路径 |
| RandomLabeling | 用训练真值约束随机错误标签 | 同上 | 同目录 model_agnostic_v2.py、sampling.py |
| SCRUB | 教师／学生在 D、R 上计算 KL | 同上 | V/new_methods_reference.py |
| SalUn | 用 D 构造梯度掩码，再做随机标签更新 | 同上 | V/new_methods_reference.py、model_agnostic_v2.py |
| GraphDPO | D、R 确定邻域与训练负样本 | 同上 | V 包内 model_agnostic_v1.py 的 graphdpo |
| GradientTransformation | train 模拟删除；valid 的事实参与变换器拟合，TNT14 复用归档变换器 | 同上 | V/v_science.py 第 105–118 行，model_agnostic_v1.py 第 120–177 行 |
| ZeroFisher | D+R 与 R 的批次 | 同上 | model_agnostic_v1.py 的 zerofisher |
| IGPU | D、R 构造目标、重放、修复、间隔换算 | 两项均用完整过滤 | IG/ig_method.py 第 64、146、216 行；IG/ig_runtime.py 第 34–53 行 |

V 指 tkg_unlearning_valsel_V_bc_v1_smokefix1_job，IG 指 tkg_unlearning_igpu_IG_v1_job 的 V-VAL-1 版本。V 还会按证据导入部分旧开发测量；其来源和动作见 grid_validation.csv 的 action 列。十种基线和 IGPU 的训练均未使用完整 to_skip；GT 使用验证事实的结论与 F/f2_baseline_audit.md 一致。原始负采样器中出现训练真值过滤的地方继续保留。

## C2 的证据与选择

FX 在开发分支计算逐方向删除排名和所有 valid 行的双向排名，写出 dev_gap 与 dev_valid_mrr 后返回。V 的回放分支执行同类汇总；IG 的 valid 分支返回汇总和差值。三个入口都在正式分支才写逐查询 facts.csv。已核查的归档没有可覆盖全部开发候选的逐验证查询排名、全候选得分或“仅因 test 被屏蔽且优于目标”的计数。正式 facts.zip 的 36 份属于 event_0.01 与 pattern_0.01。历史参照的 reference.json 与部分候选检查点也不能补齐此证据链。

如有完整的逐查询证据，去除测试独有答案后，名次数值位于 [r, r+k]，倒数排名位于 [1/(r+k),1/r]，k 排除答案自身。G 的界还必须将每次参照重训的排名或界带入对数均值，效用门槛也必须同时考虑候选和参照。现有本地归档不足以在整张网格执行此法。按交接启用备选规则。后续核验环境与输入时如发现资料不同，登记来源；改变已封存的筛选规则须记录偏离。

## 备选清单

开发档案共 937 行。RAU 30 行取 FX 的 fx2_lr.csv，十种基线 745 行取 V 的 grid_validation.csv 中的 main 行，IGPU 162 行取 IG 的 selection.csv。V 的 Constant 和旧 RAU 各 30 行属于其他定义。每组旧入选者唯一。

“在 5% 以内”按 |G_i−G_old| ≤ 0.05 G_old 实现；同组旧入选者自然入选。另取开发 |ΔMRR_valid| 在 [0.008,0.012] 的候选，并入全部 30 个 RAU 候选。条件取并集，十进制比较包含端点，按数据集、方法、原网格键去重。配置筛选仅使用冻结前已有的汇总。每行保留旧 G、效用、旧入选标志和入围原因。精确上下界无数据时留空。

| 设置 | 列入 C 重放的候选 |
|---|---:|
| TNTComplEx-ICEWS14 | 93 |
| TComplEx-ICEWS14 | 83 |
| TNTComplEx-ICEWS05-15 | 71 |
| TNTComplEx-YAGO15k | 66 |
| TeAST-ICEWS14 | 80 |
| TComplEx-ICEWS05-15 | 79 |
| 合计 | 472 |

合计含 30 个 RAU、388 个十基线和 54 个 IGPU，覆盖 72 个历史入选者。其余 465 个在最终报告标记“预注册规则排除，C 指标未测”。每组在入围候选中以新的 C 评分重选。基线采用有限子集，故不能声称已证实整张旧网格的 C 全局最优。TComplEx-ICEWS14 的旧 FX 开发 G 为 0.3764390636749178（学习率 0.1）与 0.37647916697443906（0.01），差约 0.00004010。两者均在重放清单内。

C 口径需要按同一过滤表给 40 个历史 dev 参照模型重新前向计算 dev 排名与完整 valid 的 MRR，保留 V 冻结的参照 ID。各设置分别为 10、5、10、5、5、5；D-S 使用对应设置中 index 0 那一份。新的选参分支从 train 和 valid 原始行单独建索引，避开会在加载时一并读取 test 的 V/source_reference.py 的 load_data。每个开发候选另用同一更新末态做完整过滤的诊断计分，与 C 评分使用独立的输入和输出字段。正式评分也使用完整过滤表。
