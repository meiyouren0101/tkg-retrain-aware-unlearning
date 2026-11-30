# FX-0 核对记录

2026-11-21。范围为 TKDE 主表六个补全设置的本地 RAU 路径。代码位置相对于 E:\并行 中的作业目录。Final 指 tkg_unlearning_final_v1_job，V 指 tkg_unlearning_valsel_V_bc_v1_smokefix1_job，F 指 tkg_unlearning_filter_F_v1_job，IG 指 tkg_unlearning_igpu_IG_v1_job。相同后端文件用 {tnt,teast} 表示。

## 4090 校准重训实物

用户在 4090 上执行 fx0_inventory.py，输出保存在同目录的 FX0_4090.log。已核对逐项记录及末行 FX0_OK checkpoints 60/60。每个设置的两个请求分别覆盖种子 0、1、2、3、4，60 个唯一组合均为 OK。日志 SHA256 为 aa903a00c23d4c0d2fbe50444533357920600f9a06db607db8fca3f53eb657fd。

| 设置 | 校准事件 | 校准模式 | 历史作业根及权重 |
|---|---:|---:|---|
| TNTComplEx–ICEWS14（tnt14） | 5 | 5 | tkg_unlearning_method_v1_job，model.pt |
| TComplEx–ICEWS14（tcomplex） | 5 | 5 | tkg_unlearning_tcomplex_icews14_v1_job，model.pt |
| TNTComplEx–ICEWS05-15（icews0515） | 5 | 5 | tkg_unlearning_icews0515_v2_job，best.pt |
| TNTComplEx–YAGO15k（yago15k） | 5 | 5 | tkg_unlearning_tnt_wiki_v1_job，model.pt |
| TeAST–ICEWS14（teast） | 5 | 5 | tkg_unlearning_teast_icews14_v1_job/reference/icews14，model.pt |
| TComplEx–ICEWS05-15（tc0515） | 5 | 5 | tkg_unlearning_tcomplex_icews0515_v1_job/reference/icews0515，model.pt |

盘点以 valsel_Y_report/summary/source_audit.json 中已归档的成功尝试、请求清单和 reference.json 摘要定位。50 份较新权重核实了历史 commit.json 中登记的文件 SHA256。TNT14 的 10 份旧权重用历史成功回执、同次尝试的参照和请求 SHA 定位，并以只读 CPU 加载核实种子、末轮及非空 state_dict；权重 SHA256 以本次实算值为准。六组的权重路径、字节数、实算 SHA256、历史参照 SHA256 和核查方式均在日志中。正式发布携带这 60 个摘要，按相对路径解析；若权重缺失或摘要改变，停止 FX-1 并报告具体组合。

## 从事实集合到论文数值

| 位置 | 历史行为 | FX 处理 |
|---|---|---|
| Final/recipes/tnt14/vendor/tkbc/tkbc/process_icews.py 第 73–86 行，Final/recipes/yago15k/vendor/tkbc/tkbc/process_yago.py 第 117–130 行，Final/backends/teast/vendor/teast/process_icews.py 第 72–85 行 | train、valid、test 的同键答案共同构成双向 to_skip。Final/source_reference.py 第 136–146 行加载三划分、时间和字典元数据、完整索引。 | 既有模型、实体与关系词表、时间 ID 及评估索引沿用。另从原始 train 构建 A，包含 D。按 (s,r,t) 收集尾实体，反向按 (o,r+关系数,t) 收集头实体。 |
| TNT14 源作业 pipeline.py 第 149–156 行；TComplEx-14、TNT-0515、TComplEx-0515、TeAST 各自上表作业根 pipeline.py 第 76–93 行；YAGO 的 pipeline.py 第 84–101 行 | 原校准重训将完整过滤下的 deleted 排名写入 reference.json。Final/source.py 第 36–62 行读取这些旧排名组成训练行。 | 加载同次重训检查点，在原请求顺序上只前向计算被删查询双向 A 排名。旧排名留作新旧标签对照。 |
| Final/backends/{tnt,teast}/evaluation.py 第 12–39 行；features.py 第 5–16 行 | rank_queries 执行双向过滤并保护原始答案列表。query_rows 在外部传入的 K 份排名上计算对数均值、样本标准差、顶端锚定标签。 | 保留库排名并列规则、方向、答案处理及日志尺度，输入改为 A 排名。查询特征和 n_R 来自对应的保留训练集 R。 |
| Final/pipeline.py 第 18–33 行；method.py 第 23–34、36–63 行；predictors.py 第 8–19、41–56 行；backends/{tnt,teast}/gate.py 第 46–106 行 | 本地 full 的结构特征来自 R。μ̂、p 由标签拟合；σ̂ 来自分组五折的折外 μ 残差，按 n_R 分层。预测后应用顶端锚定和整数化。 | 复用同一拟合入口、配置及组分配，仅注入新校准行。保留未锚定的预测值供表 2 使用。 |
| Final/source.py 第 67–88 行，V/v_science.py 第 38–79 行，Final/method.py 第 65–76 行 | 某些通用输入函数还为评分构造 local/AUC 样本或载入重训参照；旧 method.prepare 对非 oracle 行也传了 refs。V 的 context 默认加载旧冻结预测器。 | FX 显式绑定新拟合产物。开发与正式推断以 D、R、时间元数据构造无参照的特征行；带标签的评分行另建。评估样本及真实 μ 只供评分。 |
| Final/method.py 第 74 行；backends/{tnt,teast}/legacy_method.py 第 11–21 行；gate_method.py 第 9–35、38–45、65–91 行 | 同一过滤表进入被删查询竞争候选掩码、区间损失和每 25 步双向精确过滤排名检查；掩码包含查询自身答案。 | 三处使用同一 A。保留损失、KL、冻结教师、局部更新范围、400 步和停止条件沿用 V。 |
| V/rankcap.py 第 5–29 行；V/v_science.py 第 71–79 行；F/f_science.py 第 14–40、62–91 行 | 原 V 用完整过滤投影目标端点。F 已将训练与评估视图分开。 | 沿用 F 的 A 视图，按实体数 + 1 − 含自身的唯一屏蔽实体数投影两端；每个发生截断的有向查询每次运行计一次。完整评分索引独立保留。 |
| V/v_science.py 第 127–165 行；V/v_work.py 第 13–39 行；V/selection_rule.py 第 14–43 行 | dev 的 RAU 更新、随后对 D 求差距、对全体 valid 行求 MRR、与同请求重训参照选参，是不同调用。原 V 给更新和评分同一索引。 | 新预测器与 A 用于所有 30 次更新；D 上的开发差距与全体 valid 的 MRR 用完整过滤。验证行原样保留。正式请求按 V 用全体 test 评分。 |
| V/v_metrics.py 第 12–43 行；IG/ig_method.py 第 33–46 行及 ig_runtime.py 第 74–80 行；altmetrics_reference_20261116.py 第 7–17 行 | 整条三元组自助法、命题 2 和四个替代指标由逐查询排名生成。IG 可推断性分数按方向对应查询。 | 统计使用 FX 正式输出及归档基线。IG 的 S 在同一正式请求的 D/R 上重算，与表 2 的完整过滤 μ 逐键相连，保留相关系数符号。 |

## 上一轮及稿件核对

F 的归档结论为三条预测均成立，A 对 C0 的差距最大相对变化为 2.8420%，与历史表 4 的降幅最多相差 1.2774 个百分点，12 格均满足效用约束。F 当时沿用了旧预测器和旧学习率。历史完整数在 filter_F_report/summary/f1_cells.csv；其中 TeAST 事件格分母为 IGPU，G 为 0.7976944339260044。F-2 确认十一种比较方法训练时均未使用完整候选过滤表，GT 的变换器拟合单独用到了 valid 事实。

已查 2026-11-21 指定的《TKDE_中文版_单栏.docx》。当前图 2 是 TeAST 事件请求的重复层分布，图 3 是 TNTComplEx–YAGO15k 开发网格。绘图代码 fig_strata_v2.py 从 strata_summary.json 取数，analysis_20261115/strata.py 使用 insufficient/excessive；上游 evaluation.py 第 85–97 行按均值上下两个样本标准差分层。当前图注写作“高于/低于所有重训模型”，对应另一套 min/max 统计。报告为两套数分别具名，主图依绘图代码，回填时应同步修正图注。现表 5 图题以原十基线为主，FX 正文栏按交接改为含 IGPU 的表 4 分母。
