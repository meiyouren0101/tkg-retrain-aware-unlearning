# 作业 M：DMM 风格排名预测器适配

版本 2026-11-16。运行前确认的设计；所有预测经用户确认后封存。只在 dev 上选择学习率，正式请求不参与选择。新租 L40S 上执行，等 E 和 GDELT 完成后再启动，不改任何来源作业。

## 范围与共同优化

R0/S1/S2/S3：TNTComplEx–ICEWS14、TeAST–ICEWS14、TComplEx–ICEWS05-15；每个设置 event_0.01、pattern_0.01，原种子 0/1/2。DM10/DM50/DM200 仅 TNTComplEx–ICEWS14。原模型、原有校准及 dev/正式重训参照均只读复用，不重训；校准是两个请求各 K=5，共 10 次，不写成“两次重训”。现有 RAU 区间加顶端覆盖结果只作参考。

统一点目标 z=0，顶端覆盖关闭（不使用 p），预测 μ 截断到 [0, log N_q]；N_q 是原始全量 train/valid/test 同时间点过滤后包含正确答案的候选实体数。所有分支统一截断，避免只给 DM 改边界。点目标排名采用 pointtarget 原实现的舍入规则。两个方向，>= 处理并列，同时间点过滤不随删除请求改变。缺失值写 null。

损失、模型结构、全参数更新、Adagrad、最多 400 步、每 25 步的原区间检查与提前停止、margin=0.1、lambda_R=1、lambda_KL=5、batch=1000 保持 final 代码不变。保留项与同 (s,r) 其他时间点的 KL 采样沿用原方法。只换预测器，不保存遗忘后模型。各配置从对应原模型和相同种子独立开始，新建优化器。

每个分支 dev 原种子 0 的学习率网格固定为 {0.001,0.003,0.01,0.03,0.1}。可行条件 |test MRR_U - mean(test MRR_dev retrains)| <=0.01；可行者中 dev gap 最小，平局按网格顺序。此门槛沿用用户确认的历史 test 效用口径，报告如实标明，不能声称只用了 valid。正式每格以 3 原种子的 gap 均值判定，效用先对每个种子取绝对值再平均：mean(|delta MRR_seed|)<=0.01。无可行配置不强选，正式值 null，单列状态。

## 特征与拟合

所有 HGB 使用同样校准查询、真实重训 log 排名均值标签、按三元组 (s,r,o) 分组的 5 折交叉拟合，分组种子 0；相同 HGB 参数：max_iter=200、learning_rate=0.05、max_leaf_nodes=15、early_stopping=False、random_state=0。训练范围截断在每折训练部分上拟合，最终拟合用全部校准。原残差 sigma 分层只作审计，点目标不使用它，不拟合无用的顶端概率分类器。

* R0：原 M2 时序与六项静态结构统计，使用保留图；完全复用 predictors.structural。种子 1/2 复用种子 0 的图特征预测器。
* S1：冻结对应种子 theta0 的五个信号：log 过滤排名、答案 logit、答案与最强未被过滤竞争者的分差、答案 full-entity softmax 概率、全实体分布熵。概率与熵按未过滤完整 logits 计算；没有竞争者时分差记 0 并审计数量。所有屏蔽索引转 int64。
* S2：S1 加有向查询 s/r/o/time 四个嵌入块各 16 维 PCA（不白化，full SVD）。lhs 交换实体并使用逆关系。TNT 关系块拼动态与静态关系表；TeAST 时间块拼模与相位表；TComplEx 用各自三张表。PCA 仅在校准查询拟合，交叉拟合时进一步仅使用该折训练部分，正式和 dev 绝不重拟合。
* S3：R0 加 S1。S1/S2/S3 按原模型种子分别提取与拟合；使用相同校准标签。报告预测 μ 与真实 μ 的 Spearman/MAE，逐种子及种子均值，另按 n_R 分层。

## DM-lin：事先确认的原文适配

原文 *Attribute-to-Delete: Machine Unlearning via Datamodel Matching*，ICLR 2025，[最终论文](https://proceedings.iclr.cc/paper_files/paper/2025/file/7c799b09cc40973ceaa47da50131dc63-Paper-Conference.pdf) §4.3、附录 C.2/C.3/D.3；[arXiv HTML v2](https://arxiv.org/html/2410.23232v2)。原文训练随机 50% 子集、主要约 20,000 个模型，估计 logits 并用 MSE 匹配。本包固定 alpha=0.5，最多 200 模型（约 1%），预测 log 过滤排名并沿用 RAU 损失，明确称“DMM 风格的排名预测器适配”，不称完整复现。结论限于相同或 20 倍模型数量预算，半量子集不等于完整训练成本，不能推断原文预算下的结论。

一个 200 模型池，M=10/50/200 固定取 m000…m009/m049/m199，共享池跨请求和三原种子。manifests/dm_pool.json 在启动前固定每个模型的子集与初始化种子；prepare 用真实训练行顺序生成成员矩阵、索引 SHA 和训练顺序 SHA，在任何子集训练前冻结。每个模型无放回均匀抽 floor(0.5*N) 行。原种子不增加子集模型数量。

TNT14 实际参照配方：rank=156、emb_reg=time_reg=0.01、Adagrad lr=0.1、batch=1000、50 轮，no_time_emb=False；固定最终第 50 轮，无 valid 最佳检查点挑选、无早停。源学习器虽每 5 轮评测 valid/test/train，但不依此选模型。子集同样训练 50 轮、取最终轮，不做这些评测；为与实际参照优化轨迹一致，每 5 轮重放 sampled train 评测消耗的两次 torch.randperm(len(subset))。不执行预测、不利用验证结果。CPU 测试比较原参照与此实现的最终参数 SHA，并验证中断续训一致。真实源码/配方不匹配则预检失败，不自动改轮数。

每个 dev/正式被删查询都记录 200 个子集模型的 log 过滤排名。X 为原训练行的子集包含指示，稀疏线性拟合用 sklearn LassoCV：5 折 shuffle、seed=20261116、100 个 alpha、eps=0.001、tol=1e-4、max_iter=10000、fit_intercept=True、cyclic；不构建事实数平方的 Gram。此求解器是明确的工程适配。常数输出为全零 beta，逐查询记录 intercept、非零系数、所选正则、收敛警告与 dual gap。

预测公式事先取自原文 DM-direct，而非根据实验结果选择：

mu_hat(q) = log rank_theta0(q) - sum_{i in D} beta_i(q)。

beta_i 表示事实 i 包含在子集中对 log 排名的效应。截距保留在审计中但不用于差分回退。全零 beta 回退原模型 log 排名。另分别记录“删除项效应恰为 0”和“舍入后的目标等于原模型排名”，三者不混称；每档 M 和 n_R 均报告。所有原训练重复行按其列索引纳入删除项。截断到 [0, log N_q] 后应用统一点损失。不使用任何正式请求的真实重训标签拟合 DM-lin，只用子集模型输出。

## 调度、资源与续跑

GPU 锁仍是 /mnt/new4T/lsb/.graphdpo_gpu0_admission.lock，fcntl.flock(LOCK_EX|LOCK_NB)，先锁再查空闲显存并启动。未知 4096 MiB、测过峰值 x1.5；启动持锁至少 45 秒；<=300 秒短片下一次抢锁前让步 90 秒（持久化，重启仍生效）。CPU 来源准备/HGB/LASSO 不持 GPU 锁，隐藏 GPU，最多两个 CPU worker 与一个 GPU worker 并行。launch 用 nohup+setsid，监督器单实例锁在本包；只等精确 script+run+attempt 的自身孤儿，不终止其他作业。

每个配置独立 commit.json 原子提交，SHA 校验，已完成不重跑；单组 NaN 记 DIVERGED、指标 null。竞争性 OOM 最多重试 3 次，初始化/RNG 桥接一致，否则失败；自身 OOM 或 7200 秒上限记 RESOURCE_LIMIT。训练分片软限 6000 秒，在 epoch 边界存一份模型+优化器+RNG 状态续训；成员、配方、epoch 桥接 SHA 必须一致。训练完成只提交所有所需查询的 log 排名和成本，校验 commit 后删除该子集权重，不保存额外权重副本。

分组：scores=设置 x 原种子；HGB 拟合=设置 x 原种子（4 分支）；dev=分支 x 设置；formal=分支 x 设置 x 原种子；子集池每片 10 模型；LASSO 每片 50 查询 x 预算。逻辑 GPU 分片共 89；CPU 分片 25+3*ceil(Q/50)，总 114+3*ceil(Q/50)，Q 为服务器真实 dev+正式独立双向查询数。续训增加物理分片，逐配置缓存不变。自动报告不占 GPU 分片。

## 新服务器与来源

目标是新租 L40S，工作区 /workspace/dmm_M，与 GDELT 分开；显式 DMM_PYTHON=/root/gdelt_venv/bin/python，MKL_THREADING_LAYER=GNU。不安装包。旧服务器只由用户运行 export_sources.py，逐文件保留相对路径、路径+SHA、模型/数据字节，符号链接内容按逻辑路径实体化，拒绝工作根以外文件。新服务器 verify_sources 校验完整清单，E 修订版的路径解析和 generic/methods.py 权威校验保持原样。不会要求已有重训权重，仅导出原模型权重、数据、删除清单、参考排名和实际读取的来源代码/结果。

只读模板 E SHA256=93cc3152750fdc91c59305b53859673bb9485d7e9c60d347bbf684581736bf00；pointtarget SHA256=a91b59c2c14f106ef6b1c84d8b72066126a88429b754ffbc089b8689a12c3724。每次读取 source_audit 冻结 SHA，跨进程写清单加锁。旧服务器导出的 RAU 10 次校准耗时明确标注原硬件；没有纯训练记录则 null，不拿总耗时充当纯训练，不将跨硬件结果称同硬件加速比。DM-lin 单列新 L40S 的纯 optimizer 训练、评分、检查点 IO、CPU LASSO 耗时。

## 预测封存与报告

PREDICTIONS.txt 按已确认 M-a…M-f 原文封存，SEALED.json 记录预测/协议/配置/池种子 SHA，运行冻结记录引用。M-a/M-b/M-e 需要全部 6 格可比较，M-c/M-d 需要 TNT14 两格；缺失或零分母记无法判定/null。M-f 任意格无可行配置或结果缺失则 null，并单列表格，绝不补 0。合成冒烟所有科学判定强制 null。

自动 summary 包含 predictor_compare.csv、predictor_quality.csv、strata_by_branch.csv、dm_budget.csv、datamodel_query_audit.csv、subset_training_cost.csv、training_budget_comparison.csv、selection_dev.csv、predictions.json、CONCLUSION_zh.md、PAPER_EN.md、paper_table.csv、protocol.json、source_audit.json、请求/子集 manifest。逐事实表保留每个正式配置目录。report.zip 只含 summary，用 strict_timestamps=False；.sha256 使用 LF，包内 mtime 取打包当前时间。
