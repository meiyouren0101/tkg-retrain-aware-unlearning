# 运行前固定协议：GDELT A，Tier 1 + 条件 Tier 1b

版本 gdelt_v1_distinct_resumable。用户于运行前确认本协议的删除、条件触发、预算、预测与续训口径。之前草案仅保存在历史目录，不代表当前任务。

## 数据、请求与重复行

事实为不同(s,r,o,t)。event 每组三元组最多一个四元组，移除该四元组在训练集的全部副本；pattern 移除选中三元组所有时间点的全部副本。不整体去重训练集，未删行的顺序、数量与权重保持原样。原 valid/test 不去重。

抽样在不同训练四元组上进行，比例分母为其数量。每 n 箱三元组按固定种子分正式60%、dev20%、校准20%池，沿用0515的取整修正、个别删除安全约束、分箱及配对算法。dev0.5%、calib_event约1%、calib_pattern约1%、event_0.01和对齐的pattern_0.01；正式可重叠，校准两请求三元组不重叠，三个角色不重叠；实体/关系保留，短缺不回填。池种子20261115，删除种子20261116。pattern_0.01只生成审计，不训练。

n/n_R 是原/保留逻辑事实中同一三元组在其他不同时间点的数量，排除查询时间t；同时间点副本不计。delta/delta_R 是距离最近其他时间点的日历天数，缺失为无穷，序列化报告写 null。特征/M2/HGB原实现不改：给特征函数不同四元组视图，将目标区间传给使用原始行保留序列的遗忘函数。两个方向均评测。

主测试 Q_D 删除与 D 完全相同四元组的所有测试行，其他行的重复权重保留。完整测试指标并列。两方向同时间点过滤用原全量 train/valid/test，绝不因为排除测试行就删过滤答案。to_skip 的 uint64 索引转换为 Python int/int64。

## 模型、校准和 Tier 1

从0515 v2原训练引擎/已固定tkbc代码复制，TNTComplEx rank128、emb_reg0.001、time_reg1、fresh Adagrad lr0.1、batch1000、50 epoch、每5 epoch valid选best、结束对best仅做一次test。原配方是固定50轮，没有额外早停；不新增训练超参或改模型。原模型和所有重训同一配方。

原模型seed0一次。calib_event/calib_pattern各重训seed0一次；K1逐事实sd设0、p标签mu<=0。原五折按三元组分组交叉拟合，sigma_hat仍为n_R三层的交叉拟合残差标准差，M2/HGB设置不改。K1无跨重训噪声底，不硬算。

Tier 1固定lr0.01、z0.35、tau0.8、lambda_R1、lambda_KL5、margin0.1、400步上限、每25步原区间停止、batch1000、check128、fresh Adagrad。event_0.01从相同原模型及种子0起点做三次计时重复，不把它们解释为三个原模型种子。

u=preprocessing+实际更新和区间检查，三次取中位；共享模型/数据加载及测试评测在请求计时之外。preprocessing包含D读取、原始R构造、逻辑特征与预测区间。T=两个完整校准重训的纯训练时间中位，f=K1校准特征与预测器拟合时间。B_C=(C*T+f)/(T-u)，C=2实测预算、C=10数量情景外推；并非测了K5拟合。完整配方训练+valid+最终test同时报告，检查点IO及启动开销另列，预测只用纯训练T。

G-U1 用相同Q_D上“遗忘后−原模型”，先各取绝对值再平均，<=0.01。报告和论文称相对原模型。

## Tier 1b 条件和 dev

仅当成功完成的T<=14400秒启动Tier 1b；否则报告原因且G3–G5为无法判定。未完成/失败时间不能代替T。阈值事先固定，不据结果调整。

不存在既有GDELT dev参考，触发后补dev seed0重训一次K1并计入成本。event_0.01重训seed0/1/2共K3；仅原模型seed0。Final复用Tier1已冻结K1预测器，不重拟合。其余方法使用相同原模型和dev参照，选可行配置中gap最小，平局按预定网格顺序。可行性为同一dev Q_D上的abs(MRR_U−MRR_dev_retrain_seed0)<=0.01，完整测试另报。这个测试效用约束沿用既有主实验，不用正式event结果选参。

Final：lr{0.001,0.003,0.01,0.03,0.1}；其余设置同Tier1。FT：lr{0.01,0.03,0.1}×steps{20,100,400}。NegGrad+：lr{0.003,0.01}×steps{10,20,50}×w{0.02,0.05,0.1,0.3}。二者调用原CE-only双向fresh Adagrad实现。SSD：alpha{1,10,50}×lambda{0.1,1,5}、fisher_batch_size8，原逐查询梯度平方Fisher及阻尼公式；full Fisher使用全部原始训练行，deleted Fisher使用逻辑D，每个配置共享相同起点缓存，不抽样Fisher。

正式event单原模型×四方法。gap=abs(log r_U−mean(log r_R))，重训标准差ddof1；覆盖、欠/过遗忘与原实现一致。主测试差=MRR_U−mean(K3 MRR_R)，完整测试另列。n_R分0、1–5、6–20、>20；空层null。噪声底：每次event重训对其余两次均值计算留一gap，再平均，亦分层。FT/noise只记录，噪声为0则比值null。不存在可行dev配置则明确跳过对应正式方法，相关预测null，不回退或扩网格。

G3–G5只针对该单原模型event诊断，不并入主表三原种子结果。

## epoch 续训和7200秒限制

每训练任务持有一个作业内latest.pt，包含当前模型、Adagrad、CPU/CUDA/Python/numpy RNG、已完成epoch、待验证标记、best验证状态及必要best参数。不是每epoch累积权重文件。optimizer epoch一完成即原子保存，valid后再保存。valid中断时恢复待验证状态，不重复已提交optimizer epoch。

正常分片软预算6000秒，已完成至少一轮后根据最近epoch预估，在epoch边界结束，下一分片重新准入。7200秒硬上限不变。纯训练只累加成功完成optimizer epoch时间；检查点读写、验证、启动和因硬中断丢弃的部分epoch均不计纯训练，片段墙钟及IO另列。连续三个分片没有完成新epoch才记RESOURCE_LIMIT并停止整个GDELT；任何有效进度重置此计数。模型/优化器/RNG状态保持原训练轨迹，CPU固定种子逐损失与参数完全一致的证据在validation/resume_equivalence.json。

完成最终评测并验证原子commit后，清理latest.pt及未完成tmp，不另存重训/遗忘模型副本。仅原模型best参数保留供后续方法读取。中断任务保留唯一续训状态；只清理本作业下已验证路径。

22个逻辑阶段/17个逻辑GPU阶段/70个配置提交，包含47个dev配置、4个正式方法配置、3个计时重复。若Tier1b不触发，后14阶段只作轻量跳过提交。训练续跑增加实际分片数，不预先承诺固定抢锁次数。

## 排队、预算、缺失和交付

GPU规则见GPU_JOB_RULES.md。探针先做全数据1epoch+全valid+test，外推最大完整配方成本；若超过48小时进入WAITING_BUDGET_APPROVAL，不自动缩K/轮数。无任何GDELT GPU实测前不承诺小时数。探针、校准、dev及event重训全部可续训，GPU单片上限保持7200秒。

source_audit记录每个外部读取路径和SHA，源码来源与修改映射见provenance。原始处理器只在内存省略未使用pkg_resources导入，处理函数不改；优先复用已处理数据，不联网。运行前冻结预测、配置、代码清单，运行时冻结实际来源SHA。

data_statistics记录各split总行数/不同四元组/重复行，以及各请求逻辑删除数、原始删除行数、对应重复行数、排除测试行数、保留行数和测试总数。deletions下附池数量、分箱、约束和重叠审计。summary含timing、utility、tier1b、dev、by_n_R、noise_floor、training_costs、selection、predictions、数据统计及中英文结论。report.zip仅汇总；完整逐事实CSV在配置提交目录，可单独取回。失败、缺失、空层写null，不补0。
