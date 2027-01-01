# 从现在到无人值守前向：步骤与命令

依据：

- 2026-10-25 审计（固定提交 eca36e3）的工作包 B / C / D。
- 复审（固定提交 21cd90b）的三个放行边界与 2026-10-30 用户决定。

规则：

- 每一步写明谁做、用什么命令、产出什么证据。任何一步没通过就停在那里，不跳步。
- `go_no_go.py` 分别给出四个结论：人工联调 / 正式未验证纸交易 / 无人值守 / verified_active。前三个只有"No-Go"或"可提交你做最后决定"；第四个只说满足 / 不满足。**工具永远不给 Go**，启动由你决定。

## 1. 代码（你）

代码核对（2026-11-19）：正式收益修订的核对确认与审计链已在当前工作区实现；执行异常、实际费用和现场数据仍需核对。巡检记录存在、新鲜度、交易时段和亏损基线的检查已实现，真实 OpenD 与停机恢复仍需现场验证。代码身份逐次核对 HEAD、Git 可见的工作区改动及忽略的应用源码，部署依赖、应用目录以外的代码和进程内已加载代码的一致性仍需验证。固定提交与现场证据齐备后再执行各级放行判断。

2026-12-08 对 `C:\QuantAgentData\alphas.db` 的历史核对：运行策略 #1 状态为 active，规格哈希为空，us_broad_large 研究边界待登记，正式前向记录为 0 天。因子表沿用旧 ic_ir 列，#1、#2 保留原值，#3–#10 保留原始 0。写回按第 4 步核对。

人工联调许可若绑定 `+dirty`，后续工作区改动仍沿用这个标记；现场联调按固定提交和干净工作区准备。

1. 固定部署提交。用部署服务的同一个解释器运行核对单，逐项核对已安装依赖与 requirements.lock 的版本。Go/No-Go 记录完整 HEAD，按运行许可的代码身份检查工作区，并逐字核对许可版本。工作区有改动或版本读取失败时，固定提交检查列为阻断项。
2. 隔离全量回归：`py -3.12 backend/tools/env/isolated_test_env.py stage`，再 `... run -- -q`。

**固定版本核对（2026-12-10）**：`1ceb877e571e91a50fe3e9a2fcd84c7d8025fad6` 与远端 main 一致。[CI #48038000652](https://github.com/Kevin-Hou422/Quant-Agent/actions/runs/48038000652) 的锁定依赖后端、最新依赖后端与前端作业均通过。预检解释器 `C:\QuantAgentEnv\lock-test\venv\Scripts\python.exe`（Python 3.12.10）通过依赖锁核对。现场按实际部署提交、服务解释器及运行用户复核。

历史核对库证据目录为 `C:\QuantAgentEnv\preflight-20261210`。`go_no_go.json` 记录固定版本的四项结论：人工联调、正式纸交易和无人值守均为 No-Go，策略验证条件待满足。人工联调的两项阻断为验收与正式执行库的隔离凭据、部署执行模式。该报告对应上述提交；下一次部署按届时的干净提交重新生成核对单。

**部署解释器（2026-12-10）**：`venv\forward-python.txt` 记录本项目选用的解释器绝对路径；手动启动与登录任务共用启动脚本。当前路径为 `C:\QuantAgentEnv\forward-deploy\2b4f049d-py312\venv\Scripts\python.exe`，Python 3.12.10。104 项锁定版本逐项通过，`pip check` 通过。以下命令中的 `python` 均指 `scripts\start_forward.ps1 -ShowPython` 返回的解释器。更新依赖锁时先验证新环境，再切换本机路径。回退时恢复原路径配置，并在放行前重新核验依赖。

## 2. 停写快照（你停写，我核对）

见 `docs/STOP_WRITE_SNAPSHOT.md`：停服务和调度 → 只读副本 → 产品备份。产品备份的清单要 `cross_item_consistent: true` → 真实快照的恢复演练。

2026-12-10 部署产品备份及联合恢复通过。本次备份使用的解释器为仓库 `venv\Scripts\python.exe`，工作目录为 `backend`。实际主库、调度库、PIT 均位于 `%LOCALAPPDATA%\QuantAgent`。快照 `snap-20261210T100447Z` 经停写窗口及恢复核对，覆盖主库 17 张表、调度库 5 个作业、PIT 1 个文件。证据见 `product-restore/joint_verification.json`。部署放行单 `product-restore/deployment_readiness.json` 中最近备份通过，服务解释器的依赖版本与锁文件存在差异，执行模式为 `off`。环境切换后的部署核对见 `deployment-research/readiness.json`。

## 3. 研究边界（我出报告，你定、你登记）

```
python tools\research\research_boundary_report.py --db <部署主库路径> ^
    --assume us_broad_large=2021-01-04 --data-end <数据末日> ^
    --candidate <候选> ... --artifacts <各预演目录> --out <报告>
python tools\research\register_research_boundary.py --db <部署主库路径> ^
    --dataset us_broad_large --test-start next-session --actor <你> --reason "未来窗口"        # 先预演
... --confirm                                                                                # 再写库（先做第 2 步）
```

- 未来窗口用 `next-session`：在**写库那一刻**按交易所日历算"登记日之后的下一个交易日"，不要照抄报告里的日期。
- 冻结日期不能清洗已经看过的数据。

2026-12-10 部署库副本预演：`us_broad_large` 由空记录变为新增 1 行；当日美东日期对应的 `next-session` 为 2026-12-11。演练库已有表结构，其余表内容摘要一致。部署库报告的已知或推定曝光下界为 2026-09-04，合并历史核对库资料后的下界为 2026-10-09。正式登记采用签核当日重新计算的交易日、实际操作人及登记理由。见 `deployment-research/boundary.json` 与 `signoff.json`（同目录）。

2026-12-12 部署主库登记完成。登记时美东日期为 2026-12-11，`next-session` 对应 2026-12-14。登记人 `Kevin-Hou422`，理由为“预登记未来未见 Test 窗口”。前后副本均通过 SQLite 完整性检查。`frozen_boundaries` 补齐 `actor`、`reason` 两列并新增 1 行，其余表结构与内容一致，部署核对单的研究边界项通过。回执与恢复副本路径见 `C:\QuantAgentEnv\preflight-20261212\momentum\registered.json`。

## 4. IC 字段写回预演（我在副本上做，你确认后才写活库）

```
python tools\research\factor_metrics_dry_run.py writeback-plan --copy <快照>\restored\alphas.db --out <新的空目录> ^
    [--reevaluation <dry-run 报告>]
```

- **纠错**和**重评估**是两份分开的变更集，修订记录分别是 `metric_fix` 和 `metric_reeval`。
- 重评估只有在价格源是 moomoo、且边界已登记时才可执行。
- 预演会在副本上执行写回、核对、逻辑回滚、整库回滚，并输出写回活库的步骤。

2026-12-10 历史核对库 `C:\QuantAgentData\alphas.db` 的副本纠错预演通过，差异见 `ic/writeback_plan.json`。#1、#2 的旧值移入 `ic_mean`，保留来源信息缺失标记；#3–#10 的 IC 两列置空并标记为从未评估。共写入 10 条 `metric_fix` 修订，其他表内容核对通过，逻辑及整库回滚通过。部署库 1,030 条记录中，1,029 条已退役、1 条为候选；旧 IC 值含 277 个零。全部按旧口径未知保留，数值改写和修订记录均为 0 条。仅在演练库补 `ic_mean`、`ic_metrics` 两列；逻辑回滚与整库恢复通过。逐行明细见 `deployment-research/ic/writeback_plan.json`。

## 5. 重提案（OpenD 开着，正式价格源 moomoo）

1. 部署库的动量候选按表达式走因子研究及准入流程。已有 paper 因子或旧 active 策略的库可在副本用 `python tools\research\reproposal_rehearsal.py --copy <副本> --end 2026-12-11` 复演本轮窗口。
2. 2026-12-20 登记前快照中策略配置为 0 份。历史核对库中的 12 个月动量（#4）与低成交量（#9）按 DSL 和来源映射；部署库中同编号两行为其他表达式且均已退役，按 1,030 条记录、299 个不同 DSL 比对，两条原表达式的文本和语法树匹配数均为 0。低成交量的三种负号改写也已核对。两条表达式均通过现行提案校验，见 `deployment-research/candidates.json`、`deployment-research/signoff.json`。以动量为初始候选、低成交量为影子候选，按登记后的研究流程生成部署库自身的记录，再核对并批准可执行规格。
3. 在副本核对模拟委托表 `paper_sim_orders` 随模拟持仓和净值一同写入与恢复。保真度报告按冻结决策日归集；历史账本缺委托出处时，该单列入缺少匹配的数量。
4. 完成第 6 步现场验收、撤单清仓与基线确认后，由你安排进入 paper_running（未验证）及正式前向启动。
5. 2026-12-12 通过部署解释器请求 `us_broad_large` 的 moomoo 日线，95 只股票，请求区间为 2023-01-01 至 2026-12-11。本机 OpenD 行情端口 `127.0.0.1:11111` 连接超时。2026-12-20 接通后在登记后的副本上评估 `rank(ts_delta(log(close),252))`，结果见下表。`rank((-ts_mean(volume,20)))` 单列影子观察。两份历史 B 级结果属原 yfinance 预演。取数回执见 `C:\QuantAgentEnv\preflight-20261212\momentum\moomoo-request.json`。

**部署预演（2026-12-20）**

在 `backend` 下使用部署解释器，停写窗口内取副本。每轮指定主库目录外的新目录。

```
python -m tools.research.momentum_preview --out <新目录>
```

- `preview.json` 记录快照与恢复核对，`research.db` 存放本轮候选和试验计数。研究数据源固定为 moomoo，按交易所日历取至 Test 起点前一交易日，核对股票池、日历和行情健康度。
- 本轮交易日历共 990 日，选择段 970 日（2023-01-03 至 2026-11-12），其后为 20 日隔离期。Test 行情 0 行，登记起点保留 2026-12-14。因子门与组合门分别记录，组合仅含 12 个月动量，低成交量单列观察。
- `momentum_preview.json` 收录输入摘要、研究窗口、因子门、策略各门、评级及副本规格。预演哈希对应副本的候选编号和账户配置。正式提案须核对因子准入、部署库成分编号、专用 SIMULATE 账户及运行参数，按最终规格重新计算并提交审批。
- 合成行情预演及首次连接记录见 `C:\QuantAgentEnv\preflight-20261220\momentum` 下的 `calendar-after.json`、`synthetic-check.json`、`moomoo-request.json`。同日登录后完成 moomoo 真实行情评估。
- 产品快照 `snap-20261220T135605Z` 联合恢复通过。该快照的 PIT 文件属于 `us_tech_large`。`us_broad_large` 首轮回填归入回放，完整面板与增量核对见第 6 节。备份复核后的放行单见 `readiness-after-backup.json`。

**moomoo 初评（2026-12-20，`97b0759`）**

OpenD 行情服务 `server_ver=1010`，SDK `10.11.7108`。前复权日线覆盖 95 只股票，原始开高低收及成交量与研究面板逐项一致，行情健康度 1.0000。选择段含 IS 708 日与 Validate 242 日。工作副本追加动量试验 1 次，全局试验数 39。Test 曝光 0 次，部署主库文件指纹与冻结副本一致。

| 检查项 | 核对结果 | 结论 |
|---|---|---|
| 研究边界、表达式、基本面政策与质量 | 登记起点 2026-12-14，表达式符合 v1 规则，基本面字段 0 个 | 通过 |
| 因子门 | 5 折 OOS 夏普依次为 0.0000、−0.6918、0.0628、0.3754、−0.0866。DSR 0.0343，夏普 t 值 0.3587 | 保留 `candidate` |
| 冻结规格门 | 选择段净夏普 1.2574，5 段夏普依次为 0.0000、2.0809、0.4580、2.7047、1.2781。DSR 0.5822，夏普 t 值 2.4669 | 低于门槛 |
| 流程滚动前推门 | 单因子权重固定为 1，流程与冻结规格共用同一收益序列，统计量相同 | 低于门槛 |
| 实验评级与提案 | 组合评级 B，`paper_entry.allowed=true`。常规提案池 0 份，部署库策略配置 0 份 | 实验草案见下文 |

- **有效样本**：各折或各段要求夏普 > 0，DSR > 0.90，夏普 t 值 ≥ 3。因子首折预热后有效 34 日，低于 60 日下限，原始夏普为空，汇总按 0 计。第二、五折夏普为负。组合首段 194 日全部处于预热期。首个信号日为 2024-01-04，首个模拟持仓日为 2024-01-05。
- **预热敏感性**：从首个信号日起单列 718 日，五段夏普均为正，总夏普 1.4628，DSR 0.5800，夏普 t 值 2.4692。此项仅作诊断，主表保留原始评分。下方复评采用统一评分窗口，分列预热、有效观测和短样本缺值。
- **组合重放**：970 日选择段扣费后累计收益 44.66%，复合年化收益 10.04%，最大回撤 11.25%（2025-02-19 至 2025-04-08）。716 个有效截面的 Rank IC 均值 0.02093，日频 IC-IR 0.08815。逐日目标总敞口峰值 100%，单股峰值 3.7954%，行业峰值 30%。
- **副本规格 v4**：`us_broad_large`，股票池摘要 `2fbbd5feaaf525a1`。副本 #1031 为 12 个月动量，`ic_weighted` 单因子权重 100%。低成交量仅作影子观察。资金 10,000 美元，只做多，截面 5% / 95% 缩尾，额外延迟与衰减均为 0，免交易带 `0.0054253706`。总敞口与净敞口上限各 100%，单股 10%，行业 30%，目标波动关闭，最大回撤 20%，日亏 5%。
- **执行参数**：`moomoo_us`、FUTUINC，进程内采用本次查询返回的美股股票 SIMULATE 账户。时钟 c2，T 日收盘冻结目标，T+1 按限价与整股规则模拟成交。UTC 21:30 提交、22:45 重试，常规时段 DAY 单。常规与清仓限价带分别为 50、500 bp，购买力受限时按比例缩减买单。
- **副本 `spec_hash`**：`0f1432236152c8a5e60dd9adcf76d018222a0b49907cc44484220573fec1a432`。重放计算值、评估哈希与规格哈希一致。常规因子按 `validated → paper` 办理。首轮动量走下列单份策略实验准入流程。
- **证据**：`C:\QuantAgentEnv\preflight-20261220\momentum\moomoo-real\run1` 下的 `preview.json`、`momentum_preview.json`、`metrics.json`、`gate_checks.json`、`source_check.json`。部署解释器隔离回归 208 项通过，含 OpenD 实际行情取数，见上级目录 `regression.txt`。

**研究门复评（2026-12-20，基线 `482685e`）**

沿用初评冻结副本及 moomoo 面板，选择段数据摘要 `d64bdd915264ea51367cee0ffcad154713ecbde72f4350ee3e19876b159518bb`，全局试验数 39，副本规格及 `spec_hash` 与初评一致。选择段内复评，Test 曝光 0 次。

| 研究门 | 初评 | 复评 | 判定 |
|---|---|---|---|
| 因子门 | 汇总 5 折，首折有效 34 日，2 折夏普为正 | 5 折均有效，3 折夏普为正。最差 −1.3851，均值 0.2327，DSR 0.0343，夏普 t 值 0.3587 | 保留候选 |
| 冻结规格门 | 970 日，4/5 段为正，夏普 1.2574 | 718 日，5/5 段为正，夏普 1.4628，DSR 0.5800，夏普 t 值 2.4692 | DSR、t 值低于门槛 |
| 单因子流程门 | 沿用冻结组合收益，夏普 1.2574 | 575 日，4/5 折为正，夏普 1.1958，DSR 0.3358，夏普 t 值 1.8063 | 第五折夏普为负，DSR、t 值低于门槛 |

**评分窗口**：252 日历史用于特征预热，自 2024-01-04 首个有效信号日起保留全部收益行，含空仓和零收益日。滚动前推采用扩展训练窗口，首折训练期为 120 日加 3 日余数，隔离期 20 日，样本外每折 115 日。隔离期价量按日期连续用于特征预热。样本外夏普采用 60 日有效观测下限，短样本保留空值，汇总列示有效折数，因子门要求 5 折均有效。

| 折次 | 训练截止 | 样本外区间 | 因子夏普 | 组合夏普 | 免交易带 |
|---|---|---|---:|---:|---:|
| 1 | 2024-07-01 | 2024-07-31 至 2025-01-14 | 1.2845 | 1.3578 | 0.4190% |
| 2 | 2024-12-12 | 2025-01-15 至 2025-07-01 | −0.7739 | 0.7387 | 0.4140% |
| 3 | 2025-06-02 | 2025-07-02 至 2025-12-12 | 0.2764 | 1.5517 | 0.3872% |
| 4 | 2025-11-13 | 2025-12-15 至 2026-06-01 | 1.7617 | 2.8832 | 0.4960% |
| 5 | 2026-05-01 | 2026-06-02 至 2026-11-12 | −1.3851 | −0.6036 | 0.4668% |

**D16 等权比较**：固定 95 只股票，按 b2 规则使用复权收盘价，每日收盘等权再平衡。策略按整股、限价与交易成本计算净收益，等权指数采用理论满仓收益。每段首日收盘同步归一，前推结果按折链接。累计差额按两条累计收益相减，以未舍入值计算。

| 口径 | 区间 | 策略累计 | 等权累计 | 差额（百分点） | 策略 / 等权复合年化 | 策略 / 等权最大回撤 |
|---|---|---:|---:|---:|---:|---:|
| 初评全段（含预热） | 2023-01-03 至 2026-11-12 | 44.66% | 100.87% | −56.21 | 10.04% / 19.82% | 11.25% / 15.57% |
| 冻结规格 | 2024-01-04 至 2026-11-12 | 44.66% | 65.28% | −20.62 | 13.80% / 19.24% | 11.25% / 15.57% |
| 流程样本外 | 2024-07-31 至 2026-11-12 | 26.96% | 40.82% | −13.87 | 11.02% / 16.18% | 11.20% / 15.57% |

**单因子流程**：动量权重固定为 100%，每折根据训练期估算成本和免交易带，初始持仓与免交易带记忆同步归零。冻结规格门按原规格评分，流程门单列执行参数的历史前推结果。两者均属选择段研究证据。实验评级 B，副本 #1031 保留 `candidate`。低成交量单列影子观察。正式提案按因子准入和部署审批顺序办理。

**复核证据**：`C:\QuantAgentEnv\preflight-20261220\momentum\moomoo-real\run3` 下的 `momentum_preview.json`、`verified.json`。按各折截止日截取历史，复算信号、成交与净值。等权基准按 b2 逐日重算，核对累计收益、年化收益、最大回撤与夏普。

**实验准入与正式提案（2026-12-21，基线 `033d935`）**

首轮范围为 `us_broad_large`、moomoo 美股、专用 SIMULATE 账户、单因子只做多、`ic_weighted`。准入依据为完整五折因子评估、冻结规格门和流程门、人工登记边界、基本面政策与质量、表达式凭据、实验模式及 B 级评级。准入对象为策略 ID、候选编号、表达式和完整规格。原始研究门、比较基准、输入摘要、验证设计与评估哈希随策略留档。常规因子审批沿用 `candidate → validated → paper`。

| 环节 | 状态 | 核对项 |
|---|---|---|
| 登记实验草案 | `pending_admit` | 本机受信预演文件及两份 SHA-256、账户与部署参数、候选编号、试验总数 |
| 准入实验因子并提案 | `pending_admit → proposed` | 按用户授权核对严格门原值、等权比较、执行规格及验证设计。动量保留 `candidate` |
| 批准 | `proposed → approved` | 按单份策略单独办理批准。前两种待审状态均可转入 `rejected` |
| 工程联调 | `approved → integration` | 现场验收和人工许可见第 6 节。联调阶段正式天数为 0 |
| 开始纸交易 | `integration → paper_running` | 用户确认收尾、基线与运行许可后操作。实验组合自此存档信号。正式起点另行登记 |
| 申请验证 | `paper_running → verified_active` | 本规格预登记后同策略、同哈希的 forward 样本。至少 60 日，IC 均值 > 0，独立同分布与 Newey-West 两种 t 值的较小值 > 2 |

1. 部署写入前由用户确认专用账户、差异与预演摘要。停写服务及调度，保留产品快照，复核恢复结果。部署使用 `EXECUTION_MODE=off`，核对 `MOOMOO_TRD_ACC_ID` 与预演账户。归档文件仅取自本机受控预演目录。
2. 在 `backend` 使用部署解释器运行 `python -m tools.research.propose_experiment --report <momentum_preview.json> --report-sha256 <复核的文件摘要> --spec-hash <复核的规格摘要>`。登记、兼容列、试验计数与候选共用一个 SQLite 事务。编号、部署或研究依据发生变化时重新预演并提交差异。
3. 逐表核对后按用户授权办理准入及批准。各步提交操作人、理由和完整 `spec_hash`。决策谱系按步骤保存。登记异常按原事务回滚，提交后整库回退按停写快照恢复步骤办理。

**百万美元执行规格（2026-12-30）**　复用 #1031。副本 #2 仅调整 `aum` 至 1,000,000 美元，规格 `dde8c18e1979ac9d8f8c44b9be4504b933a4ebd86360deeda40e47a1756c18d7`，执行合同 `bae1d3c68db2544a`。严格门与等权比较见[实验协议 §4](FORWARD_EXPERIMENT.md)。预演在 `C:\QuantAgentEnv\preflight-20261230\million`，草案库 `draft.db`，联调副本 `integration-104519`。仅三张表有增量，见[快照核对](STOP_WRITE_SNAPSHOT.md)。联调副本预检通过 21/21，内存调度器注册 11 项，含资金对照、影子实验及每日备份。定版登记见下。

**部署登记与审批（2026-12-30）**　[CI #93](https://github.com/Kevin-Hou422/Quant-Agent/actions/runs/52736279930) 固定提交 `f15114644ba21f987328716603378309599c23af`，目录 `C:\QuantAgentEnv\preflight-20261230\field-f151146`。复算文件 `baseline/million-preview.json` 的 SHA-256 为 `382f8c6b2c152091aada86a9cb35a9277387bab00fbb1ec7123f06a16484beda`。核对代码版本、验证设计登记时间及其摘要，独立复算见 `baseline/audit.json`。北京时间 20:58:51，#2 依次完成 `admit`、`approve`。两条审批记录绑定同一规格和受托操作人。策略 #1、#2 均为 `approved`，运行槽位空闲。审批回执见 `registration.json`。

部署切片 `PAPER_AUM=1000000`，资金对照父策略 `AUM_PAIR_STRATEGY_ID=2`。执行模式 `off`，影子与资金对照起点留空。正式配置的放行单见 `readiness.json`。独立验收进程使用 `moomoo_paper`，批准状态预检 20/21，待核对运行槽位。恢复副本进入 `integration` 后通过 21/21，11 项内存作业含资金对照、影子实验与每日备份。

**副本差异**：`alpha_records` 追加 `clock_version`、`ic_mean`、`ic_metrics`，1,030 条旧记录原字段一致，新增 #1031 动量候选。`alpha_ic_history` 追加 `clock_version`，`paper_fills` 追加 `traded_weight`、`unfilled_weight`。`trial_ledger` 从 38 到 39，`trial_runs` 新增 1 条。`strategy_configs` 新增 #1，状态 `pending_admit`，审批记录 0 条。Test 曝光 0 次。其余表核对一致。

**副本验收**：`C:\QuantAgentEnv\preflight-20261220\momentum\moomoo-real\run4` 下的 `momentum_preview.json` 文件摘要为 `40702dc9bfbe605c7e35abaa69667f12e5ef10b0cf0871652c11efa972352275`，执行规格哈希与上表一致。待准入副本 `proposal.db`，逐表差异 `delta.json`。单独保留完成实验准入的 `proposed.db`，策略 #1 为 `proposed`，批准记录 0 条，复核材料见 `review.json`。预演时的部署参数差异为 `execution.account_id`，登记时已绑定专用账户。独立演练副本 `acceptance.db`，流程回执 `acceptance.json`。组合按 #1031 处理 970 日，同窗重跑新增 0 日。越级、重复准入、哈希偏差、联合批准启动与证据不足均返回 409。登记前部署库含 1,030 条因子、0 份策略。

**回归验收**：部署解释器分组执行 40 个业务测试文件与 3 个项目约束测试文件，去重后 668 项通过。前端类型检查、生产构建及 142 项测试通过。变异复核覆盖本批新增 106 点。回执见 `moomoo-real` 下的 `exp-queue-final.txt`、`exp-scope-final-0.txt` 至 `exp-scope-final-2.txt`、`exp-meta-final.txt` 和 `expmut3/results.json`。部署按提交后的固定版本复核预演档案、研究结论及执行规格。

**部署主库登记（2026-12-21，`96b8b36`）**

[CI #85](https://github.com/Kevin-Hou422/Quant-Agent/actions/runs/50778952167) 的锁定依赖、最新依赖及前端作业全部通过。固定版本沿用同一份行情复评，更新输入与策略的代码版本、验证设计登记时间和设计摘要。登记时间为 2026-12-21 10:18:47 UTC。因子门、策略各门、等权比较及完整执行规格与上一轮一致。

| 项目 | 部署结果 |
|---|---|
| 账户及执行 | OpenD 复核 FUTUINC、US、SIMULATE、ACTIVE。已绑定专用账户，`EXECUTION_MODE=off` |
| 主库 | 与上述六表差异一致。1,031 条因子中 1,029 条退役、2 条候选。#1031 保持 `candidate`，全局试验 39 次，Test 曝光 0 次 |
| 草案 | #1 `momentum-experiment`，B 级，`pending_admit`。审批 0 条，运行策略 0 份。登记后恢复副本的待审批列表及详情接口均返回 200 |
| `spec_hash` | `0f1432236152c8a5e60dd9adcf76d018222a0b49907cc44484220573fec1a432` |
| 预演文件 SHA-256 | `2d92361d25fd0c52eccb465ffa7d6776bc7be73ca4cba5fdcc1f940c84d97cf2` |

**部署审批（2026-12-23，`c448745`）**：本机调度停止，`EXECUTION_MODE=off`。经授权通过 `POST /api/strategies/1/admit` 和 `POST /api/strategies/1/approve` 分别办理准入和批准。两次请求均提交完整 `spec_hash`、操作人、独立理由及 `activate=false`。主库及详情接口的审批谱系一致。

| UTC | 决策 | 状态 |
|---|---|---|
| 11:39:04.287326 | `admit` | `pending_admit → proposed` |
| 11:39:04.469091 | `approve` | `proposed → approved` |

审批窗口内 `strategy_configs` 仅 #1 的状态变化，`strategy_decisions` 新增 2 行。待审 0 份，运行 0 份。部署规格、评估摘要与登记摘要一致。#1031 保留 `candidate`，组合评级 B，严格门原值与 39 次试验记录沿用登记档案。审批后独立副本直接启动与错误哈希联调均返回 409，按批准规格进入 `integration` 返回 200。联调权限为模拟交易，正式证据及天数均为 0。

**登记证据目录（2026-12-21）**：`C:\QuantAgentEnv\preflight-20261221\registration-96b8b36`。登记回执 `registration.json`，CI 记录 `ci.json`，固定版本档案 `rehearsal/momentum_preview.json`，联合恢复记录 `before/verified.json`、`after/verified.json`。

## 6. 现场验收（你操作，脚本记证据）

现场按 `docs/OPEND_FIELD_ACCEPTANCE.md` 执行。阶段 A 以验收库记录八个场景，核对 R1 / R6 / R8、断线恢复及券商终态。清仓撤单、撤销验收许可并重记基线后，阶段 B 在正式执行库另签人工许可，按原规格进入工程联调。

**部署核对（2026-12-23）**：证据目录 `C:\QuantAgentEnv\preflight-20261223\opend-c448745`。固定版本 `c448745` 的 [CI #86](https://github.com/Kevin-Hou422/Quant-Agent/actions/runs/51319033021) 三项通过。部署解释器隔离回归 27 份测试文件、569 项通过。审批回执 `approval.json`，联调谱系 `rehearsal/api.json`。

| 项目 | 核对结果 |
|---|---|
| OpenD | `server_ver=1010`，SDK `10.11.7108`，FUTUINC 美股股票 SIMULATE 账户有效。现金与 `us_cash` 一致，现金及购买力覆盖 10,000 美元切片。持仓、在途及近 7 日订单均为 0。对账结果 `baseline` |
| 行情 | moomoo 盘前独立报价抽查 AAPL、MSFT。隔离 PIT 自 2023-01-03 至 2026-12-22 回填 997 日，95 只股票最近 253 日有效收盘齐全，健康分 1.0。以首 996 日为底追加 1 日，8 个字段与完整面板一致，重复摄取 `no_new_bar`，文件摘要一致。见 `ingest/warmup.json`、`delta/match.json` |
| 部署保障 | 盘中巡检 60 秒，接电合盖保持运行。桌面测试经现场确认，告警通道就绪。部署产品快照 `snap-20261223T114902Z` 联合恢复通过。实际启动、锁屏与重启分别取证 |
| 部署配置 | `configured/preflight.json` 使用审批后副本及部署参数，19/21。执行模式 `off`，策略 `approved`。审批后端及调度已停止。`readiness-deployment.json` 的正式纸交易与无人值守结论均为 No-Go |
| 工程联调副本 | `final-rehearsal/preflight.json` 使用 `integration`、进程内 `moomoo_paper` 与真实 OpenD，21/21。内存调度器注册 9 项任务，保持停止。`readiness-supervised-plan.json` 的人工监督准备项阻塞数为 0 |
| 验收证据 | `baseline/assessment.json` 按已批准合同核对基线，八场景待覆盖。`field/acceptance.db` 为独立空验收库。固定验收版本后按该版本重取首条快照、签发监督许可，现场记录单独存入 `field/simulate_acceptance.jsonl` |

**现场准备复核（2026-12-25）**：基线 `681d225`，证据目录 `C:\QuantAgentEnv\preflight-20261225\field-681d225`。部署 #1 的 `admit`、`approve` 与当前规格一致。正式库订单、成交、执行快照及 Test 曝光各 0 条。

| 项目 | 核对结果 |
|---|---|
| 账户与隔离 | 专用 SIMULATE 账户空仓、在途 0 张。`after/isolation.json` 记录验收对账的日损益落在独立执行库，部署副本摘要保持一致。`after/previews.json` 记录 AAPL、MSFT 整股预演 |
| 摄取 | 从 12 月 22 日的 997 日面板增量摄取，复权重建后截至 12 月 24 日共 999 日，95 只股票最近 253 日收盘齐全，健康分 1.0。重复摄取返回 `no_new_bar`，文件摘要一致。见 `ingest-fixed/ingestion.json`、`ingest-fixed/warmup.json` |
| 工程联调 | `rehearsal/result.json`、`rehearsal/preflight.json` 记录恢复副本按原哈希进入 `integration`，真实 OpenD 预检 21/21，休市巡检 `outside_session`，调度保持停止 |
| 部署 | `readiness.json` 记录人工联调 No-Go，待固定验收提交及按阶段切换执行模式。部署维持 `approved`、`off`，八场景 0/8。正式库的首次摄取、运行许可与盘中取证按现场操作单办理 |

**正式起点前的复核（2026-12-28）**

- [x] 12 月 28 日 20:59（北京时间）更新产品快照 `snap-20261228T125910759484Z`，主库、调度库与 PIT [联合恢复通过](STOP_WRITE_SNAPSHOT.md)。

[CI #91](https://github.com/Kevin-Hou422/Quant-Agent/actions/runs/52305863189) 的三项检查通过。固定提交 `29e7319d0701`，执行合同 `536148f5f3888689`。验收副本按 `approved` 和进程内纸交易配置预检 20/21，券商侧全部通过，运行策略槽位留待工程联调。12 月 25 日的 21/21 使用 `integration` 演练副本。

- [x] 核对输入异常及现场账户。固定提交通过 1/8，券商委托、成交和在途均为 0。原始证据及检查点见[现场操作单 §2](OPEND_FIELD_ACCEPTANCE.md)。
- [x] 12 月 28 日复核部署快照与执行库隔离。按部署配置生成 `readiness.json`，执行模式 `off`，人工联调、正式纸交易及无人值守均为 No-Go。阶段 A 的独立判定见 `checkpoint-01/assessment.json`。
- [x] 新建修订版独立执行库，按同一账户和合同复验输入异常。许可已撤销，首批 5 行证据及验收库副本完成校验。
- [ ] 按百万美元新合同完成八场景与 R1、R6、R8，分列收盘、盘前与盘后行情。

- [x] 验收版本在部署调度库副本上分两次启动，暂停分发。作业数 5 → 9 → 9，巡检间隔 60 秒，补跑截止为下一交易日开盘前 15 分钟。
- [ ] 阶段 B 记录实际启动首拍、巡检心跳、断线恢复和调度补跑结果。
- [ ] 核对账户切片、可信峰值、实持敞口、相邻决策与收益区间。分列 `observed_slice_change`、模型费用、券商费用和净收益。详见[实验协议 §2–3](FORWARD_EXPERIMENT.md)。
- [x] 影子作业完成隔离预演。连续两次启动均保留 9 项任务，试验总数 39 → 48 → 48。影子档案、主库、调度库与 PIT 通过联合恢复，证据见[实验协议 §4](FORWARD_EXPERIMENT.md)。
- [x] 资金规模配对账本完成 22 个决策日的选择段回放。10,000 与 1,000,000 美元两组同日记账，原版执行规格为 10,000 美元。
- [x] 资金观察作业、登记、版本冻结、五项联合恢复、告警与前端对照通过隔离验证。[CI #92](https://github.com/Kevin-Hou422/Quant-Agent/actions/runs/52537721126) 对应前一版 `f990ac0`。
- [x] 12 月 30 日核对原版收盘快照 #4 和次日基线，`checkpoint-03` 共 9 行。百万美元配置完成 6 项限价预演。
- [x] 固定 `f15114644ba2`，核对产品快照、试验增量及百万美元提案摘要，部署库 #2 完成准入与批准。
- [x] 百万美元验收库登记初始现金、持仓及历史委托，首个检查点封存 1 行。
- [x] [CI #94](https://github.com/Kevin-Hou422/Quant-Agent/actions/runs/52798236750) 三项通过。纽约 12 月 31 日固定验收版完成输入异常，现场 1/8。`checkpoint-03` 保存 3 行凭据，许可已撤销。盘中预采样与值班交接见[现场操作单 §2–3](OPEND_FIELD_ACCEPTANCE.md)。
- [x] [CI #95](https://github.com/Kevin-Hou422/Quant-Agent/actions/runs/52997842759) 三项通过。纽约 12 月 31 日收盘快照 #3 状态 `clean`，`trusted_before` 与 `close_snapshot_eligible` 对 1 月 4 日通过。验收目录 `checkpoint-04` 封存 4 行。
- [x] 接电唤醒已启用，核对 1 月 4 日计划任务。[Windows 主机巡检](../OPERATIONS.md)于北京时间 14:03、14:08 连续两次运行成功，采样间隔 301 秒。主机、电源、许可、执行与验收专项回归通过 278 项，非 Windows 分支跳过 1 项。收盘对账、盘前核验、监督委托和持仓行情分别取证。
- [x] [CI #96](https://github.com/Kevin-Hou422/Quant-Agent/actions/runs/53099082989) 三项通过。1 月 1 日退出 OneDrive，归档旧审计依赖及登录设置。主机巡检切换至暂停监测，八组回执核对演练通过。主库、调度库及 PIT 联合备份在副本复验通过。
- [x] 百万美元账户空仓核对、四张限价单预演及只读采集试跑完成。副本预检 20/21，策略 #2 为 `approved`，运行槽位空闲。
- [ ] 1 月 4 日盘前按实际账户复核切片日收益、48 小时备份时效与本机镜像。两轮副本核验后按当班许可复核股数、价格与委托，盘中及收盘后逐笔匹配原始备注、委托号与回报。
- [ ] 1 月 2 日 14:20（北京时间）复核首日连续采样，按 1 月 1 日 16:22 退出客户端前后分段统计内存峰值、采样缺口、重启结果及告警可见性。复查同步配额、异地副本及还原摘要，记录验收范围和回退路径。
- [ ] 核对实际运行策略 #2，按首个正式决策日填入 `AUM_PAIR_START_SESSION`，核对正式首日行情、试验登记、独立作业、账户切片与联合快照。见[实验协议 §4](FORWARD_EXPERIMENT.md)。
- [ ] 正式起点使用 `SHADOW_START_SESSION`，核查 moomoo、`us_broad_large`、备份和调度配置。确认首日新登记 9 个假设、随机对照单列，保存首次产品备份及通知回执。

- [ ] 使用 `shadow_report` 核对首日归档与 T+2 开盘标签，记录应有决策日、漏记、到期缺项、待成熟和各组共同样本数。2026-12-26 已完成 22 日合成窗口复核，记录见[逐日配对复核](FORWARD_EXPERIMENT.md)。

## 7. 运行保障（你）

1. 备份：`python -m app.tasks.backup` 退出码 0，并生成 `last_backup.json`。
2. 通知：`python -m app.tasks.alerts test`，看见后 `confirm`。以下任何一种情况，都要修好后重新做一次 test + confirm 才算就绪：
   - 有告警没写进事件文件（执行库里会记 `alert_channel_fault`）。
   - 有告警结果未知。
   - 事件文件有损坏行。

## 8. 无人值守许可与 Go/No-Go（你签，工具核对）

```
python -m app.tasks.run_permit issue --mode unattended --account <专用账户> --hours 72 ^
    --acceptance-evidence <simulate_acceptance.jsonl> --actor <你> --reason "<…>" ^
    [--waive-uncovered partial_fill_then_cancel="当天没出现部分成交"]
python tools\ops\go_no_go.py --db <部署主库路径> --dataset us_broad_large ^
    --exec-db <正式执行库> --acceptance-exec-db <验收执行库> --evidence <同一份 simulate_acceptance.jsonl> ^
    --backup-dir <备份目录> --alert-events <事件文件> --settings-json <去掉密钥的配置导出> --out go_no_go.json
```

- **签发时**，许可对验收证据逐场景重算，并要求证据与许可一致：
  - 账户（每一行都是这个账户，且是 SIMULATE）。
  - 固定代码版本。
  - 运行中策略规格里的执行合同（aum / execution / submission）。
- Go/No-Go 的配置导出按 JSON 类型填写：盘中巡检开关填布尔值，首轮目标波动填数字 0，`intraday_watchdog_interval_s` 填正整数秒。专用 SIMULATE 账户编号 `moomoo_trd_acc_id` 填正整数。`paper_aum` 填数值 1000000，与策略记录、规格及许可核对。核对单按文件身份核验现存的验收库和正式执行库，按运行许可核验验收账户和有效期，人工监督许可核对单笔上限，无人值守许可核对绑定的运行规格。执行监控页显示已签许可的模式与到期时间，以及盘中巡检最近一拍的核查结果。
- **签发时**，以下情况拒签：失败、未覆盖（除非写明理由豁免）、文件损坏。
- **签发后**，许可绑定这份文件的 sha256。Go/No-Go 只认这一份文件；内容相同的另一份文件也不算。
- **每一轮下单前**，许可都会重新核对以下各项，任何一项失效就停止新增风险并告警：
  - 代码、规格、账户、价格源。
  - 验收证据：哈希没变，并且按此刻的代码 / 规格重算仍然通过。
  - 通知就绪（含告警通道故障）。
  - 备份健康。
  - 盘中巡检的最近一拍：失明、有持仓行情缺失、时间在未来、时区不可判定、缺少亏损基线或心跳过期时停止新增风险。亏损基线核对上一交易日收盘后至本交易日开盘前的采集时间，券商估值实际时点仍需现场核对。盘中检查本交易时段的心跳；休市时核对最近收盘前的心跳，默认容许间隔为巡检周期的三倍且至少 120 秒。首次无记录或收盘前最后一拍过期时，等待下一交易时段的有效巡检。
- 许可最长 7 天，到期要重新核验、续签。核对单里的人工确认项由你填写；全部满足后，由你决定是否启动。

## 停止与回滚

| 要做的事 | 命令 |
|---|---|
| 立刻停止新增风险（保留对账、撤单、全平） | `python -m app.tasks.run_permit revoke --actor <你> --reason "<…>"` |
| 全平并停止调仓 | API `POST /api/execution/kill_switch/arm` → `/confirm`（两步）；验收执行库上用验收脚本 `kill-switch engage` |
| 停调度 | 关后端窗口；`Disable-ScheduledTask -TaskName QuantAgentForward` |
| 回到写回 / 换库之前 | 按 `docs/STOP_WRITE_SNAPSHOT.md` 用写回前的快照整库恢复，由你确认 |
