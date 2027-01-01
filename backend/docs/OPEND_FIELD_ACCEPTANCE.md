# OpenD 现场验收：操作单

依据：复审（固定提交 21cd90b）"六、准备 OpenD 人工验收"。

- 每个场景的逐步命令、判定和结果栏见 `docs/SIMULATE_ACCEPTANCE.md`。本单讲顺序、前提、额外核对和收尾。
- 当天没出现的事件（例如部分成交）记"未覆盖"。不用替身或历史记录冒充现场通过。
- 无人值守许可只认**经过判定的**证据文件：八个场景逐个重算，账户、代码版本、执行合同要一致。
- 未覆盖的场景只能由你在签无人值守许可时写明理由豁免（`--waive-uncovered 场景=理由`）。失败的场景不能豁免。

## 1. 状态机与顺序（联调证据不进正式前向天数）

| 阶段 | 策略状态 | 执行库 | 许可 | 计入正式前向天数 |
|---|---|---|---|---|
| A 现场验收（八场景） | 不涉及策略 | **验收专用执行库**（`--exec-db`） | 验收执行库里的**人工联调许可**（supervised，≤ 24 小时、单笔上限） | 否：订单与证据都在验收库里 |
| B 工程联调（首轮实验必经） | `approved → integration` | 正式执行库 | 正式执行库里的 supervised 许可，每天续签 | 否：integration 的权限就是不计证据、不计正式天数 |
| C 正式但未验证的纸交易 | 实验策略 `integration → paper_running`，常规策略另支持从 `approved` 启动（你批准） | 正式执行库 | supervised 每天续签（人工值守）；或满足条件后签 unattended | 满足正式启动和逐日资格后计入 |
| D 无人值守 | 仍是 `paper_running` | 正式执行库 | unattended（≤ 7 天，到期重新核验、续签） | 满足正式启动和逐日资格后计入 |
| E 已验证 | `paper_running → verified_active`（只能经验证门） | 正式执行库 | 同上 | 满足正式启动和逐日资格后计入 |

要点：

- A 与 C 用的是**同一个专用 SIMULATE 账户**、**不同的执行库**。A 收尾时必须把验收留下的持仓清掉、在途单撤掉（第 6 节）。否则 C 第一次对账会把这些持仓当成基准，混进正式切片。
- 首轮实验策略按 `pending_admit → proposed → approved` 完成准入和批准，依次进入 B、C。B 使用专用 SIMULATE 账户，正式前向天数为 0。常规策略可由 `approved` 直接进入 C。
- integration 转 paper_running 时，持仓是同一策略、同一规格的，延续下去。

## 2. 开始前（你填写）

预检与现场工具使用 `scripts\start_forward.ps1 -ShowPython` 返回的部署解释器。阶段 B、C 的策略记录按本次部署库的策略 ID 与 `spec_hash` 取证。2026-12-21 部署版本 `96b8b36` 绑定 FUTUINC 美股 SIMULATE 账户。2026-12-23 版本 `c448745` 完成 #1 准入及批准，状态 `approved`。专用账户与证券公司纳入规格 `execution`，完整哈希见 `UNATTENDED_START.md` §5。

**现场基线（2026-12-23）**：OpenD `server_ver=1010`，SDK `10.11.7108`，账户状态 ACTIVE。独立执行库对账 `baseline`，空仓、在途单 0 张，历史订单查询正常。盘前抽查 AAPL、MSFT 时间戳。R6 在常规交易时段按持仓逐拍复查。桌面可见确认完成，启动方式、锁屏及重启复核另记。部署开启 60 秒巡检，接电合盖保持运行。

验收前固定干净提交。`baseline` 目录保留准备阶段快照，`field` 目录用于八场景。按验收版本、专用账户与执行合同逐行核对证据。部署库首次摄取时核对 moomoo 实际来源、最新已收盘日及 253 日预热覆盖。

- [ ] 固定代码提交 SHA：`________`。工作区干净，`git status` 无输出。
- [ ] OpenD 版本：`________`（OpenD 窗口"关于"）。
- [ ] SDK 版本：`________`。在后端 venv 里运行：`python -c "import moomoo; print(moomoo.__version__)"`。
- [ ] 部署路径：`________`。Windows 运行用户：`________`。
- [ ] 操作人：`________`。
- [ ] 专用 SIMULATE 账户 id：`________`。必须写明，不用 `MOOMOO_TRD_ACC_ID=0`。
- [ ] 账户基线：现金 `________`、持仓 `________`（最好为空）、近期出入金 `________`。没有不明现金流。
- [ ] 验收执行库路径：`________`；正式执行库路径：`________`。从部署配置取得正式库绝对路径，验收库单独指定。Go/No-Go 核对两份现存文件的身份。
- [ ] 验收切片：`PAPER_AUM=1000000`。单笔上限 `--max-notional 2000`、`--max-qty 5`。
- [ ] 本次进程的环境变量（只在当前 PowerShell 窗口设，不改 `.env`）：
  `$env:EXECUTION_MODE="moomoo_paper"; $env:MOOMOO_TRD_ACC_ID="<id>"; $env:PAPER_AUM="1000000"; $env:PRICE_SOURCE="moomoo"`
- [ ] 调度器没有在跑，后端停着。账户锁整机共用，脚本拿不到锁会报错，不会抢。
- [ ] 券商侧预检通过：`python -m app.tasks.forward preflight`。
- [ ] 签人工联调许可：
  ```
  python -m app.tasks.run_permit issue --mode supervised --exec-db <验收执行库> --account <id> --hours 8 --max-order-notional 2000 --actor <你> --reason "现场验收"
  ```
  每天开工前重签，最长 24 小时。

公共参数：`python tools\ops\simulate_acceptance.py --account <id> --exec-db <验收执行库> --actor <你>`。

**阶段 A 准备复核（2026-12-25）**：基线 `681d225` 通过 CI。专用账户为空仓，近 7 日订单 0 张。验收对账将日损益写入独立执行库。验收调仓与全平的券商备注分别以 `qtR`、`qtF` 开头，正式库保留 `qaR`、`qaF`。证据按原始备注和券商委托号核对。当日八场景 0/8。

**阶段 A 现场记录（2026-12-26 至 27 日）**　[CI #90](https://github.com/Kevin-Hou422/Quant-Agent/actions/runs/51902962552) 三项通过，固定提交 `fc0491f711d0`，执行合同 `536148f5f3888689`。本机目录 `C:\QuantAgentEnv\preflight-20261226\field-fc0491f`。按提交分目录保存独立执行库和原始证据。后续版本以新目录逐项复验。

| 项目 | 现场结果 |
|---|---|
| 连接 | OpenD 1010、SDK 10.11.7108，FUTUINC 美股 SIMULATE 账户 ACTIVE。空仓、在途及近 7 日委托均为 0，现金与前次基线相同，购买力覆盖 10,000 美元切片 |
| 预检 | 主库副本、验收执行库、进程内 `moomoo_paper` 及原通知回执。券商连接层通过，合计 20/21，策略 #1 处于 `approved`。详见 `baseline/preflight-bound.json` |
| 预演 | `baseline/previews.json` 记录七项预演。AAPL、MSFT、NVDA、AMZN、GOOGL、CSCO 各 1 股，INTC 2 股。各班按当时行情复算，熔断续平按实际持仓核对 |
| 判定 | `input_anomaly` 通过，其余七项待取证。三次监督许可的签发和撤销逐一配对。正式库执行模式 `off`，正式前向 0 日 |
| 复核 | `checkpoint-01/evidence.json` 对应 6 行原始记录，SHA-256 为 `9c72716983295081a8e86c10e418cd7ecdee4fe3eca82f8c3b0dcf90e9828159`。同目录保留执行库和证据文件副本。当前部署结论见 `readiness.json` |

**查询限频（2026-12-27）**　[资金](https://openapi.moomoo.com/moomoo-api-doc/en/trade/get-funds.html)、[持仓](https://openapi.moomoo.com/moomoo-api-doc/en/trade/get-position-list.html)、[当日订单](https://openapi.moomoo.com/moomoo-api-doc/en/trade/get-order-list.html)和[历史订单](https://openapi.moomoo.com/moomoo-api-doc/en/trade/get-history-order-list.html)按账户分别计次。前三项采用强制刷新。各接口上限为 30 秒 10 次。本机按 31 秒 9 次预留余量。真实账户连续读取资金 9 次后，本机拦截第 10 次请求，重连后仍受同一窗口约束。等待后恢复查询，首末成功读数间隔 32.71 秒。证据见 `C:\QuantAgentEnv\preflight-20261227\opend-fc0491f\live-reads.json`。

**盘前复核（2026-12-28）**　北京时间 20:59 完成[产品备份与联合恢复](STOP_WRITE_SNAPSHOT.md)。21:20 复核专用账户，现金与基线相同，购买力覆盖 10,000 美元切片，持仓、在途与近 7 日委托均为 0。AAPL、MSFT 盘前报价时间分别为纽约时间 08:20:34、08:20:40。原始 6 行凭据摘要一致。记录见 `C:\QuantAgentEnv\preflight-20261228\field-fc0491f\premarket-check.json`。独立并发测试中，3 个进程共申请 15 次同账户同接口查询，合计放行 9 次。

**阶段 A 复验（2026-12-28）**　[CI #91](https://github.com/Kevin-Hou422/Quant-Agent/actions/runs/52305863189) 三项通过。固定提交 `29e7319d0701`，执行合同 `536148f5f3888689`，本机目录 `C:\QuantAgentEnv\preflight-20261228\field-29e7319`。程序使用 `release\backend`，预检及预演使用 `baseline`，后续场景沿用 `field`。首个检查点保留现场记录前 5 行和验收库副本。

| 项目 | 现场结果 |
|---|---|
| 预检 | 审批记录为 `admit → approve`，规格哈希及运行配置一致。预检 20/21，券商层全部通过。运行策略槽位在阶段 B 核对。最近收盘日为 12 月 24 日，抽查 AAPL、MSFT 日线通过 |
| 预演 | 7 项整股预演通过，INTC 2 股，另 6 只各 1 股。资金查询达到本机额度后等待 31 秒，预演继续完成。全平以实际持仓为准 |
| 输入异常 | GOOGL 1 股，`quote_mismatch`，委托、成交与持仓均为 0。一次监督许可签发及撤销配对。新进程复查及逐项重算通过，现场 1/8 |
| 证据 | `checkpoint-01/evidence.json` 记录前 5 行 SHA-256 `149ba8558519d9eb3a80fd23d7a6c64fcab37ee0dd08ac345a4514c2d6d9d5c3`。后续采样前核对前缀，原件按发生顺序追加 |
| 调度 | 部署调度库副本分两次启动，保持暂停分发，作业数 5 → 9 → 9。巡检间隔 60 秒，12 月 28 日决策的交易首拍为北京时间 29 日 05:30，补跑截止为 29 日 22:15。见 `baseline/restart-1.json` 和 `restart-2.json` |

**时段核对**　纽约时间 09:01、09:02 两次采样中，7 只股票的 `last_price` 均与 12 月 24 日收盘价一致，`update_time` 和 `pre_price` 逐拍变化。详见 `baseline/quote-comparison.json`。按[行情快照字段](https://openapi.moomoo.com/moomoo-api-doc/en/quote/get-market-snapshot.html)分列常规盘、盘前、盘后及买卖盘。R6 在常规交易时段按持仓复核。盘后提交前逐票核对 T 日收盘、盘后行情、实际参考价和偏差，字段归属或时效存疑时暂停该票验收。

**分时段复核（2026-12-28 至 29 日，北京时间）**　22:36、22:37、22:38 取 AAPL、MSFT 三次快照，时间与成交量逐拍前进，按空仓预采样保留。次日 05:31 至 05:32 复核 AAPL、MSFT、NVDA、AMZN，四只股票的 `last_price` 均与 T 日常规盘原始收盘价一致，`update_time` 与 `after_price` 连续变化。四张预演买单各 1 股，限价金额合计 1,229.47 美元。当班有效许可 0 份，实际提交 0 张。记录见 `baseline/open-20261228T143550Z-review.json` 及 `baseline/afterclose-20261228T213130Z-comparison.json`。下一窗口按实际决策日复算价格、股数与时段偏差。

**次日盘前与盘中（2026-12-29，北京时间）**　固定现场版 `29e7319d0701`，对应 [CI #91](https://github.com/Kevin-Hou422/Quant-Agent/actions/runs/52305863189)。22:16 复验 MSFT 1 股 DAY，参考价 463.73 美元，限价 466.04 美元。前一交易日可信快照采于纽约时间 12 月 28 日 09:02:49，日亏基线要求收盘后对账。风控按 `daily_loss_baseline_unavailable` 拦截，券商委托与成交均为 0。22:17 撤销临时监督许可，`checkpoint-02` 封存 8 行原始证据及验收库。证据 SHA-256 为 `2227e893dedae13ca587a014b9ef30467d0a2ef7a1e60728f87fa3268462e33d`，现场通过 1/8。

22:30 至 22:32 连续三次采集 AAPL、MSFT、NVDA、AMZN，四只股票的常规盘时间与成交量均逐拍增加。空仓预采样见 `baseline/open-20261229-3ticks.json`。22:46 账户列表中符合美股股票权限的 ACTIVE 模拟账户 1 个。专用账户券商现金和最大购买力分列，策略以 10,000 美元切片核算股数、日亏及权益。另一个资金规模下的券商执行须独立定版、审批与验收。

**收盘基线（2026-12-30，北京时间）**　05:21 取得纽约时间 12 月 29 日 16:21:04 的可信对账快照 #4。原版 `checkpoint-03` 封存 9 行，SHA-256 `885373cd64c76d146eb51c56016008602c37d86ac5f6f841645445334b83b673`。18:31 在副本复算，`trusted_before` 命中 #4，`close_snapshot_eligible` 通过，12 月 30 日盘前切片日收益 0%。账户空仓，近七日委托、成交及差异均为 0，历史查询完整。

**验收范围**　原版 10,000 美元切片按 1/8 封存。新版按 1,000,000 美元、合同 `bae1d3c68db2544a`、固定提交和同一专用账户新建验收库，八场景从 0/8 起记。账户现金与总资产各 1,000,000 美元，购买力 2,000,000 美元。下单上限按切片、剩余现金和许可共同核定。内部两组见[实验协议 §4](FORWARD_EXPERIMENT.md)。

**盘前预演**　18:41 至 18:42 以 12 月 29 日收盘价和 100 万美元切片核对。限额每张 600 美元、2 股。AAPL、MSFT、NVDA、AMZN 各 1 股，限价分别为 345.11、464.14、140.81、275.35 美元。GOOGL 输入偏移 30% 后 1 股限价 373.07 美元。AMD 两股目标超限，部分成交场景改用 BAC 2 股预演，限价 47.42 美元。账户及行情取自 OpenD，券商提交 0 张。记录见 `C:\QuantAgentEnv\preflight-20261230\million\opend-preview-104108\preview.json`。

**百万美元现场版（2026-12-30，北京时间）**　[CI #93](https://github.com/Kevin-Hou422/Quant-Agent/actions/runs/52736279930) 三项通过。工作目录 `C:\QuantAgentEnv\preflight-20261230\field-f151146`，`release\backend` 固定提交 `f15114644ba2`。部署库 #2 已批准，合同 `bae1d3c68db2544a`。独立进程使用部署解释器和专用 SIMULATE 账户，执行库 `field\acceptance.db`。

| 时点 | 结果 |
|---|---|
| 20:59 | 批准状态副本预检 20/21，券商层全过，运行槽位空闲。AAPL、MSFT 最近已收盘日为 12 月 29 日 |
| 21:00 | 新库对账 `baseline`，现金及资产 1,000,000 美元，持仓和近七日委托为 0。初始快照 #1 采于纽约 08:00:02。首个检查点 `checkpoint-01` 共 1 行，SHA-256 `3592cf3d3d19a0ace34f6d8e165ee57c79f79ca95e716232f02a4fe086566366` |
| 21:01–21:02 | 6 只股票原始收盘价与快照 `last_price` 一致。四张常规预演单各 1 股，限价合计 1,225.41 美元。GOOGL 偏移 30% 的报价检查预期为 `quote_mismatch`。另核对 BAC 2 股限额及外部单预演。见 `baseline/preview.json` |

**百万美元复验（纽约 2026-12-31）**　[CI #94](https://github.com/Kevin-Hou422/Quant-Agent/actions/runs/52798236750) 三项通过，文档提交 `689263b`。现场沿用 `f15114644ba2`、原合同与独立执行库。批准状态副本预检 20/21，券商层通过，运行槽位空闲。见 `baseline/gate-1231-155922/preflight.json`。验收场景、凭据绑定、运行许可、OpenD 查询额度与执行库结构五组回归共 154 项通过。复核记录见 `baseline/offline-tests-1231/tests.log`。

| 纽约时间 | 结果 |
|---|---|
| 10:58–11:00 | AAPL、MSFT、NVDA、AMZN、GOOGL 间隔 60 秒采样三次。各票常规盘时间与成交量逐拍前进。空仓预采样见 `baseline/open-20261231-3ticks` |
| 10:59:53–10:59:56 | 人工许可上限 600 美元、1 股。GOOGL 参考价偏移 30%，逐单拒绝原因 `quote_mismatch`。验收库登记 1 条风控拒单，许可已撤销 |
| 11:00 | 新进程复核现金、总资产各 1,000,000 美元，持仓、在途、成交及近七日委托均为 0。输入异常通过，现场 1/8。`checkpoint-03` 封存 3 行，SHA-256 `33fc0641c7e0d8f75605fd0a5a96acf026caac17a6fbc8174e95d0541419c4dc` |

**时段缺口**　纽约 12 月 30 日盘中和收盘后两次取证均超窗。快照 #1 采于盘前，12 月 31 日触发 `daily_loss_baseline_unavailable`。北京时间 12 月 31 日 05:15–07:15 的桌面心跳日志记录 120 次连接超时及 1 次网络切换。窗口与主机记录摘要见 `baseline/host-review-1231.json`。

**收盘核验（2027-01-01，北京时间）**　[CI #95](https://github.com/Kevin-Hou422/Quant-Agent/actions/runs/52997842759) 通过，现场沿用 `f15114644ba2`。Windows 任务 05:15 在副本预演后写入一次，05:45、06:45 核对同一记录。原始日志见 `baseline/timer-close.log`。

| 项目 | 核对结果 |
|---|---|
| 快照 | #3，纽约 12 月 31 日 16:15:44，`clean`。现金及资产各 1,000,000 美元，持仓、在途和成交均为 0，历史完整 |
| 日亏基线 | `trusted_before(2027-01-04)` 命中 #3，`close_snapshot_eligible` 通过。收盘时刻 21:00 UTC，次一开盘为 1 月 4 日 14:30 UTC。12 月 31 日日收益保留缺值 |
| 归档 | `checkpoint-04` 4 行，SHA-256 `25998736b0c87943b32aba3deb0e2ecc458f7e9bcb34c97ef243ef93d52ef165`。验收库与封存副本逐表一致，独立复核见 `baseline/host-20270101/baseline-recheck/checked.json` |
| 判定 | 已通过 1/8，有效许可 0 份。DAY 场景下一步为监督委托 |

**1 月 4 日准备（2027-01-01，北京时间）**　[CI #96](https://github.com/Kevin-Hou422/Quant-Agent/actions/runs/53099082989) 三项通过（`25a9c47`）。主机巡检与验收程序分开部署。现场沿用 `f15114644ba2`。16:23 副本预检 20/21，运行槽位空闲。16:24 专用账户现金与总资产各 1,000,000 美元，购买力 2,000,000 美元，持仓、在途及最近七日订单各 0，历史完整。见 `baseline/gate-0101-082314/preflight.json`、`baseline/jan4-prep-082400/plans.json`。

| 场景 | 股票 | 12 月 31 日常规盘原始收盘价（美元） | 1 股预演限价（美元） |
|---|---|---:|---:|
| DAY 跨时段 | MSFT | 457.31 | 459.59 |
| 提交与成交 | AAPL | 337.33 | 339.01 |
| 重启去重 | NVDA | 134.85 | 135.52 |
| 崩溃恢复 | AMZN | 270.02 | 271.37 |

预演合计 1,205.49 美元，实际提交 0 张。16:29 只读采集副本试跑通过。盘中、盘后两组模拟回报匹配通过，备注、股数、重复单、缺单、价格、时段及历史完整性七类异常均触发拦截。原始回执核对委托号、`qtR` 备注、方向、数量及价格。阶段 A 证据仍按 `snapshot`、`reconcile` 与 `verify` 逐项登记。

开工顺序：核对固定提交、证据前缀、备份时效、账户及切片，签当班人工许可，本轮四张常规单逐张限定 600 美元、1 股，按 `SIMULATE_ACCEPTANCE.md` 重新预演股数、限价及金额。跨班前复查许可到期时刻。

## 3. 三个交易日的安排

按纽约交易日排期。新版首个 T 收盘后在独立验收库做一次对账。核对账户、现金、持仓、委托历史、市场日期和采集时刻，确认 `trusted_before(T+1)` 及 `close_snapshot_eligible`。T+1 盘前复核日亏基线和当班许可，按最新 T 日收盘参考价逐票重算股数，再提交监督委托。收盘快照在下一交易日开盘前取得；每个收盘窗口按实际成交进度顺延。

**本轮值班时点（北京时间）**　按[交易所日历](https://www.nyse.com/trade/hours-calendars)与项目日历核窗。纽约 12 月 31 日常规盘收盘对应北京时间 1 月 1 日 05:00，下一交易日开盘对应 1 月 4 日 22:30。

| 北京时间（2027 年） | 核对项 |
|---|---|
| 1 月 1 日 05:15、05:45、06:45 | 核对账户及订单历史，副本对账通过后记一次收盘快照。已有合格快照时复核检查点。已认领且取证中断时，核清验收库、原始记录与券商回报后处理 |
| 1 月 4 日 20:15 | 取产品备份，核对主库、调度库及 PIT |
| 1 月 4 日 20:25、21:30 | 按产品备份回执复核云盘目录外的本机镜像，核对数据库完整性与 PIT 摘要 |
| 1 月 4 日 20:45、21:15 | 在副本按实际盘前时钟复核可信快照、日收益、账户及独立报价。监督委托另按当班许可办理 |
| 1 月 4 日 20:52 | 本机桌面提醒监督验收窗口，按账户、报价及风控状态办理 |
| 1 月 4 日 21:16–22:25 | 两轮盘前副本均核对空仓、仅有 GOOGL 风控拒单和第四检查点。第二轮完成后复查回执、当班许可及行情，逐票复算并办理监督委托 |
| 1 月 4 日 22:32 | 连续三拍核对持仓、委托、独立报价及行情时间。DAY 场景按委托号与原始备注另取盘中快照 |
| 1 月 4 日 22:38 | 只读采集盘中券商原始回报，逐笔匹配验收库副本。另按 DAY 场景保存正式盘中快照 |
| 1 月 5 日 05:15 | 只读采集收盘后回报，逐笔复核委托终态与成交。验收库收盘对账按实际进度办理 |

[主机巡检](../OPERATIONS.md)按 5 分钟周期检查同轮回执。备份自 20:24、镜像自 20:35 和 21:40、盘前自 20:54 和 21:24、三拍自 22:39、原始回报自 22:45 和次日 05:24 起查缺。首轮盘前与镜像回执分别截至 21:15、21:30 前，第二轮从对应时刻起独立核对。账户、日期、行情字段及许可另按原始凭据逐项核验。

本机 Windows 任务前缀 `QuantAgent-StageA-f151146-`。固定现场目录保存 `observer.py`、`preopen_backup.py`、`baseline/jan4_observe.py`，任务启动时核对文件摘要。当前 Windows 用户保持登录，OpenD 在线。查 `baseline/timer-*.log`、任务退出码及对应时段凭据。1 月 1 日 00:03:03 触发副本试跑，OpenD 对账及行情查询通过，退出码 0。收盘任务使用一次性认领，监督委托和许可由当班操作人执行。

每个场景用**不同的票**，避免互相干扰。证据统一写在验收执行库同目录的 `simulate_acceptance.jsonl`。

| 时点 | 做什么 |
|---|---|
| T 收盘后至 T+1 开盘前，日亏基线复核通过后 | `submit_and_fill`、`day_order_across_sessions`、`restart_dedup`（两次 cycle）、`crash_recovery`（含新进程 reconcile 与再 cycle）、`input_anomaly` |
| T+1 盘中 | `day_order_across_sessions` 盘中 snapshot。`partial_fill_then_cancel`：挑流动性一般的票，限价贴盘口下单，部分成交后 cancel。额外核对 R6（第 4 节） |
| T+1 收盘后 | 各场景 snapshot / reconcile。先核对系统委托终态、成交量及 clean 对账，保存结果 |
| 独立窗口 | `unknown_order`：先 reconcile，再 external-order。成交后 reconcile、cycle，核对差异拦截，人工查清后 accept。复核持仓及在途单，再执行 `kill_switch_flatten` 的 engage |
| T+2 及后续收盘后 | `kill_switch_flatten` 执行 maintain，清仓及在途单归零后 reset |
| 每个场景做完 | `verify --scenario <场景>`，结论抄进 `SIMULATE_ACCEPTANCE.md` 的结果栏 |

失败判定以 `verify` 的逐项结论为准。脚本判"过"只说明这次记录满足条件，你还要在券商端核对成交回报。

## 4. 额外核对（现场才能证明）

| 编号 | 核对 | 怎么做 | 证据 |
|---|---|---|---|
| R1 | 跳空日：券商成交股数 = 冻结委托股数 | 挑 T+1 有明显跳空的票（`submit_and_fill` 或另一张 cycle）。比较 cycle 记录 `new_orders[].qty`、券商订单 `qty`、成交后 `dealt_qty`：委托股数在 T 收盘冻结，跳空不改股数；成交量 ≤ 委托量 | 证据文件对应行 + 券商成交截图 |
| R6 | 盘中行情时间逐拍前进 | T+1 盘中隔 1 分钟跑 3 次：`python -c "from app.core.execution.broker_gateway import make_gateway_from_settings as m; g=m(); print({k: (q.price, q.asof) for k, q in g.quotes(['US.<持仓票>', 'US.<另一只>']).items()}); g.close()"`。对照原始快照，逐只核实常规盘价格字段、交易日及 `asof` 的推进 | 三次输出的 asof |
| R8 | 盘后提交的 DAY 单在实际账户上 T+1 有效 | 就是 `day_order_across_sessions`：次一时段内观察到在途，或成交时间落在时段内；T 日已结束的不算 | verify 结论 |
| 通知 | 实际启动方式、同一 Windows 用户、锁屏、重启后都看得到 | 用 `scripts\start_forward.ps1` 起后端后跑 `python -m app.tasks.alerts test`，看见后 `confirm <事件 id> --actor <你>`。锁屏：`Start-Sleep 60; python -m app.tasks.alerts test` 后立刻 Win+L，解锁后在通知中心找到它。重启后再做一次 | 事件 id；`alerts status` 显示就绪 |
| 断线 / 重连 | 盘中关掉 OpenD | 巡检连续 N 拍后发 critical"连不上券商"；执行库 `intraday_watchdog` 记 `unreachable`，无人值守许可此时不新增风险。重开 OpenD 后下一拍发 info"恢复"，记录回到 fresh | `alerts status` + `run_permit status` |
| 重启 / 认领 / 恢复 | — | 由 `restart_dedup`、`crash_recovery` 两个场景覆盖（同一决策日重跑不重复下单；崩溃后新进程对账认领到委托号） | verify 结论 |

### P2-04 日线成交与券商回报对照

在 backend 下运行 `python -m tools.research.fill_sensitivity docs/examples/fill_sensitivity.json --slippage-bps 100`。示例为三张合成订单。现场每份输入取同一专用账户，按委托号逐单匹配，记录实际提交方向、股数、限价及有效交易日。开高低收取该交易日同一交易时段的未复权美元价格，`model_qty` 取同单在模拟账本经 ADV 和整股约束后的成交量。券商终态回报填累计成交量 `broker_qty` 和成交量加权均价 `broker_avg`，已确认零成交填 0，回报待核对时留空或省略券商字段。

四种情景分别取模型成交、成交量减半向下取整、零成交、成交量相同且成交价向不利方向移动。滑点受委托限价和当日高低价约束。每张单按买卖方向计算成交到当日收盘的美元贡献，费用另行核对。合计用于比较同一批冻结订单，后续持仓、资金与再调仓影响须另行回放。输出列出已配对订单数、缺回报订单数和已配对订单的券商与模拟差额。示例在 100 bp 下的四项合计依次为 35、14、0、25.07 美元，两张已配对订单的差额合计为 −26.50 美元。

### P2-03 小单成本与费用来源

同一份订单可加 `--minimum-fee-usd 1 --turnover-fee-bps 20` 复算费用情景。每张有成交的委托按最低单费与成交额乘费率中的较大值计一次，零成交的估算费用为零。报告给出各情景的估算费用、最低单费带来的额外费用和扣费后的收盘贡献。示例的三张模型成交单合计费用 3.386 美元，其中最低单费多计 0.988 美元。两个参数均为研究假设。

现场取得费用凭据时，每张终态订单填 `broker_fee_usd`（美元净费用，收费为正、返还为负）和 `broker_fee_source`（可查回该订单的凭据编号）。同一委托的多次成交先合计，已核实免收费填 0，缺凭据留空。报告列出已核对费用小计和缺费用订单数，全部订单核齐后给出券商成交扣费后的收盘贡献。该值按成交价到收盘价的差额扣费，账户净值日收益另行对账。SIMULATE 账户的订单费用在 OpenAPI 查询支持范围之外，详见 [moomoo 订单费用接口](https://openapi.moomoo.com/moomoo-api-doc/en/trade/order-fee-query.html)。

### 影子作业（2026-12-26）

阶段 A 使用专用验收执行库，影子起点留空。阶段 B 用独立副本演练登记与恢复，核对 `shadow_experiment`、`daily_backup`、盘中巡检和首拍。阶段 C 按固定版本与实际纽约交易日登记 `SHADOW_START_SESSION`，保存主库试验增量及独立归档摘要，T+2 收盘后核对首批共同样本。操作口径见[首轮实验 §4](FORWARD_EXPERIMENT.md)。

### 重启与结算证据（2026-12-25）

重启前后分别记录调度库路径、配置开关、实际任务清单和首拍时间。成交后留存收盘持股市值、切片权益与可信峰值，复算实际敞口及回撤。对齐相邻决策日与日收益区间，费用缺项单列切片变动。费用凭据与校验方法见[首轮实验 §3](FORWARD_EXPERIMENT.md)。

## 5. 不能当作现场通过的东西

- 替身券商上的用例（`tests/integration/test_simulate_acceptance.py`）只证明脚本本身。
- 历史订单列表里查得到的旧单。
- 别的原因拦下的调仓：没有许可、日历不可用，都不能当作"外部单被识别"或"异常输入被拦"。
- 部分成交、跳空当天没出现：记"未覆盖"。签无人值守许可时你可以写理由豁免"未覆盖"，Go/No-Go 会单列为"可接受的限制"。

## 6. 收尾（转入正式前向之前必须做）

- [ ] 八个场景的 `verify` 结论都抄进结果栏。`simulate_acceptance.jsonl` 另存一份，并记下 `Get-FileHash`。无人值守许可绑定的就是这个文件和这个哈希，之后不要改它。
- [ ] 验收执行库里没有在途单：`reconcile` 之后 `orders_in_flight` 为空。
- [ ] 熔断已 reset，在验收执行库里。
- [ ] 账户清仓、撤掉所有挂单，然后重新记一次账户基线（现金、购买力、近期出入金、持仓 0、在途单 0）。这是正式执行库第一次对账的起点。
- [ ] 撤销验收许可：`python -m app.tasks.run_permit revoke --exec-db <验收执行库> --actor <你> --reason "验收结束"`。
- [ ] 配置导出填入数值 `"paper_aum": 1000000` 及专用账户编号，运行 Go/No-Go 核对前两个结论。
  ```
  python tools\ops\go_no_go.py --db <主库> --dataset us_broad_large --exec-db <正式执行库> --acceptance-exec-db <验收执行库> --evidence <simulate_acceptance.jsonl> --backup-dir <备份目录> --alert-events <事件文件> --settings-json <配置导出>
  ```
