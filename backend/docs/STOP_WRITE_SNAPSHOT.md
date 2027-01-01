# 停写快照与恢复演练：可复跑清单

依据：复审（固定提交 21cd90b）"五、准备停写快照和恢复演练"。目的：

- 在一个**验证过的停写窗口**里取得主库、调度库和 PIT 的同一时间点副本。
- 恢复到隔离目录，逐项核对。
- 这份副本供 IC 写回预演、研究边界登记前的核对、Go/No-Go 使用。

本清单不写活库，不删活库旁的 `-wal` / `-shm`。换回活库、写回活库要你另行确认。

## 0. 涉及什么

**主库（一个文件）**

- 路径取服务进程加载的 `DATABASE_URL`。本次为 `%LOCALAPPDATA%\QuantAgent\alphas.db`。
- 内容：因子、策略配置与运行槽、执行库（订单认领、在途、成交、熔断）、运行许可、告警通道故障记录、盘中巡检最近一拍、正式前向证据、冻结边界。
- 这些都在同一个 SQLite 文件里。

**调度库**

- 路径：`SCHEDULER_DB_URL`。
- 内容是任务定义，可以重建，但会一并备份。

**影子归档**

- 主库同目录的 `shadow.sqlite`，包含试验协议、逐日排序、开盘标签和缺口。停写窗口同时停止影子调度与人工归档入口。
- 将 `SHADOW_START_SESSION` 纳入配置留档。启用后恢复主库 `trial_runs`、`trial_ledger` 与影子文件，核对协议中的试验编号、首日行情摘要、9 个登记项、首末日及成熟样本数。

**PIT**

- 路径取 `PIT_STORE_DIR`。本次为 `%LOCALAPPDATA%\QuantAgent\pit_store`。
- 前向数据买不回来，这是最不可再生的部分。

**不在产品备份里的文件**（停写窗口内要你手工复制，见第 6 节）

- 告警事件文件：`ALERT_EVENT_FILE`，或主库目录下的 `alerts\events.jsonl`。
- 验收证据：`<验收执行库目录>\simulate_acceptance.jsonl`。
- `<BACKUP_DIR>\last_backup.json`。

**必需配置**

- 工具不读 `.env`。你导出一份去掉密钥的 JSON，给 `go_no_go.py --settings-json` 用。
- 至少包括：`price_source`、`execution_mode`、`paper_dataset`、`paper_aum`、`moomoo_trd_acc_id`、`moomoo_security_firm`、`exec_limit_band_bps`、`exec_flatten_band_bps`、`exec_max_daily_loss`、`exec_max_price_deviation`、`exec_max_quote_age_days`、`scheduler_timezone`、`risk_target_vol_ann`（首轮为 0）、`intraday_watchdog_enabled`、`intraday_watchdog_interval_s`（正整数秒）、`intraday_watchdog_stale_after_s`、`backup_dir`、`backup_keep_n`，以及 `s_test_freeze_years` / `s_val_ratio` / `s_embargo_days`。

## 1. 停写（你做）

1. 停后端，调度器跑在后端进程里：关掉 `scripts\start_forward.ps1` 起的 uvicorn 窗口。
2. 如果注册过"登录即启动"，先停用：
   ```
   Disable-ScheduledTask -TaskName QuantAgentForward
   ```
   恢复时用 `Enable-ScheduledTask`。
3. 确认没有别的进程在用库：
   ```
   Get-CimInstance Win32_Process -Filter "Name like 'python%'" | Select-Object ProcessId, CommandLine
   ```
   - 列表里不能有 `uvicorn app.main:app`、`app.tasks.`、`tools\ops\simulate_acceptance.py`、`tools\research\`。
   - OpenD 和前端（node / vite）不写这些文件，可以开着。
4. 确认没有剩余的写入：
   ```
   # 在 backend 下使用启动脚本的解释器，从同一配置解析 SQLite 路径
   $forwardPython = powershell -NoProfile -ExecutionPolicy Bypass -File ..\scripts\start_forward.ps1 -ShowPython
   $mainDb = & $forwardPython -c "from app.config import settings as s; from app.tasks.backup import _sqlite_path_from_url as path; print(path(s.database_url))"
   Get-ChildItem -LiteralPath (Split-Path $mainDb) | Select-Object Name, Length, LastWriteTime
   Get-FileHash -LiteralPath $mainDb
   ```
   - `alphas.db-wal` 必须是 0 字节或不存在。非 0 说明有未合并的提交：先把用库的进程正常关掉，不要删文件。
   - 隔 60 秒再跑一次 `Get-FileHash`，两次哈希要相同。

## 2. 取快照（窗口两端的验证都在工具里）

先取只读副本，再跑产品备份。顺序不能反，因为产品备份会对活库建普通连接。

### a. 只读副本

```
& $forwardPython tools\research\factor_metrics_dry_run.py snapshot --db "$mainDb" --out <新的空目录>
```

- 工作方式：活库不建连接，在验证过的停写窗口里逐字节复制。
- 窗口两端会比对主库、`-wal`、`-shm`、`-journal` 的哈希、大小和修改时间。任何一项变了，副本作废并报错。
- 看输出：`live_unchanged: true`、`restore.ok: true`、`restore.content_mismatches: []`、`restore.invariant_mismatches: []`。
- 快照时刻：`<目录>\preview.json` 的 `window.window_opened_at` / `window_closed_at`。

**历史核对库 `C:\QuantAgentData\alphas.db`（2026-12-10）**：`C:\QuantAgentEnv\preflight-20261210\main-store\preview.json`。源库与冻结副本 SHA-256 均为 `4e62f79b2704266a202cec27f3b306076a90bdc8e673c0e8382b3ab586ef9752`，窗口两端的文件状态一致。15 张表的内容摘要一致，业务不变量差异为 0。快照中的订单、在途单和成交均为 0，熔断标记为空。保留在途认领与已触发熔断的恢复行为另由带相应状态的演练覆盖。

### b. 产品备份（主库 + 调度库 + PIT 同一时间点）

```
python -m app.tasks.backup
```

- 退出码要是 0。
- 打开 `<BACKUP_DIR>\snap-…\manifest.json`，确认：
  - `cross_item_consistent: true`：从取第一项到取完最后一项，各项的已提交内容都没变。
  - `quiet_window.changed_during_backup: []`。
- 如果是 `false`，说明窗口里有写入，`changed_during_backup` 会写出是哪一项。回到第 1 步。
- 注意：备份对活库建的是普通连接（`VACUUM INTO`）。最后一个连接关闭时，SQLite 可能自己合并并移除 `-wal` / `-shm`。这是 SQLite 的正常关闭，不是手动删除。

## 3. 恢复演练（不碰活库，我可以做）

```
python tools\ops\recovery_drill.py --from-snapshot <BACKUP_DIR>\snap-… --work <新的空目录>
```

通过条件：

- `ok: true`，`cross_item_consistent: true`，`problems: []`。演练核对备份成功记录、停写窗口两端、恢复项清单与每份恢复库的 SHA-256，外键及业务不变量同时通过后计为成功。
- `databases.alphas.db` 下：`content_mismatches: []`、`invariant_mismatches: []`、`invariant_violations: []`。
- `pit_mismatches: []`。

**影子联合恢复（2026-12-26）**：使用部署恢复件的二次副本与 12 月 24 日独立行情。`proof6/evidence.json` 记录 9 项调度作业、1 个影子决策、6 个 PIT 文件及主库 9 项试验增量。四项核对和停写窗口均通过。证据根目录见[实验协议 §4](FORWARD_EXPERIMENT.md)。合成三日演练另覆盖首个成熟标签、登记中断、压缩包异常、标签删除和归档缺失。

**部署快照验收（2026-12-10）**：启动脚本在 `backend` 下加载服务配置，主库、调度库和 PIT 根目录为 `%LOCALAPPDATA%\QuantAgent`。`-DataDir` 用于启动目录及日志。产品备份 `snap-20261210T100447Z` 含 `alphas.db`、`scheduler_jobs.db`、`pit_store.zip`。保留数 14，本次清理 0 份。备份与恢复期间调度保持停止。

| 来源 | 隔离恢复核对 |
|---|---|
| 主库 | 17 张表，逐表行数、主键、内容摘要、外键和业务不变量差异为 0 |
| 调度库 | 1 张表、5 个持久化作业，逐表内容与停写窗口冻结副本一致 |
| PIT | 1 个 Parquet 分区文件（13,869 字节），恢复文件集合及 SHA-256 与源目录一致 |

`cross_item_consistent=true`，窗口两端状态与独立取样一致。产品 `last_backup.json` 记录成功。验收记录位于 `C:\QuantAgentEnv\preflight-20261210\product-restore`：`source_window.json`、`recovery.json`、`joint_verification.json` 及本次 `last_backup.json`。完整快照清单位于备份目录下的 `snap-20261210T100447Z\manifest.json`。

`facts_after_restore` 里逐项看：

| 事实 | 看什么 |
|---|---|
| `running_strategies` | 至多一份；是你预期的那一份 |
| `orders` / `orders_in_flight` | 认领的 client_id 与状态；在途单（PENDING_SUBMIT / SUBMITTED）和停写前一致 |
| `fills` / `fill_totals_differ` | 成交增量；合计与订单成交量不同的要能说明原因 |
| `kill_switch` | 熔断状态原文。恢复后不手动清除 |
| `exec_state_keys` | `run_permit`、`alert_channel_fault`（有就要处理）、`intraday_watchdog` |
| `formal_days` / `evidence` / `signal_archive` | 正式前向天数、证据行数、信号存档最后一天 |
| `frozen_boundaries` | 登记过的研究边界 |

**研究边界登记后复验（2026-12-20）**：部署解释器生成 `snap-20261220T135605Z`，`cross_item_consistent=true`。隔离恢复覆盖主库 17 张表、调度库 5 个作业与 1 个 PIT 文件。恢复主库与当日独立冻结副本逐表核对通过，`us_broad_large` 的 Test 起点为 2026-12-14，登记人为 `Kevin-Hou422`。验收记录见 `C:\QuantAgentEnv\preflight-20261220\momentum\restore-verification.json`。

**实验策略登记（2026-12-21）**：停写窗口内分别冻结主库、调度库及 PIT，使用冻结件执行产品备份。登记前 `snap-20261221T105727Z`、登记后 `snap-20261221T105814Z` 的 `cross_item_consistent` 均为 true。两次独立恢复均通过主库 17 张表、调度库及 1 个 PIT 文件的核对。调度库及 PIT 摘要前后一致。主库仅有计划内六表变更，旧因子记录原字段一致。登记后策略 #1 为 `pending_admit`，审批记录 0 条。专用快照及恢复证据位于 `C:\QuantAgentEnv\preflight-20261221\registration-96b8b36` 下的 `before` 和 `after`。部署审批后每日备份见下表。

**部署审批与现场准备（2026-12-23）**：审批前主库与登记后快照相比新增 5 张空执行表。审批前后逐表对照，仅 `strategy_configs` 与 `strategy_decisions` 变化。审批完成后 #1 为 `approved`，准入与批准各 1 条。

| 产品快照 | 核对结果 |
|---|---|
| `snap-20261223T114615Z` | 每日在线备份，调度停止，跨项一致及隔离恢复通过 |
| `snap-20261223T114845Z` | 后端停止后 SQLite 合并 WAL，`changed_during_backup` 列出 `main_db`。恢复件与审批后主库逐表一致，保留为窗口变化记录 |
| `snap-20261223T114902Z` | 稳定窗口复验，`cross_item_consistent=true`，`changed_during_backup=[]`。主库 22 张表、调度库 5 个作业与 1 个 PIT 文件联合恢复通过，作为本次恢复基线 |

`C:\QuantAgentEnv\preflight-20261223\opend-c448745` 下 `settled-restore.json`、`quiet-last-backup.json` 保存恢复结果和备份回执。`readiness-input.json` 记录告警文件、准备阶段快照及备份回执摘要。产品快照覆盖部署 PIT 的 `us_tech_large`，`us_broad_large` 摄取演练使用独立目录。

**现场验收前复验（2026-12-25）**：调度与后端停止期间完成每日产品备份 `snap-20261225T132343Z`，`cross_item_consistent=true`。隔离恢复后主库 22 张表逐表一致，调度库 5 个作业，PIT 1 个文件（`us_tech_large`）。恢复凭据见 `C:\QuantAgentEnv\preflight-20261225\field-681d225\restore.json`。`us_broad_large` 的 999 日行情复核单独保存在 `ingest-fixed`。现场开工前按 48 小时时效复核最新备份。

**阶段 A 快照（2026-12-26）**　`snap-20261226T141625908742Z` 恢复通过。主库 22 张表、调度库 5 项作业、PIT 1 个文件（`us_tech_large`），`cross_item_consistent=true`。阶段 A 影子起点留空。12 月 27 日另存独立验收执行库和 6 行现场证据，复核完整性及文件摘要。恢复报告 `restore.json` 和 `checkpoint-01` 见[现场操作单 §2](OPEND_FIELD_ACCEPTANCE.md)。下一盘后窗口前更新产品备份并复核 48 小时时效。

**盘后验收前复核（2026-12-28）**　北京时间 20:59 更新产品备份 `snap-20261228T125910759484Z`。主库 22 张表、调度库与 PIT 1 个文件隔离恢复通过，`cross_item_consistent=true`。取快照前后各项已提交内容摘要一致。恢复凭据见 `C:\QuantAgentEnv\preflight-20261228\field-fc0491f\restore.json`。

**阶段 A 复验（2026-12-28）**　`29e7319d0701` 复核部署库和恢复件，主库 22 张表、调度库及 PIT 数据一致。预检、预演和调度重启使用二次副本。输入异常验收后复核部署文件摘要及验收库完整性。首个检查点 `C:\QuantAgentEnv\preflight-20261228\field-29e7319\checkpoint-01` 保存验收库副本、5 行证据及逐项判定。

**资金规模回放（2026-12-29）**　使用 12 月 28 日恢复件只读核对策略 #1，独立 PIT 和配对账本各用单独目录。回放库 `aum_pair.sqlite` 随研究目录保存。续跑核对协议、末日、逐日摘要与行情重叠区。正式观察归档位于主库同目录。回放与正式观察使用各自目录。见[实验协议 §4](FORWARD_EXPERIMENT.md)。

**资金观察联合恢复（2026-12-29）**　产品快照按登记与实体保留 `aum_pair.sqlite`，暂停调度后继续纳入备份。主库、调度库、PIT、影子归档、资金归档五项通过隔离恢复演练。核对主库试验键、父规格、两组每日摘要、冻结行情、现金、持股、费用及下一交易日委托。归档缺失、行情损坏或主库登记有差异时停止放行。使用实际首日快照时，另核对停写窗口两端的内容摘要、交易日及产品回执。

**百万美元提案副本（2026-12-30）**　`C:\QuantAgentEnv\preflight-20261230\million` 下的 `initial.db` 与 `draft.db` 逐表核对。试验计数 39 → 40，`trial_runs` 与 `strategy_configs` 各新增一行。1,031 条因子、原策略及审批记录保持一致。新策略准入、批准与联调演练使用独立副本。验收库和证据按版本、账户、合同单独封存。

**百万美元部署登记（2026-12-30）**　固定版 `f15114644ba2`。服务及调度停写，主库、调度库、PIT 一并核对。证据目录 `C:\QuantAgentEnv\preflight-20261230\field-f151146`。

| 时点 | 产品快照 | 核对结果 |
|---|---|---|
| 登记前 | `snap-20261230T125626093452Z` | 停写冻结件生成，`before/verified.json` 记录跨项一致及独立恢复 |
| 批准后 | `snap-20261230T125901882796Z` | 部署备份目录生成，`after/verified.json` 记录跨项一致及独立恢复，`after/approved.json` 复核审批谱系 |

登记及审批共涉及四张表。`trial_ledger` 39 → 40，`trial_runs`、`strategy_configs` 各增 1 行，`strategy_decisions` 增 2 行。原策略、1,031 条因子、冻结边界、调度库及 PIT 摘要一致。回退时按停写流程核对登记前快照、原切片 10,000 美元及父策略配置，保留登记后凭据。

**现场验收隔离（纽约 2026-12-31）**　百万美元现场目录下 `checkpoint-03` 保存 3 行证据、验收库副本及判定。专用验收库新增 1 条风控拒单，券商成交 0 股。复核部署主库、调度库及 PIT 文件摘要，均与批准后记录一致。独立目录生成产品快照 `snap-20261231T160509884755Z`，两个数据库逐表核对行数、主键、内容及业务不变量，PIT 压缩包逐项核对摘要。1 月 4 日盘前按部署目录重新取快照，保留历次归档，复核 `last_backup.json` 和联合一致性。

**本机镜像（2027-01-01）**　OneDrive 同步引擎重复记录 `ItemCannotFitInQuota`。Windows 云文件状态核对 10 份快照、39 个文件，全部处于待同步状态。云盘目录外镜像位于 `%LOCALAPPDATA%\QuantAgentHost\snapshots`，逐文件摘要、SQLite 完整性、PIT 压缩包校验均通过。按现有清单核对数据库与 PIT 文件摘要。8 份清单记录跨项一致，`snap-20261223T114845Z` 记录跨项差异，`snap-20260905T135804Z` 属早期清单启用前版本。联合恢复优先使用已通过核验的批准后快照。

2027-01-01 16:28（北京时间）在 OneDrive 退出后运行 `preopen_backup.py test`。隔离快照 `snap-20270101T082841817710Z` 通过主库及调度库描述比对、PIT 压缩包及逐文件摘要核验，跨项一致。产品备份时效取正式目录的 `last_backup.json`。同步暂停期间，云盘路径的新增快照按本机副本登记。

本机镜像与部署主库位于同一物理磁盘。异地副本按云端实际到达、下载及恢复核验记录。1 月 4 日 20:15 更新产品快照，20:25、21:30 依照当日验收回执核对本机副本。后续正式调度按[上线清单](UNATTENDED_START.md)复核备份、异地同步及恢复时效。

## 4. 恢复之后、上线之前（只有真要换回活库时）

1. 换回活库要你确认，本清单不提供命令。
2. 换回后先跑：
   ```
   python -m app.tasks.forward preflight
   ```
   对账结果要干净。
3. 对账规则：
   - 券商端有、执行库没有的单（未知订单），对账报差异并阻断调仓。你核对之后用 accept 接受。
   - 在途认领按 client_id 去重，同一决策日重跑不会重复下单。现场的 restart_dedup / crash_recovery 场景验证的就是这条路径。
4. 熔断以恢复库为准。许可如果已过期，重新签。

## 5. 结束停写

- 只有在你决定恢复运行时才做：`Enable-ScheduledTask -TaskName QuantAgentForward`，或重新运行 `scripts\start_forward.ps1`。
- 结束前再确认一次第 1 节第 4 步：结束之前没有写入，快照就代表停写前的最后状态。

## 6. 一致性：能证明的与不能证明的

| 范围 | 怎么证明 | 结论 |
|---|---|---|
| 主库内所有表（含执行、许可、熔断、证据、边界） | 同一个读事务（`VACUUM INTO`），或停写窗口逐字节副本 | 能证明 |
| 主库 + 调度库 + PIT + 已登记影子库 | 清单 `cross_item_consistent`：备份全过程各项已提交内容不变 | 停写窗口里能证明。调度在跑时如实为 false |
| 只读副本（2a）与产品备份（2b）是同一时间点 | 2a 的 `copy_sha256` 等于 2b 开始时 `quiet_window.before.main_db.sha256` | 两者都在同一停写窗口里时能证明，你可以对照这两个哈希 |
| 告警事件文件、验收证据、`last_backup.json` | **不在产品备份里** | **待处理**：停写窗口里手工复制，并记下 `Get-FileHash`。无人值守许可绑定的是验收证据文件的 sha256，复制件要与许可里的一致 |
| 券商端状态 | 只能在恢复后对账时核对 | 现场 |
