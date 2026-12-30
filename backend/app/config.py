"""
config.py — Quant Agent 全局配置

通过 pydantic-settings 读取环境变量（或 .env 文件）。
所有组件通过 `from app.config import settings` 引用唯一实例。
"""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # ── 数据库 ────────────────────────────────────────────────────────────
    # ⚠️ 活库**绝不能放在云同步目录**（OneDrive/Dropbox…）：WAL 模式下
    # .db/.db-wal/.db-shm 三件套必须互相一致，云盘会分别异步上传 → 可能同步出损坏副本，
    # 上传时占用文件还会引发 database is locked。活数据放本地非同步盘，
    # 备份用 backup.py 的**一致性快照**（静态文件，放云盘才安全）。
    database_url: str = "sqlite:///./alphas.db"

    # ── 备份（每日一致性快照）──────────────────────────────────────────────
    # backup_dir 建议指向**云同步目录**（快照是静态文件，同步安全，等于异地副本）。
    enable_backup:  bool = True
    backup_dir:     str  = "backups"   # 建议设为 OneDrive 下的某个目录
    backup_keep_n:  int  = 14          # 保留最近 N 份快照

    # ── 告警（2026-10-22 D15：桌面通知 + 持久化事件文件） ──────────────
    #: 事件文件（JSON Lines，只追加）；空 = 活库同目录下的 alerts/events.jsonl（不放云同步目录）
    alert_event_file:         str   = ""
    #: 同一去重键在这么多分钟内只通知一次（之后的记为 suppressed）
    alert_dedup_minutes:      float = 60.0
    #: 一次通知最多尝试几次（指数退避）；用尽 → failed，调度器之后再重试
    alert_retry_attempts:     int   = 3
    #: 现场确认"看得见"的有效天数：过期后上线预检不算无人值守就绪
    alert_confirm_valid_days: float = 14.0

    # ── 盘中巡检（2026-10-22 第 17 条；无人值守前验收，缺省关闭） ─────────
    intraday_watchdog_enabled:                 bool  = False
    #: 巡检间隔（秒）
    intraday_watchdog_interval_s:              int   = 60
    #: 快照指纹这么久没变 → 陈旧，不据此做决定
    intraday_watchdog_stale_after_s:           int   = 600
    #: 连续这么多拍连不上券商 → 严重告警
    intraday_watchdog_unreachable_alert_after: int   = 3

    # ── LLM ──────────────────────────────────────────────────────────────
    openai_api_key: str = Field("", validation_alias="OPENAI_API_KEY")

    # ── FastAPI ───────────────────────────────────────────────────────────
    app_title: str = "Quant Agent API"
    app_version: str = "0.1.0"
    debug: bool = False
    # ⚠️ CORS：`["*"]` + allow_credentials=True 是危险组合。本系统当前**只在本机运行**
    # （uvicorn 绑 127.0.0.1），默认白名单只放前端 dev server 与本地回环。
    # 若将来要让局域网/公网访问，**必须先加认证**（见 ULTIMATE_GOAL_ROADMAP 审计 #10），
    # 而不是简单把这里改回 ["*"] —— 所有审批/拒绝/删除/跑 GP 的端点都无任何鉴权。
    cors_origins: list[str] = [
        "http://localhost:5173", "http://127.0.0.1:5173",   # vite dev
        "http://localhost:4173", "http://127.0.0.1:4173",   # vite preview
        "http://localhost:3000", "http://127.0.0.1:3000",
    ]
    #: 服务绑定地址。只允许回环（2026-10-22 D11：首轮仅本机，不扩远程）。本服务没有认证 —— 非回环地址
    #: 启动时一律拒绝，没有"解除保险"的开关；需要远程访问时先做认证授权（CORS 不能代替认证）。
    api_bind_host:        str  = "127.0.0.1"

    # ── 数据集默认参数 ────────────────────────────────────────────────────
    # 默认使用真实市场数据集（dataset_registry.py 中的注册名称）
    # 可通过 CLI --dataset 或环境变量 DEFAULT_DATASET 覆盖
    default_dataset: str = "us_tech_large"
    # 聊天路径的数据契约（外部审计修复 2026-09-05）：默认走真实数据集；
    # chat_allow_synthetic=true 才允许合成（且响应会如实标注 data_source=synthetic）。
    chat_dataset:         str  = ""      # 空 → 用 default_dataset
    chat_allow_synthetic: bool = False
    default_start:   str = "2020-01-01"
    default_end:     str = "2024-01-01"

    # ── 回测默认参数 ──────────────────────────────────────────────────────
    # n_tickers / n_days 仅在合成数据回退模式下使用（已弃用）
    default_n_tickers: int = 20
    default_n_days: int = 120
    initial_capital: float = 1_000_000.0

    # ── GP 默认参数 ───────────────────────────────────────────────────────
    default_pop_size: int = 20
    default_n_gen: int = 5
    default_n_workers: int = 1

    # ── 调度器（Task 5.3）─────────────────────────────────────────────────
    # 默认关闭：测试与 CLI 模式不启动；生产服务器设 ENABLE_SCHEDULER=true
    enable_scheduler: bool = False
    scheduler_db_url: str = "sqlite:///scheduler_jobs.db"
    scheduler_timezone: str = "UTC"

    # ── Paper Trading 每日管线（Task 7.1/7.3）─────────────────────────────
    # 默认关闭：设 ENABLE_PAPER_TRADING=true 后，调度器会注册每日摄取+交易循环任务
    enable_paper_trading: bool = False
    aum_pair_start_session: str = ""  # 纽约首个决策日，留空关闭资金对照
    aum_pair_strategy_id: int = 0
    shadow_start_session: str = ""  # 填入纽约交易日后注册独立影子观察，默认关闭
    paper_dataset: str = "us_tech_large"
    paper_start:   str = "2020-01-01"
    paper_end:     str = "2024-01-01"
    # Phase PM.4：组合账本的真实资金量（容量约束依赖它）
    paper_aum:     float = 1_000_000.0

    # ── 交易现实（Phase TR，显式声明的现实事实 T1，非隐藏默认）────────────
    trading_account_type: str  = "margin"     # cash | margin
    trading_allow_short:  bool = False        # 暂 long-only（即使 margin 也先不做空）
    trading_broker:       str  = "moomoo_us"  # 决定佣金/规费档（moomoo 美股佣金免费）

    # ── 组合层门控与风控（Phase PM 接线，2026-08-30）─────────────────────
    # 以下均为「行为/风险偏好」选择（T1，用户显式设定）；默认值是**合理起点、非自然定律**，
    # 请按你的实际风险偏好确认/修改。全部配置化，不在代码里硬编码。
    pm_marginal_selection:   bool  = True    # PM.S2：多因子时按边际贡献贪心选，而非全纳入
    pm_marginal_min_improve: float = 0.05    # 边际 OOS-Sharpe 提升阈值（低于则不纳入）
    pm_strategy_gate_eval:   bool  = True    # PM.S1：每次组合评估策略级验证门并记录 verdict
    pm_strategy_gate_block:  bool  = False   # 策略门不过是否停交易（默认否：paper 期先收集前向证据）
    pm_no_trade_band:        float = 0.0     # PM.6：无交易带宽（0=由 TradingContext 数据推导；>0=显式覆盖）
    pm_horizon_fast_thresh:  float = 4.0     # 年化换手 > 此值 → fast 因子（快慢分类阈值）
    # PM.7 修正错配：因子入池门。leak=低门槛泄漏过滤（默认，严门在策略层）；strict=旧因子级严门。
    factor_gate_mode:        str   = "leak"  # leak | strict

    # ── Phase TR.4：分级晋级门（阈值全配置化，不写死）─────────────────────
    tr_experiment_mode:       bool  = True   # 实验模式：策略门未过也可进 paper（分级标注）收前向证据
    tr_paper_min_sharpe:      float = -99.0  # 非实验模式下进 paper 的 Sharpe 下限
    tr_min_forward_days:      int   = 60     # →ACTIVE 需要的前向观测交易日
    tr_min_ic_tstat:          float = 2.0    # →ACTIVE 的 realized IC t 门槛
    tr_min_ic_mean:           float = 0.0    # →ACTIVE 的 realized IC 均值下限
    # **已废弃、不起作用**（2026-10-22 用户核验 C6）。此前它决定 →ACTIVE 门拦不拦：关着时证据不足也能"激活"。
    # 现在"开始纸交易收集证据"（paper_running）不需要过门，"已验证"（verified_active）永远要过门 —— 没有开关。
    # 字段保留只为不让已写了 TR_ENFORCE_ACTIVE_GATE 的 .env 报未知配置。
    tr_enforce_active_gate:   bool  = False
    # 组合风控（PM.5）—— 风险偏好，务必按你的意愿设定
    risk_max_gross:          float = 1.0     # 总敞口上限（Σ|w|）
    #: 净敞口上限（|Σw|）。**生产链路必须显式带上**：执行层的部分成交会破坏
    #: 对冲比例，成交后净敞口要按这个值回查（用户决策 2026-09-20）。
    #: `RiskLimits.__post_init__` 在 long_only 下会把它收紧到 max_gross。
    #: 配置缺失时用这里的默认值，**不得静默降级为「不限制」**。
    risk_max_net:            float = 1.0
    risk_max_name_weight:    float = 0.10    # 单票 ≤ 10% NAV
    risk_max_sector_weight:  float = 0.30    # 单行业 ≤ 30% NAV
    risk_target_vol_ann:     float = 0.0     # 目标年化波动（0=关闭 vol targeting）
    risk_vol_lookback:       int   = 60      # 估计组合已实现波动的回看交易日数（≥20 才缩放）

    #: Phase R.2 风险归因的回看交易日数（估因子协方差用）。
    #: 只影响**诊断**，不改任何交易决策；太短的协方差看起来与正常结果无异，
    #: 所以 fit_risk_model 对有效回归天数另有硬下限，不足直接拒绝返回。
    risk_attr_lookback:      int   = 252

    risk_max_drawdown:       float = 0.20    # 回撤熔断阈值
    risk_halt_on_drawdown:   bool  = False   # 熔断触发是否停交易（默认否：先记录告警）

    # ── 价格数据源（Phase TR.2，单一权威源）───────────────────────────────
    # yahoo = 默认（yfinance）；moomoo = 经本地 OpenD 网关（研究/执行同源，消除 skew）。
    # 设 moomoo 后，US 数据集价格改从 MoomooProvider 取；非美（akshare/ccxt）不受影响。
    price_source: str = "yahoo"               # yahoo | moomoo
    moomoo_host:  str = "127.0.0.1"           # OpenD 网关地址
    moomoo_port:  int = 11111                 # OpenD API 端口

    # ── Phase 12：执行层（moomoo 纸交易）──────────────────────────────────
    # 默认 off：**不下任何单**。设 EXECUTION_MODE=moomoo_paper 后，每日组合账本
    # 跑完会把最后一行目标权重换成股数订单，经 OpenD 交易上下文下到 **模拟账户**。
    # 实盘（TrdEnv.REAL）在代码层面被拒绝，不是配置项 —— 接真钱另立规划（Phase 14）。
    # 假设该模拟账户**专供本系统**：券商持仓即账本真相，账本外的持仓会被调到目标。
    execution_mode:        str   = "off"       # off | moomoo_paper
    #: 券商主体（T1 现实事实）。moomoo 美国 = FUTUINC；新加坡 = FUTUSG …
    #: SDK 的默认值是 'N/A'，多主体账户下会挑错账户，所以必须显式给。
    moomoo_security_firm:  str   = "FUTUINC"
    #: 模拟账户 id；0 = 由 SDK 取该市场第一个模拟账户（状态端点会回显实际 acc_id）。
    moomoo_trd_acc_id:     int   = 0
    #: 账户级跨进程锁的目录（复审 2026-10-19 §5.3）：**整台机器共用**，按券商账户建锁 —— 不同目录的
    #: 两套部署操作同一个账户也会互斥。空 = Windows 用 %PROGRAMDATA%\QuantAgent，其它用系统临时目录
    account_lock_dir:      str   = ""
    #: 调仓限价 = 参考收盘价 × (1 ± band)。收盘后下单、次日开盘成交，
    #: 限价把"开盘跳空过大时追价"挡在外面；挡住的部分如实记为未成交。
    exec_limit_band_bps:   float = 50.0
    #: 一键全平的限价带。全平以**可成交性**优先，所以比调仓宽得多。
    exec_flatten_band_bps: float = 500.0
    #: 日亏熔断：账户总资产较上一交易日快照跌幅 ≥ 此值 → 当日只允许减仓单。
    exec_max_daily_loss:   float = 0.05
    #: 参考价（数据集收盘）与券商现价的最大偏离。超了说明数据陈旧或复权口径
    #: 错位 —— 按错的价格算股数是 fat-finger 的典型来源，拒单。
    exec_max_price_deviation: float = 0.15
    # 外部审查 2026-10-18 F09：独立报价超过这么多个自然日没更新 → 当作没有报价（新开仓不放行）
    exec_max_quote_age_days: int = 4
    # 资金口径（§J 单一来源）：`paper_aum` = 账户里**划给本系统**的资金。PM 按它算容量，
    # 执行层按"资金切片"算股数 / 风控 / 日亏熔断 / 净值 —— 切片权益 = paper_aum + 账户自建立
    # 基准以来的盈亏。账户里多出来的钱闲置不动；账户建立基准时的资产 < paper_aum → 拒绝交易。
    # （此前这里有 exec_max_aum_mismatch：要求账户总资产 ≈ paper_aum，并按**账户**总资产下单 ——
    #   $1M 的纸账户配 $10k 的 paper_aum 时要么不能交易，要么放宽后按 $1M 下单。已删除。）

    # ── Phase S：统计地基（三段切割 / 冻结 holdout / purged CV / CPCV）──────
    # 这一层的默认值决定"回测数字能不能当结论看"，所以全部显式、可配置。
    #: 全路径强制三段切割（IS / Validate / Test）。关掉 = 退回两段，
    #: 汇报的 OOS 就是选择时用过的那一段（循环论证）。默认 True。
    s_three_way_enabled:   bool  = True
    #: 基本面质量门（复审 2026-10-19 §5.4）：策略用到基本面字段时，末日覆盖率不低于这个、
    #: 估值字段里用估计股本（稀释加权平均）的标的占比不高于这个，才允许提案通过 / 交易
    fund_min_coverage:     float = 0.80
    fund_max_estimated_shares: float = 0.10
    #: 研究上下文的实验名（复审 2026-10-19 N09-c；写进每次搜索的运行记录）
    research_experiment:   str   = "default"
    #: Test 段按**日历**冻结的年数（不随数据集长度漂移）。
    s_test_freeze_years:   float = 2.0
    #: Validate 占「剔除 Test 后剩余样本」的比例。
    s_val_ratio:           float = 0.25
    #: 段间隔离（purge/embargo）交易日数，三段切分与 purged CV 共用。
    s_embargo_days:        int   = 20
    #: 选择段（IS+embargo+Validate）的下限交易日数，默认 378（≈1.5 年）。
    #: 冻结窗口若会让选择段低于它，Test 段按此下限反推压缩并标 degraded ——
    #: 短面板上硬冻 2 年会让 WalkForward 一折都切不出来，门恒定失败不是"更严"。
    s_min_selection_days:  int   = 378
    #: 冻结窗口兑现不了时，Test 段占总样本的**份额上限**。按份额封顶（而不是把
    #: 选择段钉在下限上）保证"数据变多 → 研究样本也变多"这条单调性不丢。
    s_max_test_share:      float = 0.35
    #: 冻结 Test 段的使用次数预算。1 = 字面意义的一次性；超了不阻断，但
    #: `over_budget=True` 会跟着数字一起返回（见 HoldoutLedger）。
    s_holdout_budget:      int   = 1
    #: GP 适应度口径：``holdout`` = 单段 Validate；``purged_cv`` = 把**已算好的** IS 收益按 purged K 折
    #: 切块取夏普均值（方差更低、不依赖"最后一段是什么行情"）。注意（外部审查 2026-10-18 F14）：
    #: 它不按折重新拟合，是 IS 内的**分块稳健性度量**，不是嵌套样本外验证；固定 embargo 也不是对任意
    #: 窗口 / 持有期都够的保证。真正的样本外只有冻结 Test 段与前向数据。
    s_fitness_mode:        str   = "purged_cv"   # holdout | purged_cv
    s_cv_folds:            int   = 5
    #: 策略门是否用 CPCV（组合式 purged CV）算 PBO。False = 用 CSCV（无 purge）。
    s_use_cpcv:            bool  = True

    # ── 研究路径数据质量门（审计 #5）─────────────────────────────────────
    # 此前 load_registry_dataset 写死 warn_only=True：缺列/跳点/断档只记日志，
    # 随后照常进回测/GP/策略构建；而 ingest 路径是真拒的 —— 两条路口径不一致。
    # 默认 fail-closed，与 ingest 的 min_health 对齐。
    research_health_fail_closed: bool  = True
    research_min_health:         float = 0.7

    # ── 交易日历（Phase 11.2）────────────────────────────────────────────
    # 库缺失时是否允许退回工作日启发式。默认 False（fail-closed）：静默降级会把
    # 节假日当交易日、拿不到 DST/半日市收盘时间，且**不报错**。见 market_calendar。
    calendar_allow_heuristic: bool = False

    # ── Point-in-Time 数据存储（Task 8.1）────────────────────────────────
    # 每日摄取通过健康门的数据按 (field, date, as_of) 追加进此目录，历史只追加不修改
    pit_store_dir: str = "pit_store"

    # ── 基本面数据（Phase 10）─────────────────────────────────────────────
    # 默认关闭。开启后美股数据集多出 8 个字段（market_cap / earnings_yield / book_to_price / roe /
    # gross_margin / asset_growth / sue / days_since_earnings），来源 SEC EDGAR，
    # 按**实际披露日**对齐（披露日之后第一个交易日起可见）。价格仍只来自 price_source。
    enable_fundamentals: bool = False
    #: SEC 要求每个请求声明身份，形如 "Your Name you@example.com"。没有默认值，
    #: 系统不会替你编一个：开启基本面却没配它 → 只能用本地已有的事实，一条都没有就报错。
    edgar_user_agent: str = ""
    #: 事实存储目录；空 = `<pit_store_dir>/fundamentals`
    fundamentals_dir: str = ""
    #: 同一只票多久内不重复向 EDGAR 取（财报按季披露，日内重复拉没有意义）
    fundamentals_max_age_h: float = 20.0

    # ── 自主度（Phase 9.4）────────────────────────────────────────────────
    # manual = 默认模式：VALIDATED→PAPER 由人工 approve/reject 把关（用户只批准或拒绝）
    # auto   = 全自动：VALIDATED→PAPER 由规则/红队自动决定（Phase 13.3 才真正启用）
    autonomy_mode: str = "manual"

    # ── 自主发现（Phase 9.2）──────────────────────────────────────────────
    # 默认关闭：设 ENABLE_DISCOVERY=true 后，调度器注册每晚的自主因子发现任务
    enable_discovery: bool = False
    discovery_dataset: str = "us_broad_large"
    discovery_start:   str = "2021-01-01"
    discovery_end:     str = "2024-01-01"


settings = Settings()
