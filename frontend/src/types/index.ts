// ─── Shared domain types ──────────────────────────────────────────────────

export type ActiveView = 'OVERVIEW' | 'CHAT' | 'COMPILER' | 'DATASET' | 'DASHBOARD' | 'PORTFOLIO'

// ── Phase PM.7: 策略配置（一等实体）───────────────────────────────────────
export interface StrategyDecisionItem {
  decision:    string
  from_status: string
  to_status:   string
  reason:      string
  actor:       string
  decided_at:  string
}

// ── FE-TR: 交易现实面板 ───────────────────────────────────────────────────
export interface ForwardPerformanceDay {
  decision_date: string
  outcome_date: string
  status: string
  missing: string[]
  broker_return: number | null
  observed_slice_change?: number | null
  pending_revision_ids: number[]
}

export interface TradingStatus {
  price_source: string
  same_source:  boolean          // 研究/执行是否同源（moomoo）
  moomoo:       { host: string; port: number; opend_reachable: boolean }
  broker:       string
  account_type: string
  allow_short:  boolean
  paper_aum:    number
  paper_dataset: string
  execution_mode?: string        // Phase 12：off | moomoo_paper
  gates: {
    experiment_mode:     boolean
    verify_requires_gate: boolean   // 2026-10-22 C6：→verified_active 永远要过验证门
    min_forward_days:    number
    min_ic_tstat:        number
    factor_gate_mode:    string
  }
}

export interface TradingContextSummary {
  median_spread_bps?:      number
  median_cost_oneway_bps?: number
  n_tradable?:             number
  n_shortable?:            number
  rebalance_band?:         number
  aum?:                    number
  allow_short?:            boolean
  notes?:                  string[]
}

export interface PortfolioDiagnostic {
  id:               number
  run_at:           string | null
  n_factors?:       number
  days_processed?:  number
  equity?:          number
  aum?:             number
  used_baseline?:   boolean
  active_config?:   number | null
  no_trade_band?:   number
  turnover_ann?:    number
  strategy_verdict?: Record<string, unknown> | null
  risk_report?:     Record<string, unknown> | null
  horizon?:         Array<{ factor: string; turnover_ann: number; horizon: string }>
  strategy_decay?:  { reason: string; rolling_mean_ic: number } | null
  t3?:              { mode: string; buying_power: number; n_positions: number } | null
  trading_context?: TradingContextSummary | null
  execution?: {
    mode?: string; blocked?: string; error?: string
    n_submitted?: number; n_gate_rejected?: number; n_submit_errors?: number
    gate?: { halted?: string } | null
    risk_cleanup?: { unconfirmed?: string[]; unknown_submission?: string[]; errors?: unknown[] } | null
  } | null
  ca_quarantined?: string[]
  risk_attribution?: {
    factor_share?: number; total_var?: number; styles_missing?: string[]
    styles_missing_reason?: Record<string, string>; exposures?: Record<string, number>
  } | null
}

// ── FE-12: 执行监控（Phase 12 moomoo 纸交易）─────────────────────────────
export interface ExecOrderRow {
  client_id:       string
  decision_date:   string
  purpose:         string          // rebalance | flatten
  ticker:          string
  side:            string          // BUY | SELL
  qty:             number
  limit_price:     number
  ref_price:       number
  status:          string          // PENDING_SUBMIT | SUBMITTED | FILLED | PARTIAL | CANCELLED | FAILED | NOT_SUBMITTED | REJECTED_BY_GATE
  broker_status:   string
  broker_order_id: string | null
  dealt_qty:       number
  dealt_avg_price: number
  reject_reason:   string
  last_err_msg:    string
}

export interface ExecFillRow {
  client_id:     string
  ticker:        string
  side:          string
  qty:           number            // 有符号：买正卖负
  price:         number
  ref_price:     number            // 决策日收盘（模拟账本的成交价口径）
  decision_date: string
  fill_date:     string
}

export interface ExecSnapshotView {
  taken_at:      string
  market_date:   string
  status:        string            // baseline | clean | discrepancy | unresolved | unstable | accepted
  total_assets:  number
  cash:          number
  power:         number
  positions:     Record<string, { qty: number; price: number; market_val: number }>
  discrepancies: Array<Record<string, unknown>>
  note:          string
}

export interface KillSwitchState {
  engaged: boolean
  actor?:  string
  reason?: string
  at?:     string
}

export interface ExecutionStatus {
  permit?: { mode: string | null; expires_at: string | null; corrupt: boolean | null }
  watchdog?: { enabled: boolean; reasons: string[] }
  mode:          string
  kill_switch:   KillSwitchState
  last_snapshot: ExecSnapshotView | null
  open_orders:   ExecOrderRow[]
  recent_orders: ExecOrderRow[]
  recent_fills:  ExecFillRow[]
  events:        Array<{ at: string; kind: string; actor: string; reason: string }>
}

export interface FidelityStats {
  n:      number
  mean:   number | null
  median: number | null
  p90:    number | null
}

export interface FidelityReport {
  period_start:            string
  period_end:              string
  n_live_orders:           number
  n_live_fills:            number
  n_matched_sim:           number
  n_ref_mismatch:          number
  live_fill_ratio_median:  number | null
  sim_fill_ratio_median:   number | null
  n_live_unfilled:         number
  total_slippage_bps:      FidelityStats
  overnight_gap_bps:       FidelityStats
  at_open_exec_bps:        FidelityStats
  assumed_spread_bps:      number
  current_impact_coef:     number
  recommended_impact_coef: number
  recommended_scale:       number
  permanent_impact_bps:    number | null
  permanent_impact_note:   string
  notes:                   string[]
  warnings:                string[]
  markdown:                string
}

export interface StrategyConfigItem {
  id:            number
  name:          string
  status:        string        // pending_admit | proposed | approved | integration | paper_running | verified_active | retired | rejected（active = 旧字样）
  status_label?: string        // 后端给的中文状态（含是否已验证）
  verified?:     boolean       // 只有 verified_active 为 true
  permissions?:  { trades_simulate: boolean; forward_evidence: boolean; formal_days: boolean; verified: boolean }
  version:       number
  factors:       string[]
  combo_weights: Record<string, number>
  aum:           number
  method:        string
  passed:        boolean
  verdict:       Record<string, unknown>   // StrategyGate: passed/sharpe/deflated_sharpe/t_stat/pbo/...
  risk_report:   Record<string, unknown>   // n_name_clipped/n_sector_scaled/n_gross_scaled/vol_scalar
  turnover_ann:  number
  no_trade_band: number
  created_at:    string | null
  decisions?:    StrategyDecisionItem[]
}
export type Status = 'idle' | 'optimizing' | 'backtesting' | 'walkforward' | 'ready' | 'error'

export interface DatasetInfo {
  name:     string
  region:   string
  industry: string
  provider: string
  universe: string[]
  n_assets: number
  start:    string
}

export interface ChatSession {
  id:        string
  title:     string
  createdAt: string
}

export interface EditorTab {
  id:         string
  label:      string   // display name in tab bar
  dsl:        string   // current DSL content
  alphaId?:   number   // set when loaded from a saved alpha
  isModified: boolean  // unsaved edits since last save/load
}

export interface ChatMessage {
  id: string
  role: 'user' | 'assistant'
  content: string
  dsl?: string | null
  metrics?: SimMetrics | null
  /** 数据来源："real:<dataset>" 或 "synthetic" —— 用户必须能分辨指标是否为随机数 */
  dataSource?: string | null
  type?: 'message' | 'thought' | 'tool_output'
  timestamp: number
  isStreaming?: boolean
}

/**
 * IC 的评估状态（后端 app/core/alpha_engine/ic_metrics.py；审计决定 2：IC 均值与 IC-IR 分列）。
 * legacy_unknown = 改口径之前写入的旧行：ic_ir 列里多半是 IC 均值，原值保留但不能当 IC-IR 读。
 */
export type IcStatus =
  | 'evaluated' | 'not_computed' | 'never_evaluated' | 'legacy_unknown' | 'values_without_provenance'

export interface AlphaRecord {
  id: number
  dsl: string
  hypothesis?: string
  sharpe?: number
  ic_ir?: number | null
  ic_mean?: number | null
  ic_status?: IcStatus
  ann_turnover?: number
  ann_return?: number
  status?: string
  created_at?: string
}

export interface SimulationConfig {
  delay: number
  decay_window: number
  truncation_min_q: number
  truncation_max_q: number
  portfolio_mode: 'long_short' | 'decile'
  top_pct: number
  dataset:    string
  start_date: string
  end_date:   string
}

export interface SimMetrics {
  sharpe_ratio?: number | null
  annualized_return?: number | null
  annualized_vol?: number | null
  max_drawdown?: number | null
  mean_ic?: number | null
  ic_ir?: number | null
  ann_turnover?: number | null
  ic_decay_t1?: number | null
  ic_decay_t5?: number | null
  // Task 3.3: portfolio beta vs market benchmark (null when no benchmark provided)
  portfolio_beta?: number | null
  // Task 4.3: Deflated Sharpe — P(true Sharpe > 0) after multiple-testing correction
  deflated_sharpe?: number | null
}

/** Phase 5 (FE-5.1): one row of GET /api/alphas/dashboard */
export interface AlphaDashboardRow {
  alpha_id:        number
  dsl:             string
  status:          string
  sharpe:          number
  n_ic_days:       number
  latest_ic:       number | null
  latest_date:     string | null
  rolling_mean_ic: number | null
  rolling_ic_ir:   number | null
  consecutive_neg: number
  has_alert:       boolean
  allowed_next:    string[]
}

/** Phase 9.4: GET /api/alphas/pending — VALIDATED awaiting human approve/reject */
export interface PendingAlpha {
  alpha_id:   number
  dsl:        string
  hypothesis: string
  sharpe:     number
  ic_ir:      number | null
  ic_mean?:   number | null
  ic_status?: IcStatus
  /** FE-10：表达式用到的基本面字段；只用价格的因子为空数组 */
  sparse_fields?:   { name: string; class: FundamentalFieldClass; note: string }[]
  /** 用到基本面字段时的可见规则（披露日之后第一个交易日起可见 …） */
  visibility_rule?: string | null
}

/** Phase 9.4: GET /api/alphas/{id}/decisions — approval lineage */
export interface AlphaDecision {
  decision:    string
  from_status: string
  to_status:   string
  reason:      string
  actor:       string
  decided_at:  string
}

/** Phase 7 (FE-7.4): GET /api/paper/{id}/pnl */
export interface PaperPnLData {
  alpha_id:      number
  points:        Array<{ date: string; net_ret: number | null; gross_ret: number | null; cost_bps: number | null; equity: number | null }>
  latest_equity: number | null
  n_days:        number
  positions:     Record<string, number | null>
}

/** Phase 5 (FE-5.2): GET /api/alphas/{id}/ic_history */
export interface ICHistoryData {
  alpha_id: number
  /** 每个点带时钟版本（2026-10-22 D14）；旧行没有版本 = c1 */
  points:   Array<{ date: string; realized_ic: number; realized_return: number; clock_version?: string }>
  /** 滚动统计只用这个时钟的点 */
  rolling_mean_ic: number | null
  rolling_ic_ir:   number | null
  current_clock?:  string
}

/** Phase 5 (FE-5.3): GET /api/scheduler/status */
export interface SchedulerStatus {
  running: boolean
  jobs: Array<{ id: string; name: string; next_run: string | null; trigger: string }>
}

/** Task 4.1: market regime info from GET /api/regime */
export interface RegimeInfo {
  dataset:       string
  regime:        'bull' | 'bear' | 'sideways' | 'high_vol'
  as_of:         string
  counts:        Record<string, number>
  trend_window:  number
  vol_window:    number
  recent_labels: string[]
}

export interface SimResult {
  dsl: string
  is_metrics: SimMetrics & Record<string, unknown>
  oos_metrics?: (SimMetrics & Record<string, unknown>) | null
  overfitting_score: number
  is_overfit: boolean
  ic_decay: Record<string, number>
  best_config?: Record<string, unknown> | null
  n_trials_run?: number | null
  /** PnL daily returns from backtest (IS period) */
  pnl_is: number[]
  /** PnL daily returns from backtest (OOS period) */
  pnl_oos: number[]
  /** Last IS date (ISO string) */
  split_date?: string | null
}

/** Single entry from AlphaPool top-5 (Task 3.2) */
export interface PoolEntry {
  dsl:               string
  fitness:           number
  sharpe_is:         number
  sharpe_oos:        number
  turnover:          number
  overfitting_score: number
  generation:        number
}

/** Combined multi-Alpha signal metrics (Task 3.2 AlphaCombiner) */
export interface CombinedAlphaMetrics {
  n_alphas:           number
  weights:            Record<string, number>   // {dsl: ic_weighted_weight}
  combined_ic_ir:     number
  combined_mean_ic:   number
}

/** Response from /api/workflow/generate and /api/workflow/optimize */
export interface WorkflowResponse {
  workflow:          string
  best_dsl:          string
  metrics:           Record<string, unknown>   // {is_sharpe, oos_sharpe, is_return, is_turnover, is_ic, overfitting_score, is_overfit}
  evolution_log:     Array<{
    generation:       number
    population_size:  number
    best_fitness:     number
    best_oos_sharpe:  number
    best_dsl:         string
    mean_fitness:     number
  }>
  pool_top5:         PoolEntry[]
  best_config:       Record<string, unknown> | null
  seed_dsls:         string[]
  generations_run:   number
  explanation:       string
  pnl_is:            number[]
  pnl_oos:           number[]
  split_date:        string | null
  overfitting_score: number
  is_overfit:        boolean
  // IC Decay: {"t1": number, "t5": number} — populated by _add_workflow_pnl
  ic_decay?:         Record<string, number | null>
  // Task 3.2: multi-Alpha combined signal (present when pool has ≥ 2 entries)
  combined_metrics?: CombinedAlphaMetrics | null
}

export interface WalkForwardFoldReport {
  fold_idx:     number
  is_start:     string
  is_end:       string
  oos_start:    string
  oos_end:      string
  is_days:      number
  oos_days:     number
  scored_days?: number
  is_sharpe:    number | null
  oos_sharpe:   number | null
  oos_maxdd:    number | null
  oos_turnover: number | null
  oos_ic_ir:    number | null
  overfitting:  number | null
}

export interface WalkForwardResult {
  dsl:              string
  n_folds:          number
  valid_folds?:     number
  mean_oos_sharpe:  number | null
  std_oos_sharpe:   number | null
  min_oos_sharpe:   number | null
  pct_positive:     number | null
  mean_overfitting: number | null
  fold_reports:     WalkForwardFoldReport[]
}

export interface DatasetHealth {
  name:          string
  overall_score: number
  n_tickers:     number
  n_dates:       number
  n_gaps:        number
  n_spikes:      number
  n_zero_volume: number
  mean_nan_pct:  number
  notes:         string[]
}

// ── Fundamentals (FE-10) — GET /api/datasets/{name}/fundamentals ─────────────
export type FundamentalFieldClass = 'valuation' | 'quarterly' | 'event'

export interface FundamentalFieldInfo {
  name:     string
  class:    FundamentalFieldClass
  note:     string
  coverage: number | null          // null = 不适用（非美股数据集）
}

export interface FundamentalTickerStatus {
  ticker:          string
  has_facts:       boolean
  first_filed:     string | null   // 本地事实的最早披露日（历史从哪天开始）
  last_filed:      string | null   // 最近披露日：这批数字从它之后的第一个交易日起可见
  last_period_end: string | null
  stale:           boolean
  fields:          Record<string, boolean> | null   // null = 还没算过，不知道
  synced_at:       string | null
}

export interface DatasetFundamentals {
  dataset:             string
  supported:           boolean
  enabled:             boolean
  identity_configured: boolean
  visibility_rule:     string
  fields:              FundamentalFieldInfo[]
  n_tickers:           number
  n_with_facts:        number
  n_stale:             number
  tickers:             FundamentalTickerStatus[]
}

export interface BacktestRunResponse {
  dsl: string
  report: {
    sharpe_ratio?: number
    annualized_return?: number
    max_drawdown?: number
    mean_ic?: number
    ic_ir?: number
    ann_turnover?: number
    net_returns?: Record<string, number>
  }
}

export type AumBook = {
  initial: number; value: number; cash: number; net: number | null; invested: number | null
  holdings: number | null; turnover: number; fees: number; drawdown: number | null
  orders: number; filled: number; pending: number
}
export type PairedDays = {
  status: 'current' | 'gap' | 'paused'; strategy_id: number; start: string; last: string; next: string
  parent_aum: number; days: number; as_of: string; spec_hash: string; trial: string; code: string; tip: string
  books: { control: AumBook; million: AumBook }
  curve: { day: string; control: number; million: number; benchmark: number }[]
}
export type AumPair = { status: 'disabled' } | { status: 'pending' | 'gap'; start: string } | PairedDays
