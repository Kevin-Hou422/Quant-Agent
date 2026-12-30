import { isAxiosError } from 'axios'
import { useCallback, useEffect, useMemo, useState } from 'react'
import {
  Layers, Check, X, RefreshCw, PlusCircle, ShieldCheck, ShieldAlert,
  Gauge, Percent, ChevronDown, ChevronRight,
} from 'lucide-react'
import {
  apiFetchStrategiesPending, apiFetchStrategies, apiProposeStrategy,
  apiExperimentDecision, apiApproveStrategy, apiRejectStrategy, apiActivateStrategy, apiStartIntegration, apiVerifyStrategy,
} from '../../api/client'
import type { StrategyConfigItem } from '../../types'
import TradingRealityPanel from './TradingRealityPanel'
import ExecutionPanel from './ExecutionPanel'
import AumComparison from './AumComparison'
import ForwardPerformance from './ForwardPerformance'

/**
 * FE-PM (Phase PM.7): 组合策略配置控制台。
 * 审批对象 = **一份组合策略配置**（成分 + 每因子配额 + 策略门 verdict + 风控 + 换手），
 * 不是单因子。对齐后端 /strategies/{propose,pending,list,{id},approve,reject}。
 */

// 2026-10-22 C6：运行状态分三种，权限由后端给（verified / permissions），前端不从字样猜"是否已验证"
const STATUS_STYLE: Record<string, string> = {
  pending_admit:   'bg-orange-900/50 text-orange-300',
  proposed:        'bg-amber-900/50 text-amber-400',
  approved:        'bg-sky-900/50 text-sky-400',
  integration:     'bg-indigo-900/50 text-indigo-300',
  paper_running:   'bg-teal-900/50 text-teal-300',
  verified_active: 'bg-emerald-900/60 text-emerald-400',
  active:          'bg-slate-800 text-slate-400',      // 旧字样：未验证、无规格
  retired:         'bg-slate-800 text-slate-400',
  rejected:        'bg-rose-900/50 text-rose-400',
}

/** 运行中的状态（与后端 strategy_states.RUNNING_STATES 一致） */
export const RUNNING_STATES = ['integration', 'paper_running', 'verified_active']

const GATE_LABEL: Record<string, string> = {
  frozen_spec: '冻结规格', procedure_oos: '流程滚动前推', fundamentals_quality: '基本面质量',
  fundamentals_policy: '基本面规则', research_boundary: '研究边界',
}

function num(v: unknown, d = 3): string {
  return typeof v === 'number' && Number.isFinite(v) ? v.toFixed(d) : '—'
}

function Stat({ label, value, tone }: { label: string; value: string; tone?: string }) {
  return (
    <div className="flex flex-col">
      <span className="text-[9px] tracking-wider text-slate-500">{label}</span>
      <span className={`text-[12px] font-mono ${tone ?? 'text-slate-200'}`}>{value}</span>
    </div>
  )
}

function errorMessage(e: unknown): string {
  const detail = isAxiosError(e) ? e.response?.data?.detail : undefined
  return typeof detail === 'string' ? detail : e instanceof Error ? e.message : String(e)
}

type ExperimentScope = {
  factor_id: string
  report_sha256: string
  factor_gate: { passed: boolean; dsl: string; reasons: string[]; valid_folds: number; n_folds: number }
}

type Decision = 'admit' | 'approve' | 'approve_activate' | 'activate' | 'integration' | 'verify' | 'reject'

type GateResult = { evaluated?: boolean; passed?: boolean; error?: string; detail?: string }

export function StrategyCard({ cfg, onDecision, busy }: {
  cfg: StrategyConfigItem
  onDecision: (id: number, action: Decision) => void
  busy: boolean
}) {
  const [open, setOpen] = useState(false)
  const v = cfg.verdict || {}
  const r = cfg.risk_report || {}
  // 2026-10-22 C1：verdict.passed 是**最终**结论（必须的门都评估了且都过了）；各门原始结论在 verdict.gates
  const gatePassed = Boolean((v as { passed?: boolean }).passed) && cfg.passed
  const gates = (v['gates'] ?? {}) as Record<string, GateResult>
  const weights = cfg.combo_weights || {}
  const totalW = Object.values(weights).reduce((a, b) => a + Math.abs(b), 0) || 1
  const scope = v.experiment_scope as ExperimentScope | undefined
  const isAdmission = cfg.status === 'pending_admit'
  const isProposed = cfg.status === 'proposed'
  const isApproved = cfg.status === 'approved'
  const isIntegration = cfg.status === 'integration'
  const isPaperRunning = cfg.status === 'paper_running'
  const specHash = typeof v['spec_hash'] === 'string' ? (v['spec_hash'] as string) : ''

  return (
    <li className="border border-slate-800 rounded-lg bg-slate-900/40">
      {/* header */}
      <div className="flex flex-wrap items-center gap-2 px-4 py-3 border-b border-slate-800">
        <button aria-label="策略详情" aria-expanded={open} onClick={() => setOpen(o => !o)} className="text-slate-500 hover:text-slate-300">
          {open ? <ChevronDown size={14} /> : <ChevronRight size={14} />}
        </button>
        <Layers size={13} className="text-violet-400" />
        <span className="text-xs font-semibold text-slate-200">策略 #{cfg.id}</span>
        {cfg.name && <span className="text-[10px] text-slate-500">{cfg.name}</span>}
        <span className={`text-[10px] font-semibold px-1.5 py-0.5 rounded ${STATUS_STYLE[cfg.status] ?? 'bg-slate-800 text-slate-400'}`}>
          {cfg.status_label ?? cfg.status}
        </span>
        <span className="ml-2 flex items-center gap-1 text-[10px]">
          {gatePassed
            ? <><ShieldCheck size={12} className="text-emerald-400" /><span className="text-emerald-400">必须的门全过</span></>
            : <><ShieldAlert size={12} className="text-amber-400" /><span className="text-amber-400">必须的门未全过</span></>}
        </span>
        {Object.entries(gates).map(([name, g]) => (
          <span key={name} data-testid={`gate-${name}`}
            title={g.error || g.detail || ''}
            className={`text-[10px] px-1 rounded ${
              !g.evaluated ? 'bg-slate-800 text-slate-400'
              : g.passed ? 'bg-emerald-950 text-emerald-400' : 'bg-rose-950 text-rose-300'}`}>
            {GATE_LABEL[name] ?? name}：{!g.evaluated ? '未评估' : g.passed ? '过' : '未过'}
          </span>
        ))}
        {/* TR.4 进 PAPER 分级：A=严门全过 B=未过但Sharpe>0 C=不合格 */}
        {typeof v['paper_grade'] === 'string' && (
          <span
            title="TR.4 进 PAPER 分级：A=严门全过 · B=未过但 Sharpe>0 · C=不合格（实验模式下仍放行以收前向证据）"
            className={`text-[10px] font-bold px-1.5 py-0.5 rounded ${
              v['paper_grade'] === 'A' ? 'bg-emerald-900/60 text-emerald-300'
              : v['paper_grade'] === 'B' ? 'bg-amber-900/60 text-amber-300'
              : 'bg-rose-900/60 text-rose-300'}`}
          >
            {String(v['paper_grade'])} 级
          </span>
        )}
        {/* 外部审查 2026-10-18 F07：可执行规格的哈希 —— 每日循环只按这一份交易 */}
        <span title={specHash || '没有可执行规格：每日循环不会按它调仓，需要重新提案'}
          className={`text-[10px] font-mono ${specHash ? 'text-slate-500' : 'text-rose-400'}`}>
          {specHash ? `规格 ${specHash.slice(0, 12)}` : '无规格'}
        </span>
        <span className="ml-auto text-[10px] text-slate-500">{cfg.factors.length} 因子 · ${cfg.aum.toLocaleString()}</span>
      </div>

      {scope && (
        <div className="px-3 py-2 text-[11px] space-y-1 bg-orange-950/20 text-amber-200">
          <p>实验准入 · 仅限本策略 SIMULATE · 候选 #{scope.factor_id} · {scope.factor_gate.dsl}</p>
          <p>因子严格门{scope.factor_gate.passed ? '通过' : '未通过'} · 有效折 {scope.factor_gate.valid_folds}/{scope.factor_gate.n_folds} · {scope.factor_gate.reasons.join('；')}</p>
          <p className="break-all font-mono">规格摘要 <span className="select-all">{specHash}</span></p>
          <details>
            <summary className="cursor-pointer">核对执行规格、预登记条件与研究原始结果</summary>
            <pre className="text-slate-300 whitespace-pre-wrap break-all">{JSON.stringify({
              executable_spec: v.executable_spec, validation_design: v.validation_design,
              experiment_scope: scope, gates, risk_report: r,
            }, null, 2)}</pre>
          </details>
        </div>
      )}
      {/* key stats row */}
      <div className="grid grid-cols-4 gap-3 px-3 py-2 border-b border-slate-800/60">
        <Stat label="冻结规格 · 夏普" value={num(v['sharpe'])} />
        <Stat label="冻结规格 · 折减夏普概率" value={num(v['deflated_sharpe'])} tone={Number(v['deflated_sharpe']) > 0.9 ? 'text-emerald-300' : 'text-slate-200'} />
        <Stat label="冻结规格 · 夏普 t" value={num(v['t_stat'], 2)} tone={Number(v['t_stat']) >= 3 ? 'text-emerald-300' : 'text-slate-200'} />
        <Stat label={v.pbo_method === "single_factor" ? "过拟合概率（单因子）" : typeof v.pbo_method === 'string' ? `PBO（${v.pbo_method}）` : 'PBO'} value={v['pbo'] == null ? '—' : num(v['pbo'], 2)} tone={Number(v['pbo']) > 0.5 ? 'text-rose-300' : 'text-slate-200'} />
      </div>

      {(v.procedure_oos as {evaluated?: boolean} | undefined)?.evaluated === true && (
        <div className="grid grid-cols-4 gap-3 px-3 py-2 border-b border-slate-800/60">
          <Stat label="滚动样本外 · 夏普" value={num((v.procedure_oos as GateResult & {sharpe?: number}).sharpe)} />
          <Stat label="滚动样本外 · 折减夏普概率" value={num((v.procedure_oos as {deflated_sharpe?: number}).deflated_sharpe)} />
          <Stat label="滚动样本外 · 夏普 t" value={num((v.procedure_oos as {t_stat?: number}).t_stat, 2)} />
          <Stat label="样本外评分日" value={num((v.procedure_oos as {scored_days?:number}).scored_days, 0)} />
        </div>
      )}
      {open && (
        <div className="px-3 py-2 space-y-3">
          {['paper_running', 'verified_active', 'retired'].includes(cfg.status) && <ForwardPerformance key={cfg.id} sid={cfg.id} />}
          {/* composition */}
          <div>
            <div className="text-[10px] uppercase tracking-wider text-slate-500 mb-1">因子及组合权重</div>
            <div className="space-y-1">
              {Object.entries(weights).map(([f, w]) => (
                <div key={f} className="flex items-center gap-2">
                  <span className="text-[11px] font-mono text-slate-400 w-24 truncate">因子 {f}</span>
                  <div className="flex-1 h-2 bg-slate-800 rounded overflow-hidden">
                    <div className="h-full bg-violet-600" style={{ width: `${(Math.abs(w) / totalW) * 100}%` }} />
                  </div>
                  <span className="text-[10px] font-mono text-slate-400 w-14 text-right">{num(w, 3)}</span>
                </div>
              ))}
              {Object.keys(weights).length === 0 && <span className="text-[11px] text-slate-500">（无配额数据）</span>}
            </div>
          </div>

          {/* risk + horizon */}
          <div className="grid grid-cols-3 gap-3">
            <Stat label="单票削(次)" value={String(r['n_name_clipped'] ?? '—')} />
            <Stat label="行业缩(次)" value={String(r['n_sector_scaled'] ?? '—')} />
            <Stat label="总敞口缩放（日）" value={String(r['n_gross_scaled'] ?? '—')} />
            <Stat label="波动率缩放" value={num(r['vol_scalar'], 3)} />
            <Stat label="年化换手" value={num(cfg.turnover_ann, 2)} />
            <Stat label="无交易带" value={num(cfg.no_trade_band, 4)} />
          </div>

          {/* gate reasons */}
          {Array.isArray((v as { reasons?: string[] }).reasons) && (v as { reasons?: string[] }).reasons!.length > 0 && (
            <div className="text-[10px] text-amber-400/90">
              未过原因：{(v as { reasons?: string[] }).reasons!.join('；')}
            </div>
          )}

          {/* lineage */}
          {cfg.decisions && cfg.decisions.length > 0 && (
            <div className="text-[10px] text-slate-500">
              谱系：{cfg.decisions.map((d, i) => (
                <span key={i}>{d.decision}（{d.from_status}→{d.to_status}）{i < cfg.decisions!.length - 1 ? ' · ' : ''}</span>
              ))}
            </div>
          )}
        </div>
      )}

      {/* actions for proposed */}
      {(isAdmission || isProposed) && (
        <div className="flex items-center gap-2 px-3 py-2 border-t border-slate-800">
          <button onClick={() => onDecision(cfg.id, isAdmission ? 'admit' : 'approve')} disabled={busy || (isAdmission && !scope)}
            className="flex items-center gap-1 text-[11px] px-2 py-1 rounded bg-sky-900/50 text-sky-400 hover:bg-sky-900/80 transition-colors disabled:opacity-40">
            <Check size={12} /> {isAdmission ? '准入实验因子并提案' : '批准'}
          </button>
          {!scope && isProposed && <button onClick={() => onDecision(cfg.id, 'approve_activate')} disabled={busy}
            className="flex items-center gap-1 text-[11px] px-2 py-1 rounded bg-emerald-800/60 text-emerald-300 hover:bg-emerald-700 transition-colors disabled:opacity-40">
            <Gauge size={12} /> 批准并开始纸交易（收集证据，未验证）
          </button>}
          <button onClick={() => onDecision(cfg.id, 'reject')} disabled={busy}
            className="flex items-center gap-1 text-[11px] px-2 py-1 rounded bg-rose-900/50 text-rose-400 hover:bg-rose-900/80 transition-colors disabled:opacity-40">
            <X size={12} /> 拒绝
          </button>
        </div>
      )}
      {(isApproved || isIntegration) && (
        <div className="flex items-center gap-2 px-3 py-2 border-t border-slate-800">
          {isApproved && (
            <button onClick={() => onDecision(cfg.id, 'integration')} disabled={busy}
              className="flex items-center gap-1 text-[11px] px-2 py-1 rounded bg-indigo-900/60 text-indigo-300 hover:bg-indigo-800 transition-colors disabled:opacity-40">
              <Gauge size={12} /> 进入工程联调（不计证据）
            </button>
          )}
          {(!scope || isIntegration) && <button onClick={() => onDecision(cfg.id, 'activate')} disabled={busy}
            className="flex items-center gap-1 text-[11px] px-2 py-1 rounded bg-teal-800/60 text-teal-200 hover:bg-teal-700 transition-colors disabled:opacity-40">
            <Gauge size={12} /> 开始纸交易（收集证据，未验证）
          </button>}
        </div>
      )}
      {isPaperRunning && (
        <div className="flex items-center gap-2 px-3 py-2 border-t border-slate-800">
          <button onClick={() => onDecision(cfg.id, 'verify')} disabled={busy}
            className="flex items-center gap-1 text-[11px] px-2 py-1 rounded bg-emerald-800/60 text-emerald-300 hover:bg-emerald-700 transition-colors disabled:opacity-40">
            <ShieldCheck size={12} /> 申请验证（按预登记设计过门）
          </button>
        </div>
      )}
    </li>
  )
}

type PMTab = 'configs' | 'reality' | 'execution' | 'aum'

function TabBar({ tab, setTab }: { tab: PMTab; setTab: (t: PMTab) => void }) {
  const item = (t: PMTab, label: string) => (
    <button
      key={t}
      onClick={() => setTab(t)}
      className={`px-3 py-2 text-xs font-medium border-b-2 transition-colors ${
        tab === t
          ? 'text-violet-300 border-violet-500'
          : 'text-slate-400 border-transparent hover:text-slate-200'}`}
    >
      {label}
    </button>
  )
  return (
    <div className="flex items-center gap-1 overflow-x-auto whitespace-nowrap px-4 border-b border-slate-800 bg-slate-950 shrink-0">
      {item('configs', '策略配置')}
      {item('reality', '交易条件')}
      {item('execution', '执行监控')}
      {item('aum', '资金对照')}
    </div>
  )
}

export default function PortfolioView() {
  const [tab, setTab]         = useState<PMTab>('configs')
  const [pending, setPending] = useState<StrategyConfigItem[]>([])
  const [others, setOthers]   = useState<StrategyConfigItem[]>([])
  const [loading, setLoading] = useState(true)
  const [busy, setBusy]       = useState(false)
  const [error, setError]     = useState<string | null>(null)

  const refresh = useCallback(async () => {
    setLoading(true)
    try {
      const [p, all] = await Promise.all([apiFetchStrategiesPending(), apiFetchStrategies()])
      setPending(p.data)
      setOthers(all.data.filter(c => !['pending_admit', 'proposed'].includes(c.status)))
      setError(null)
    } catch (e) {
      setPending([]); setOthers([]); setError(errorMessage(e))
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => { refresh() }, [refresh])

  const propose = useCallback(async () => {
    setBusy(true); setError(null)
    try {
      await apiProposeStrategy()
      await refresh()
    } catch (e) {
      setError(errorMessage(e))
    } finally {
      setBusy(false)
    }
  }, [refresh])

  // 外部审查 2026-10-18 F14：逐项 busy 锁 —— 一张卡的请求在途时，它的按钮不能再点（连点两下 = 两次审批请求）
  const [busyId, setBusyId] = useState<number | null>(null)
  const decide = useCallback(async (id: number, action: Decision) => {
    if (busyId !== null || busy) return
    let reason = ''
    if (action === 'reject') {
      const r = window.prompt('拒绝原因（可选）：')
      if (r === null) return                     // 点"取消" = 不拒绝了，不是"原因为空的拒绝"
      reason = r
    }
    setBusyId(id); setError(null)
    try {
      const cfg = [...pending, ...others].find(c => c.id === id)
      if (!cfg) return
      if (action === 'reject') await apiRejectStrategy(id, reason)
      else if (cfg.verdict.experiment_scope) {
        if (action === 'approve_activate') return
        const title = { admit: '准入实验因子并提案', approve: '批准策略', integration: '进入工程联调',
          activate: '开始纸交易并收集证据', verify: '申请验证' }[action]
        const actor = window.prompt(`策略 #${id} · ${title} · 操作人`)?.trim()
        if (!actor || actor === 'human') return
        const note = window.prompt(`${title} · 决策理由`)?.trim()
        if (!note) return
        const hash = window.prompt(`${title} · 请粘贴已复核的完整 spec_hash`)?.trim()
        if (!hash) return
        if (hash !== cfg.verdict.spec_hash) throw new Error('规格摘要有差异，请刷新后重新核对')
        await apiExperimentDecision(id, action, { actor, reason: note, spec_hash: hash })
      }
      else if (action === 'activate') await apiActivateStrategy(id, '')
      else if (action === 'integration') await apiStartIntegration(id, '')
      else if (action === 'verify') await apiVerifyStrategy(id, '')
      else await apiApproveStrategy(id, action === 'approve_activate', '')
      await refresh()
    } catch (e) {
      setError(errorMessage(e))
    } finally {
      setBusyId(null)
    }
  }, [refresh, busy, busyId, pending, others])

  const active = useMemo(() => others.filter(c => RUNNING_STATES.includes(c.status)), [others])

  // FE-TR / FE-12：交易条件、执行监控作为并列标签页（不再加顶层导航）
  if (tab !== 'configs') {
    return (
      <div className="h-full flex flex-col bg-slate-950">
        <TabBar tab={tab} setTab={setTab} />
        <div className="flex-1 min-h-0">
          {tab === 'aum' ? <AumComparison /> : tab === 'reality' ? <TradingRealityPanel /> : <ExecutionPanel />}
        </div>
      </div>
    )
  }

  return (
    <div className="h-full overflow-y-auto bg-slate-950">
      <TabBar tab={tab} setTab={setTab} />
      <div className="p-4">
      {/* header */}
      <div className="flex flex-wrap items-center gap-3 mb-4">
        <Layers size={18} className="text-violet-400" />
        <h1 className="text-sm font-bold text-slate-100">组合策略配置</h1>
        <span className="text-[11px] text-slate-500">常规提案取自 PAPER 因子池，实验草案经本地复核后进入待审批队列</span>
        <button onClick={propose} disabled={busy || busyId !== null}
          className="ml-auto flex items-center gap-1.5 text-xs px-3 py-1.5 rounded-lg bg-violet-700 hover:bg-violet-600 disabled:opacity-40 text-white transition-colors">
          <PlusCircle size={13} /> {busy ? '构建中…' : '提出新策略配置'}
        </button>
        <button onClick={refresh} className="flex items-center gap-1 text-[11px] text-slate-400 hover:text-slate-200 transition-colors">
          <RefreshCw size={12} /> 刷新
        </button>
      </div>

      {error && <div className="mb-3 px-3 py-2 rounded bg-rose-950/40 text-[11px] text-rose-400">{error}</div>}

      {/* active banner */}
      {active.length > 0 && (
        <div className="mb-4 px-3 py-2 rounded-lg bg-emerald-950/30 border border-emerald-900/50 text-[11px] text-emerald-300 flex items-center gap-2">
          <Percent size={13} /> 当前在模拟账户交易的配置：{active.map(c => `#${c.id}（${c.status_label ?? c.status}）`).join(', ')} —— run_portfolio 只交易其成分。
        </div>
      )}

      {loading ? (
        <div className="text-[11px] text-slate-500 px-1">加载中…</div>
      ) : (
        <>
          {/* pending */}
          <section className="mb-6">
            <div className="flex items-center gap-2 mb-2">
              <span className="text-xs font-semibold text-slate-300">待审批</span>
              <span className="text-[10px] font-semibold px-1.5 py-0.5 rounded bg-amber-900/50 text-amber-400">{pending.length}</span>
            </div>
            {pending.length === 0 ? (
              <div className="text-[11px] text-slate-500 px-1 py-3 border border-dashed border-slate-800 rounded-lg">
                暂无待审批策略。点「提出新策略配置」，系统会从当前 PAPER 因子构建一份（边际准入→合成→策略门→风控→换手）。
              </div>
            ) : (
              <ul className="space-y-2">
                {pending.map(c => <StrategyCard key={c.id} cfg={c} onDecision={decide} busy={busy || busyId !== null} />)}
              </ul>
            )}
          </section>

          {/* history / active */}
          {others.length > 0 && (
            <section>
              <div className="text-xs font-semibold text-slate-300 mb-2">已批准 / 在交易 / 历史</div>
              <ul className="space-y-2">
                {others.map(c => <StrategyCard key={c.id} cfg={c} onDecision={decide} busy={busy || busyId !== null} />)}
              </ul>
            </section>
          )}
        </>
      )}
      </div>
    </div>
  )
}
