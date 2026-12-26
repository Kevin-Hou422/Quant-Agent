import { useWorkspaceStore } from '../../store/workspaceStore'
import OverfitBadge from './OverfitBadge'

interface MetricRow {
  label: string
  isKey: string
  oosKey: string
  fmt?: (v: any) => string
}

const PCT = (v: number | null | undefined) =>
  typeof v !== 'number' || !Number.isFinite(v) ? '—' : `${(v * 100).toFixed(2)}%`
const NUM = (v: number | null | undefined) =>
  typeof v !== 'number' || !Number.isFinite(v) ? '—' : v.toFixed(3)

const ROWS: MetricRow[] = [
  { label: '年化收益', isKey: 'annualized_return', oosKey: 'annualized_return', fmt: PCT },
  { label: '夏普比率',      isKey: 'sharpe_ratio',      oosKey: 'sharpe_ratio',      fmt: NUM },
  { label: '最大回撤',      isKey: 'max_drawdown',      oosKey: 'max_drawdown',      fmt: PCT },
  { label: 'IC 均值',           isKey: 'mean_ic',           oosKey: 'mean_ic',           fmt: NUM },
  { label: 'IC-IR',             isKey: 'ic_ir',             oosKey: 'ic_ir',             fmt: NUM },
  { label: '年化换手',          isKey: 'ann_turnover',      oosKey: 'ann_turnover',      fmt: PCT },
]

export default function MetricsGrid() {
  const { simulationResult } = useWorkspaceStore()

  if (!simulationResult) {
    return (
      <div className="flex items-center justify-center h-full text-slate-600 text-sm">
        暂无回测结果
      </div>
    )
  }

  const is = simulationResult.is_metrics ?? {}
  const oos = simulationResult.oos_metrics ?? {}
  const score = simulationResult.overfitting_score

  // FE-3.2: portfolio beta — from is_metrics or oos_metrics (shown only when non-null)
  const portfolioBeta = (is as any).portfolio_beta ?? (oos as any).portfolio_beta ?? null

  // FE-4.2: Deflated Sharpe (OOS-first) + trial count used for the correction
  const outSample = (oos as Record<string,unknown>).deflated_sharpe
  const dsr = typeof outSample === 'number' && Number.isFinite(outSample)
    ? outSample : (is as Record<string,unknown>).deflated_sharpe
  const nTrials = simulationResult.n_trials_run ?? null

  return (
    <div className="flex flex-col gap-3">
      <div className="flex items-center justify-between">
        <span className="text-xs font-semibold text-slate-400 uppercase tracking-wider">回测指标</span>
        <OverfitBadge score={score} />
      </div>

      <table className="w-full text-xs">
        <thead>
          <tr className="text-slate-500">
            <th className="text-left pb-2 font-medium">指标</th>
            <th className="text-right pb-2 font-medium text-blue-400">样本内</th>
            <th className="text-right pb-2 font-medium text-rose-400">样本外</th>
          </tr>
        </thead>
        <tbody className="divide-y divide-slate-800">
          {ROWS.map(row => {
            const isVal = (is as any)[row.isKey]
            const oosVal = (oos as any)[row.oosKey]
            const fmt = row.fmt ?? NUM

            // Highlight degradation
            let oosClass = 'text-slate-300'
            if (isVal != null && oosVal != null && typeof isVal === 'number' && typeof oosVal === 'number') {
              if (row.isKey === 'sharpe_ratio' && isVal > 0 && oosVal < isVal * 0.6) {
                oosClass = score > 0.6 ? 'text-rose-400' : 'text-amber-400'
              }
            }

            return (
              <tr key={row.label} className="hover:bg-slate-800/50 transition-colors">
                <td className="py-1.5 text-slate-400">{row.label}</td>
                <td className="py-1.5 text-right text-blue-300 font-mono">{fmt(isVal)}</td>
                <td className={`py-1.5 text-right font-mono ${oosClass}`}>{fmt(oosVal)}</td>
              </tr>
            )
          })}
        </tbody>
      </table>

      {/* FE-3.2: 市场敞口 section — shown only when portfolio_beta is available */}
      {Number.isFinite(portfolioBeta) && (
        <div className="border-t border-slate-800 pt-2">
          <p className="text-xs font-semibold text-slate-400 uppercase tracking-wider mb-2">
            市场敞口
          </p>
          <div className="flex items-center justify-between text-xs py-1.5">
            <span className="text-slate-400">{(is as Record<string,unknown>).portfolio_beta != null ? '样本内' : '样本外'}市场贝塔（β）</span>
            <span className={`font-mono font-semibold ${
              Math.abs(portfolioBeta) < 0.1
                ? 'text-emerald-400'
                : Math.abs(portfolioBeta) < 0.3
                  ? 'text-amber-400'
                  : 'text-rose-400'
            }`}>
              {portfolioBeta.toFixed(3)}
            </span>
          </div>
          <p className="text-[10px] text-slate-600 mt-1">
            {Math.abs(portfolioBeta) < 0.1
              ? '接近市场中性'
              : Math.abs(portfolioBeta) < 0.3
                ? '中等市场敞口'
                : '市场敞口较高'}
          </p>
        </div>
      )}

      {/* FE-4.2: Deflated 夏普比率 — multiple-testing-corrected significance */}
      {typeof dsr === 'number' && Number.isFinite(dsr) && (
        <div className="border-t border-slate-800 pt-2">
          <p className="text-xs font-semibold text-slate-400 uppercase tracking-wider mb-2">
            统计显著性
          </p>
          <div className="flex items-center justify-between text-xs py-1.5">
            <span className="text-slate-400">
              {dsr === outSample ? '样本外' : '样本内'}折减夏普概率{nTrials != null ? ` (n=${nTrials})` : ''}
            </span>
            <span className={`font-mono font-semibold ${
              dsr > 0.95
                ? 'text-emerald-400'
                : dsr > 0.5
                  ? 'text-amber-400'
                  : 'text-rose-400'
            }`}>
              {(dsr * 100).toFixed(1)}%
            </span>
          </div>
          <p className="text-[10px] text-slate-600 mt-1">
            {dsr > 0.95
              ? '多重检验校正后达到 95% 水平'
              : dsr > 0.5
                ? '证据偏弱，关注试验次数'
                : '当前证据较弱，关注选择偏差'}
          </p>
        </div>
      )}

      {/* IC 衰减 section */}
      {simulationResult.ic_decay && Object.keys(simulationResult.ic_decay).length > 0 && (
        <div className="mt-1">
          <p className="text-xs text-slate-500 mb-1.5">IC 衰减</p>
          <div className="flex gap-3">
            {Object.entries(simulationResult.ic_decay).map(([k, v]) => (
              <div key={k} className="flex-1 bg-slate-800 rounded-lg px-2 py-1.5 text-center">
                <div className="text-xs text-slate-500">{k}</div>
                <div className="text-sm font-mono text-emerald-400">{NUM(v as number)}</div>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  )
}
