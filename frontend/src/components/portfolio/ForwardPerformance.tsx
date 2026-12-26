import { useEffect, useState } from 'react'
import { apiFetchForwardPerformance } from '../../api/client'
import type { ForwardPerformanceDay } from '../../types'

const labels: Record<string, string> = {
  pending_review: '修订待复核', incomplete: '资料未齐', unreconciled: '对账待核对',
  original: '原始结果', confirmed: '已确认修订',
}
const missing: Record<string, string> = {
  'costs.broker_fees': '券商费用', 'net_return.broker': '券商收益',
  invalid_performance_fields: '业绩字段', 'return_basis.session': '收益区间',
}

export default function ForwardPerformance({ sid }: { sid: number }) {
  const [days, setDays] = useState<ForwardPerformanceDay[]>()
  const [error, setError] = useState('')
  useEffect(() => {
    let active = true
    apiFetchForwardPerformance(sid)
      .then(r => { if (active) setDays(r.data) })
      .catch(() => { if (active) setError('读取失败，请重新展开策略重试') })
    return () => { active = false }
  }, [sid])
  return <section className="text-xs text-slate-300">
    <h3 className="mb-1 font-semibold">正式前向结算</h3>
    {error || (!days ? '读取中…' : days.length === 0 ? '暂无正式结算记录' :
      <ul className="max-h-44 overflow-auto">{days.slice().reverse().map(d =>
        <li key={d.outcome_date}>{d.decision_date} → {d.outcome_date} · {labels[d.status] ?? d.status}
          {' · 券商净收益 '}{typeof d.broker_return === 'number' && Number.isFinite(d.broker_return)
            ? (100 * d.broker_return).toFixed(2) + '%' : '—'}
          {d.missing.length > 0 && ' · 待核对 ' + d.missing.map(k => missing[k] ?? k).join('、')}
          {d.status === 'incomplete' && typeof d.observed_slice_change === 'number' && Number.isFinite(d.observed_slice_change) &&
            <span className="text-amber-300"> · 切片净值变动 {(100*d.observed_slice_change).toFixed(2)}%（观察值，费用待核）</span>}
          {d.pending_revision_ids.length > 0 && ' · 修订 #' + d.pending_revision_ids.join('、#')}
        </li>)}</ul>)}
  </section>
}
