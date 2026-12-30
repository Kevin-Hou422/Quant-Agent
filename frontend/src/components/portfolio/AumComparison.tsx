import { useEffect, useState } from 'react'
import ReactECharts from 'echarts-for-react'
import { RefreshCw } from 'lucide-react'
import { apiFetchAumPair } from '../../api/client'
import type { AumPair, AumBook, PairedDays } from '../../types'

const states = { current: '已归档', gap: '决策缺口', paused: '已暂停', pending: '等待首日', disabled: '尚未启用' }
const fmt = (n: number | null, digits = 2) => n == null ? '—' :
  n.toLocaleString('zh-CN', { minimumFractionDigits: digits, maximumFractionDigits: digits })
const pct = (n: number | null) => n == null ? '—' : fmt(n * 100) + '%'
const dollars = (n: number) => '$' + fmt(n)
const labels = ['1 万美元', '100 万美元', '等权基准']

function Curve({ curve }: Pick<PairedDays, 'curve'>) {
  return <ReactECharts style={{ height: 255 }} notMerge option={{
    animation: false, color: ['#a78bfa', '#2dd4bf', '#94a3b8'],
    legend: { top: 4, left: 0, textStyle: { color: '#cbd5e1', fontSize: 13 } },
    grid: { left: 6, right: 40, bottom: 10, top: 52, containLabel: true },
    tooltip: { trigger: 'axis', confine: true, valueFormatter: (n: number) => pct(n) },
    xAxis: { type: 'category', boundaryGap: false, data: curve.map(r => r.day),
      axisLabel: { color: '#94a3b8', hideOverlap: true, formatter: (day: string) => day.slice(5) }, axisLine: { lineStyle: { color: '#334155' } } },
    yAxis: { type: 'value', axisLabel: { formatter: pct, color: '#94a3b8' },
      splitLine: { lineStyle: { color: '#1e293b' } } },
    series: (['control', 'million', 'benchmark'] as const).map((key, i) => ({
      name: labels[i], type: 'line', symbol: 'none', data: curve.map(r => r[key]),
      lineStyle: { width: i === 2 ? 1.5 : 2.5, type: i === 2 ? 'dashed' : 'solid' },
    })),
  }} />
}

function Results({ data }: { data: PairedDays }) {
  const { control: small, million: big } = data.books
  const settled = data.days > 0
  const benchmark = data.curve[data.curve.length - 1].benchmark
  const rows: [string, (b: AumBook) => string][] = [
    ['收盘权益', b => dollars(b.value)], ['可用现金', b => dollars(b.cash)],
    ['累计净收益', b => pct(b.net)],
    ['超额收益 · 相对等权', b => b.net == null ? '—' : fmt(100 * (b.net - benchmark)) + ' 个百分点'],
    ['最大回撤', b => pct(b.drawdown)], ['日均资金利用率', b => pct(b.invested)],
    ['日均持股数', b => fmt(b.holdings)], ['累计双边换手率', b => settled ? pct(b.turnover) : '—'],
    ['累计模型费用', b => settled ? dollars(b.fees) : '—'],
    ['费用 / 初始资金', b => settled ? pct(b.fees / b.initial) : '—'],
    ['有成交 / 到期委托', b => settled ? b.filled + ' / ' + b.orders : '—'],
    ['下一交易日委托', b => String(b.pending)],
  ]
  return <>
    <p className="mt-3 text-sm text-teal-300">moomoo 父策略 #{data.strategy_id} · 执行切片 {dollars(data.parent_aum)} · 下表为内部模拟</p>
    <p className="mt-2 text-sm text-slate-400">{data.start} 至 {data.last} · 共同结算 {data.days} 日 · 下一交易日 {data.next}</p>
    {data.status === 'gap' && <p role="alert" className="mt-3 text-amber-300">决策记录有缺口，以下结果截至 {data.last}。请核对调度告警。</p>}
    <div className="mt-5 grid grid-cols-1 gap-3 @md:grid-cols-3">
      {[[labels[0], pct(small.net)], [labels[1], pct(big.net)], ['等权基准', settled ? pct(benchmark) : '—']].map(([k, v], i) =>
        <div key={k} className="rounded-xl border border-slate-800 bg-slate-900/70 px-4 py-3">
          <div className="text-sm text-slate-300">{k}</div>
          <strong className={'block mt-1 text-2xl tabular-nums ' + ['text-violet-300', 'text-teal-300', 'text-slate-200'][i]}>{v}</strong>
        </div>)}
    </div>
    {settled ? <div className="mt-4 rounded-xl border border-slate-800 bg-slate-900/40 p-3">
      <h3 className="mb-2 font-medium">累计收益走势</h3><Curve curve={data.curve} />
    </div> : <p className="my-4 text-slate-300">首日委托已冻结，等待首个共同结算日。</p>}
    <div className="mt-5 overflow-x-auto rounded-xl border border-slate-800">
      <table className="w-full whitespace-nowrap text-right text-sm tabular-nums">
        <thead className="bg-slate-900 text-slate-200"><tr><th className="p-3 text-left">对照指标</th>
          <th className="p-3 text-violet-300">{labels[0]}</th><th className="p-3 text-teal-300">{labels[1]}</th></tr></thead>
        <tbody>{rows.map(([k, format]) => <tr key={k} className="border-t border-slate-800 hover:bg-slate-900">
          <th scope="row" className="p-3 text-left font-normal text-slate-400">{k}</th>
          <td className="p-3">{format(small)}</td><td className="p-3">{format(big)}</td>
        </tr>)}</tbody>
      </table>
    </div>
    <p className="mt-4 text-sm leading-6 text-slate-400">等权基准采用同一股票池的每日收盘收益，按日复利。双边换手率按买卖成交金额合计除以前日权益逐日累加。</p>
    <details className="mt-4 break-all text-sm text-slate-400"><summary className="cursor-pointer">试验登记与行情版本</summary>
      <div className="mt-2 space-y-2 font-mono"><p>行情时点 {data.as_of}</p><p>代码版本 {data.code}</p>
        <p>试验编号 {data.trial}</p><p>父规格 {data.spec_hash}</p><p>账本摘要 {data.tip}</p></div>
    </details>
  </>
}

export default function AumComparison() {
  const [data, setData] = useState<AumPair>()
  const [error, setError] = useState(false)
  const [seq, setSeq] = useState(0)
  useEffect(() => {
    let active = true
    apiFetchAumPair().then(r => { if (active) setData(r.data) })
      .catch(() => { if (active) setError(true) })
    return () => { active = false }
  }, [seq])
  return <section className="@container h-full overflow-auto bg-slate-950 text-slate-200">
    <div className="mx-auto max-w-5xl p-5">
      <div className="flex flex-wrap items-center gap-3">
        <h2 className="text-xl font-semibold">资金规模对照</h2>
        {data && <span className={'rounded px-2 py-1 text-sm ' + (data.status === 'current' ? 'bg-teal-950 text-teal-300' : 'bg-slate-800 text-slate-300')}>{states[data.status]}</span>}
        <button onClick={() => { setData(undefined); setError(false); setSeq(s => s + 1) }}
          className="ml-auto flex items-center gap-2 rounded-lg border border-slate-700 px-3 py-2 text-sm hover:bg-slate-800">
          <RefreshCw size={15} />刷新</button>
      </div>
      <p className="mt-2 text-sm leading-6 text-slate-400">12 个月动量 · 两组内部模拟共用行情和信号。moomoo 成交与费用在执行账本单列。</p>
      {error ? <p className="mt-6 text-amber-300" role="alert">对照数据读取失败，请核对账本、登记与服务状态后刷新。</p>
        : !data ? <p className="mt-6">读取中…</p> : 'books' in data ? <Results data={data} /> :
          <div className="mt-6 rounded-xl border border-dashed border-slate-700 p-6 text-slate-300">
            {data.status === 'disabled' ? '1 万与 100 万美元配对观察尚未启用。启用后在此比较净收益、资金利用率及交易成本。'
              : data.status === 'pending' ? '计划首日 ' + data.start + '，等待正式决策。' : '缺少首日记录，请核对 ' + data.start + ' 的调度告警。'}
          </div>}
    </div>
  </section>
}
