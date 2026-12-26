import { useEffect, useState } from 'react'
import { ArrowUpRight, RefreshCw, Activity, Clock3, ShieldCheck, ListOrdered, TrendingUp } from 'lucide-react'
import { apiFetchStrategies, apiFetchExecutionStatus, apiFetchSchedulerStatus } from '../../api/client'
import type { StrategyConfigItem, ExecutionStatus, SchedulerStatus } from '../../types'
import { useWorkspaceStore } from '../../store/workspaceStore'

type MetricSet = { scored_days?: number; sharpe?: number; t_stat?: number; deflated_sharpe?: number;
  evaluated?: boolean; segments?: Array<{ start: string; end: string; sharpe: number }> }
type Data = { strategies?: StrategyConfigItem[]; execution?: ExecutionStatus; scheduler?: SchedulerStatus; at: string }
const fmt = (v: unknown, n = 3) => typeof v === 'number' && Number.isFinite(v) ? v.toFixed(n) : '—'
const statuses: Record<string, string> = {
  pending_admit: '等待准入', proposed: '等待审批', approved: '已批准 · 未运行', integration: '工程联调',
  paper_running: '模拟运行 · 待验证', verified_active: '已验证运行', retired: '已退役', rejected: '已拒绝',
}

export function Study({ cfg }: { cfg: StrategyConfigItem }) {
  const frozen = cfg.verdict as MetricSet
  const raw = cfg.verdict.procedure_oos as MetricSet | undefined
  const oos = raw?.evaluated === true ? raw : undefined
  const folds = oos?.segments ?? []
  const max = Math.max(1, ...folds.map(f => Number.isFinite(f.sharpe) ? Math.abs(f.sharpe) : 0))
  const positive = folds.filter(f => Number.isFinite(f.sharpe) && f.sharpe > 0).length
  const valid = folds.length > 0 && folds.every(f => Number.isFinite(f.sharpe))
  const spec = cfg.verdict.executable_spec as { factors?: Record<string, string> } | undefined
  const hash = cfg.verdict.spec_hash
  const passed = cfg.passed === true && cfg.verdict.passed === true
  return <>
    <div className="studyTitle">
      <div><span className="kicker">策略 #{cfg.id} · {cfg.status_label || statuses[cfg.status] || cfg.status}</span>
        <h2>{cfg.name || '策略配置'} <span className={passed ? 'ok' : 'warn'}>{passed ? '严格门通过' : '严格门未全过'}</span></h2>
      </div>
      <div className="amount"><small>策略资金 · 美元</small><strong>{Number.isFinite(cfg.aum) ? cfg.aum.toLocaleString('en-US') : '—'}</strong></div>
    </div>
    <div className="identity"><code>{Object.values(spec?.factors ?? {}).join('  ·  ') || cfg.factors.join(' / ')}</code>
      <span title={typeof hash === 'string' ? hash : ''}>规格 {typeof hash === 'string' ? hash.slice(0,12) : '—'}</span>
    </div>
    <div className="studies">
      <section className="board">
        <h3>研究结果 <small>历史回测</small></h3>
        <table><thead><tr><th>指标</th><th>冻结规格</th><th>滚动样本外</th></tr></thead>
          <tbody>{([['评分日','scored_days',0],['年化夏普','sharpe',3],['折减夏普概率','deflated_sharpe',3],['夏普 t 值','t_stat',2]] as const).map(([name,key,n]) =>
            <tr key={key}><td>{name}</td><td>{fmt(frozen[key],n)}</td><td>{fmt(oos?.[key],n)}</td></tr>)}</tbody>
        </table>
        <p>冻结规格在选择段上评分。滚动样本外逐折重估交易参数。正式前向结算单独记录。</p>
      </section>
      <section className="board">
        <h3>分折夏普 <small>{valid ? positive + ' / ' + folds.length + ' 折为正' : '资料待齐'}</small></h3>
        {valid ? <div className="folds">{folds.map((f,i) => {
          const width = Math.abs(f.sharpe) / max * 49
          return <div className="fold" key={i} title={f.start + ' 至 ' + f.end}>
            <span>第 {i+1} 折</span><div className="track"><i style={{ left: (f.sharpe < 0 ? 50-width : 50) + '%', width: width + '%', background: f.sharpe < 0 ? '#fd9f91' : '#55d8bb' }} /></div>
            <b className={f.sharpe < 0 ? 'loss' : ''}>{fmt(f.sharpe,2)}</b>
          </div>
        })}</div> : <p>等待完整的滚动样本外分折结果。</p>}
        {valid && <p>{folds[0].start} 至 {folds[folds.length-1].end} · 中线为零</p>}
      </section>
    </div>
  </>
}

export default function Overview() {
  const go = useWorkspaceStore(s => s.setActiveView)
  const [data,setData] = useState<Data>()
  const [revision,refresh] = useState(0)
  useEffect(() => {
    let live = true
    let busy = false
    let deadline: number | undefined
    const read = async () => {
      if (!live || busy) return
      busy = true
      deadline = window.setTimeout(() => {
        if (live) setData({ at: '连接超时' })
      }, 15000)
      const [s,e,t] = await Promise.allSettled([apiFetchStrategies(),apiFetchExecutionStatus(),apiFetchSchedulerStatus()])
      window.clearTimeout(deadline)
      busy = false
      if (live) setData({ strategies:s.status==='fulfilled'?s.value.data:undefined,
        execution:e.status==='fulfilled'?e.value.data:undefined, scheduler:t.status==='fulfilled'?t.value.data:undefined,
        at:new Date().toLocaleTimeString('zh-CN',{hour12:false}) })
    }
    void read()
    const updateVisible = () => {
      if (document.visibilityState === 'visible') void read()
    }
    const interval = window.setInterval(updateVisible, 30000)
    document.addEventListener('visibilitychange', updateVisible)
    return () => {
      live = false
      window.clearTimeout(deadline)
      window.clearInterval(interval)
      document.removeEventListener('visibilitychange', updateVisible)
    }
  },[revision])
  const list = data?.strategies
  const active = list?.filter(c => c.permissions?.trades_simulate) ?? []
  const chosen = active[0] ?? list?.find(c=>c.status==='approved') ?? list?.[0]
  const ex=data?.execution
  const jobs=data?.scheduler
  const cards=[
    [Activity,'执行模式',ex?.mode === 'off' ? '已关闭' : ex?.mode==='moomoo_paper'?'模拟交易':ex?.mode],
    [Clock3,'任务调度',jobs ? (jobs.running?'运行中':'已停止') : undefined],
    [ShieldCheck,'账户熔断',ex?.kill_switch ? (ex.kill_switch.engaged?'已触发':'未触发') : undefined],
    [ListOrdered,'系统在途委托',ex?.open_orders?.length],
  ] as const
  return <main className="overview">
    <div className="overviewInner">
      <header><h1>实验总览</h1>
        <button onClick={()=>{setData(undefined);refresh(r=>r+1)}} disabled={!data}><RefreshCw size={15}/>{data ? '刷新 · '+data.at : '读取中'}</button>
      </header>
      {data && (!list || !ex || !jobs) && <div role="alert">部分接口读取失败，缺失项显示为 —。请检查本机服务并刷新。</div>}
      {active.length>1 && <div role="alert">发现多个运行策略，请核对审批记录。</div>}
      <div className="station">{cards.map(([Icon,label,value])=><div key={label}>
        <span><Icon size={17}/>{label}</span><strong className={value==='已触发'?'loss':''}>{value ?? '—'}</strong>
      </div>)}</div>
      <div className="sectionTitle"><TrendingUp size={20}/><h3>策略研究</h3>
        <button onClick={()=>go('PORTFOLIO')}>策略与执行 <ArrowUpRight size={16}/></button></div>
      {chosen ? <Study cfg={chosen}/> : <p>{!data?'正在读取策略…':list?'策略库暂无记录':'策略数据读取失败'}</p>}
    </div>
  </main>
}
