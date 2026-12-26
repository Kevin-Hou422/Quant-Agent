import { MessageSquare, Code2, BookOpen, Play, Zap, Database, Activity, Layers, LayoutGrid, ChartNoAxesCombined } from 'lucide-react'
import { useWorkspaceStore } from '../../store/workspaceStore'
import { useQuantWorkspace } from '../../hooks/useQuantWorkspace'
import type { ActiveView } from '../../types'

const links = [
  ['OVERVIEW', '实验总览', LayoutGrid],
  ['PORTFOLIO', '策略与执行', Layers],
  ['DASHBOARD', '因子监控', Activity],
  ['DATASET', '数据管理', Database],
  ['COMPILER', '因子编辑', Code2],
  ['LEDGER', '因子库', BookOpen],
  ['CHAT', '研究助手', MessageSquare],
] as const

export default function GlobalSidebar() {
  const { activeView, setActiveView, ledgerOpen, setLedgerOpen, status, simConfig } = useWorkspaceStore()
  const { runBacktest, runOptimize } = useQuantWorkspace()
  const running = ['backtesting','optimizing','walkforward'].includes(status)
  function open(view: ActiveView | 'LEDGER') {
    setActiveView(view === 'LEDGER' ? 'COMPILER' : view)
    setLedgerOpen(view === 'LEDGER')
  }
  return <aside className="flex flex-col h-full overflow-y-auto bg-slate-900 border-r border-slate-800">
    <div className="brand flex items-center gap-2 mx-auto my-6 font-semibold text-lg">
      <ChartNoAxesCombined className="text-emerald-300" size={28}/><span>Quant Agent</span>
    </div>
    <nav aria-label="主导航" className="flex flex-col p-2 gap-1">
      {links.map(([view,label,Icon])=>{
        const selected = (activeView === 'COMPILER' && ledgerOpen ? 'LEDGER' : activeView) === view
        return <button key={view} title={label} aria-current={selected?'page':undefined} onClick={()=>open(view)}
          className={'flex items-center gap-3 px-4 py-2 text-[15px] transition-colors ' +
           (selected?'text-emerald-300 bg-emerald-400/10':'text-slate-400 hover:bg-slate-800')}>
          <Icon size={19}/>{label}
        </button>
      })}
    </nav>
    <div className="flex-1"/>
    {activeView === 'COMPILER' && <div className="grid gap-2 p-2">
      <button title="智能优化" disabled={running} onClick={runOptimize} className="flex flex-wrap gap-1 justify-center items-center rounded-lg bg-slate-800 py-2 text-sm disabled:opacity-50"><Zap size={15}/>智能优化</button>
      <button title="运行回测" disabled={running} onClick={runBacktest} className="flex flex-wrap gap-1 justify-center items-center rounded-lg bg-emerald-700 py-2 text-sm disabled:opacity-50"><Play size={15}/>运行回测</button>
    </div>}
    <footer className="border-t border-slate-800 p-4 text-sm text-slate-500">
      <button onClick={()=>open('DATASET')} className="text-left w-full">编辑器数据集
        <span className="block truncate font-mono text-emerald-300 mt-1" title={simConfig.dataset}>{simConfig.dataset}</span>
        {simConfig.start_date.slice(0,4)} – {simConfig.end_date.slice(0,4)}
      </button>
    </footer>
  </aside>
}
