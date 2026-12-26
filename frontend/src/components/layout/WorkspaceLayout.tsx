import { useEffect, lazy, Suspense } from 'react'
import { Panel, PanelGroup, PanelResizeHandle } from 'react-resizable-panels'
import Overview from './Overview'
import GlobalSidebar from './GlobalSidebar'
import LeftLedgerPane from './LeftLedgerPane'
import SessionHistoryPanel from './SessionHistoryPanel'
import { useWorkspaceStore } from '../../store/workspaceStore'
import { useQuantWorkspace } from '../../hooks/useQuantWorkspace'

const RightPane = lazy(() => import('./RightPane'))
const ChatView = lazy(() => import('../chat/ChatView'))
const CompilerView = lazy(() => import('../compiler/CompilerView'))
const ConsoleOutput = lazy(() => import('../compiler/ConsoleOutput'))
const DatasetView = lazy(() => import('../dataset/DatasetView'))
const AlphaDashboard = lazy(() => import('../dashboard/AlphaDashboard'))
const PortfolioView = lazy(() => import('../portfolio/PortfolioView'))

/** Horizontal drag handle — Monaco ↔ Console (only resizable boundary) */
function HHandle() {
  return (
    <PanelResizeHandle className="
      relative h-1.5 bg-slate-800
      hover:bg-emerald-600/60 active:bg-emerald-500
      transition-colors duration-150 cursor-row-resize group
    ">
      <div className="absolute inset-x-0 top-1/2 -translate-y-1/2 h-px bg-slate-700 group-hover:bg-emerald-500 transition-colors" />
      <div className="absolute top-1/2 left-1/2 -translate-x-1/2 -translate-y-1/2 flex flex-row gap-1 opacity-0 group-hover:opacity-100 transition-opacity">
        {[0, 1, 2].map((i) => (
          <div key={i} className="w-0.5 h-0.5 rounded-full bg-emerald-400" />
        ))}
      </div>
    </PanelResizeHandle>
  )
}

export default function WorkspaceLayout() {
  const { activeView, ledgerOpen } = useWorkspaceStore()
  const { initSessions } = useQuantWorkspace()

  // Run once on app mount: restore or create the active session
  useEffect(() => { initSessions() }, [])  // eslint-disable-line react-hooks/exhaustive-deps

  const inDataset   = activeView === 'DATASET'
  const inDashboard = activeView === 'DASHBOARD'
  const inPortfolio = activeView === 'PORTFOLIO'
  const inChat      = activeView === 'CHAT'
  const inCompiler  = activeView === 'COMPILER'

  return (
    <div
      className="workbench h-screen w-screen flex bg-slate-950 overflow-hidden"

    >
      {/* ── Col 1: Icon toolbar (always visible) ─────────────────────── */}
      <div className="rail h-full">
        <GlobalSidebar />
      </div>

      <Suspense fallback={<div className="p-6 text-slate-400">加载工作区…</div>}>
      {activeView === 'OVERVIEW' && <Overview />}

      {/* ── Dataset view: full-width main area, no side panels ────────── */}
      {inDataset && (
        <div className="flex-1 min-w-0 h-full overflow-hidden">
          <DatasetView />
        </div>
      )}

      {/* ── Dashboard view (FE-5.1): full-width lifecycle monitor ─────── */}
      {inDashboard && (
        <div className="flex-1 min-w-0 h-full overflow-hidden">
          <AlphaDashboard />
        </div>
      )}

      {/* ── Portfolio view (FE-PM): 组合策略配置控制台 ─────────────────── */}
      {inPortfolio && (
        <div className="flex-1 min-w-0 h-full overflow-hidden">
          <PortfolioView />
        </div>
      )}

      {/* ── Chat / Compiler layout ────────────────────────────────────── */}
      {(inChat || inCompiler) && (
        <>
          {/*
           * Col 2 (conditional):
           *  CHAT mode     → Session history list  (192px)
           *  COMPILER mode → Alpha Ledger panel    (240px), only when ledgerOpen
           */}
          {inChat && (
            <div style={{ width: 192, minWidth: 192, flexShrink: 0 }} className="h-full">
              <SessionHistoryPanel />
            </div>
          )}
          {inCompiler && ledgerOpen && (
            <div style={{ width: 240, minWidth: 240, flexShrink: 0 }} className="h-full">
              <LeftLedgerPane />
            </div>
          )}

          {/* Col 3: Main content */}
          <div className="flex-1 min-w-0 h-full overflow-hidden">
            {inChat ? (
              <ChatView />
            ) : (
              <PanelGroup direction="vertical" className="h-full">
                <Panel defaultSize={65} minSize={30}>
                  <div className="h-full overflow-hidden">
                    <CompilerView />
                  </div>
                </Panel>
                <HHandle />
                <Panel defaultSize={35} minSize={12} maxSize={65}>
                  <div className="h-full overflow-hidden">
                    <ConsoleOutput />
                  </div>
                </Panel>
              </PanelGroup>
            )}
          </div>

          {/* Col 4: Analysis panel (COMPILER only) */}
          {inCompiler && (
            <div style={{ width: "clamp(285px, 27vw, 400px)", minWidth: 285, flexShrink: 0 }} className="h-full border-l border-slate-800 overflow-hidden">
              <RightPane />
            </div>
          )}
        </>
      )}
      </Suspense>
    </div>
  )
}
