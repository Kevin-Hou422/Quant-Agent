/**
 * workflow.test.tsx — 前端工作流集成测试
 *
 * 测试关键状态流：view 切换、消息追加、模拟结果设置。
 * Mock 所有 API 调用避免真实网络请求。
 */
import { describe, it, expect, vi, beforeEach } from 'vitest'
import type { ReactElement } from 'react'
import { act, render } from '@testing-library/react'
import WalkForwardChart from '../../components/analysis/WalkForwardChart'
import { useWorkspaceStore } from '../../store/workspaceStore'

// Mock all external dependencies
vi.mock('@monaco-editor/react', () => ({
  default: ({ value }: { value: string }) => (
    <textarea data-testid="monaco-editor" defaultValue={value} />
  ),
}))

vi.mock('echarts-for-react', () => ({
  default: () => <div data-testid="echarts" />,
}))

vi.mock('lucide-react', () => {
  const icons = ['MessageSquare', 'Code2', 'BookOpen', 'Database', 'Play', 'Zap',
    'ChevronDown', 'ChevronRight', 'X', 'Plus', 'Send', 'Settings', 'RefreshCw',
    'CheckCircle', 'AlertCircle', 'Clock', 'TrendingUp', 'BarChart2', 'Layers',
    'ExternalLink', 'Download', 'Filter', 'Info', 'CheckCircle2', 'AlertTriangle', 'Activity']
  const mocked: Record<string, () => ReactElement> = {}
  icons.forEach(name => { mocked[name] = () => <span data-testid={`icon-${name}`} /> })
  return mocked
})

vi.mock('../../hooks/useQuantWorkspace', () => ({
  useQuantWorkspace: () => ({
    runBacktest: vi.fn(),
    runOptimize: vi.fn(),
    fetchDatasets: vi.fn(),
    initSession: vi.fn(),
  }),
}))

vi.mock('../../api/client', () => ({
  apiChat:          vi.fn().mockResolvedValue({ data: { reply: 'Mock reply', session_id: 'sid', dsl: 'rank(close)', metrics: null } }),
  apiFetchDatasets: vi.fn().mockResolvedValue({ data: { datasets: [], total: 0 } }),
  apiSimulate:      vi.fn().mockResolvedValue({ data: {} }),
  apiRunBacktest:   vi.fn().mockResolvedValue({ data: { dsl: 'rank(close)', report: {} } }),
  apiWalkForwardBacktest: vi.fn().mockResolvedValue({ data: {} }),
  apiCreateSession: vi.fn().mockResolvedValue({ data: { session_id: 'new-sid', title: 'New' } }),
  apiListSessions:  vi.fn().mockResolvedValue({ data: { sessions: [], count: 0 } }),
  apiGetSession:    vi.fn().mockResolvedValue({ data: { session_id: 'sid', messages: [] } }),
  apiDeleteSession: vi.fn().mockResolvedValue({ data: {} }),
  apiRenameSession: vi.fn().mockResolvedValue({ data: {} }),
  apiRunWorkflow:   vi.fn().mockResolvedValue({ data: {} }),
}))

describe('Store state flows', () => {
  beforeEach(() => {
    act(() => {
      useWorkspaceStore.getState().clearChat()
      useWorkspaceStore.getState().setActiveView('COMPILER')
      useWorkspaceStore.getState().setStatus('idle')
      useWorkspaceStore.getState().setSimulationResult(null)
    })
  })

  it('addMessage + clearChat cycle works', () => {
    act(() => {
      useWorkspaceStore.getState().addMessage({
        role: 'user', content: 'test', type: 'message',
      })
    })
    expect(useWorkspaceStore.getState().chatMessages).toHaveLength(1)
    act(() => useWorkspaceStore.getState().clearChat())
    expect(useWorkspaceStore.getState().chatMessages).toHaveLength(0)
  })

  it('setSimulationResult stores result and can be cleared', () => {
    const mockResult = {
      dsl: 'rank(close)',
      is_metrics: { sharpe_ratio: 1.2 },
      overfitting_score: 0.1,
      is_overfit: false,
      ic_decay: {},
      pnl_is: [],
      pnl_oos: [],
    }
    act(() => useWorkspaceStore.getState().setSimulationResult(mockResult as any))
    expect(useWorkspaceStore.getState().simulationResult?.dsl).toBe('rank(close)')
    act(() => useWorkspaceStore.getState().setSimulationResult(null))
    expect(useWorkspaceStore.getState().simulationResult).toBeNull()
  })

  it('switching views preserves chatMessages', () => {
    act(() => {
      useWorkspaceStore.getState().addMessage({ role: 'user', content: 'message A', type: 'message' })
    })
    act(() => useWorkspaceStore.getState().setActiveView('DATASET'))
    act(() => useWorkspaceStore.getState().setActiveView('COMPILER'))
    act(() => useWorkspaceStore.getState().setActiveView('CHAT'))
    expect(useWorkspaceStore.getState().chatMessages).toHaveLength(1)
    expect(useWorkspaceStore.getState().chatMessages[0].content).toBe('message A')
  })

  it('setAnalysisTab changes active tab', () => {
    act(() => useWorkspaceStore.getState().setAnalysisTab('walkforward'))
    expect(useWorkspaceStore.getState().analysisTab).toBe('walkforward')
    act(() => useWorkspaceStore.getState().setAnalysisTab('backtest'))
  })

  it('session management: addSession prepends to sessions', () => {
    act(() => useWorkspaceStore.getState().setSessions([]))
    act(() => useWorkspaceStore.getState().addSession({
      id: 'sid-test', title: 'Test Session', createdAt: new Date().toISOString(),
    }))
    expect(useWorkspaceStore.getState().sessions).toHaveLength(1)
    expect(useWorkspaceStore.getState().sessions[0].id).toBe('sid-test')
  })

  it('removeSession removes from sessions list', () => {
    act(() => {
      useWorkspaceStore.getState().setSessions([
        { id: 'to-remove', title: 'Remove Me', createdAt: '' },
        { id: 'keep',      title: 'Keep',      createdAt: '' },
      ])
    })
    act(() => useWorkspaceStore.getState().removeSession('to-remove'))
    const ids = useWorkspaceStore.getState().sessions.map(s => s.id)
    expect(ids).not.toContain('to-remove')
    expect(ids).toContain('keep')
  })

  it('alphaHistory tracking', () => {
    const records = [{ id: 1, dsl: 'rank(close)', sharpe: 1.5 }]
    act(() => useWorkspaceStore.getState().setAlphaHistory(records as any))
    expect(useWorkspaceStore.getState().alphaHistory).toHaveLength(1)
  })

  it('renders short folds as missing and preserves the effective sample count', () => {
    useWorkspaceStore.getState().setWalkForwardResult({
      dsl: 'rank(close)', n_folds: 1, valid_folds: 0, mean_oos_sharpe: null,
      std_oos_sharpe: null, min_oos_sharpe: null, pct_positive: null, mean_overfitting: null,
      fold_reports: [{
        fold_idx: 0, is_start: '2024-01-02', is_end: '2024-06-28', is_days: 120,
        oos_start: '2024-08-01', oos_end: '2024-09-18', oos_days: 34, scored_days: 34,
        is_sharpe: 1, oos_sharpe: null, oos_ic_ir: null, oos_maxdd: null,
        oos_turnover: null, overfitting: null,
      }],
    })
    const view = render(<WalkForwardChart />)
    expect(view.container.textContent).toContain('Insufficient sample')
    expect(view.container.textContent).toContain('34/34d')
    expect(view.container.textContent).toContain('N/A')
    expect(view.container.textContent).not.toContain('NaN')
    view.unmount()
    useWorkspaceStore.getState().setWalkForwardResult(null)
  })

  it('walkForwardResult stores and clears', () => {
    const mockWF = {
      dsl: 'rank(close)', n_folds: 3, mean_oos_sharpe: 0.8,
      std_oos_sharpe: 0.1, min_oos_sharpe: 0.5,
      pct_positive: 1.0, mean_overfitting: 0.1, fold_reports: [],
    }
    act(() => useWorkspaceStore.getState().setWalkForwardResult(mockWF as any))
    expect(useWorkspaceStore.getState().walkForwardResult?.n_folds).toBe(3)
    act(() => useWorkspaceStore.getState().setWalkForwardResult(null))
    expect(useWorkspaceStore.getState().walkForwardResult).toBeNull()
  })
})
