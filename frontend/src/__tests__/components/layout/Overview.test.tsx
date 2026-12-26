import { describe, expect, it, vi } from 'vitest'
import { act, render, screen } from '@testing-library/react'
import Overview, { Study } from '../../../components/layout/Overview'
import type { StrategyConfigItem } from '../../../types'

const mocks = vi.hoisted(() => ({ apiFetchStrategies: vi.fn(), apiFetchExecutionStatus: vi.fn(),
  apiFetchSchedulerStatus: vi.fn() }))
vi.mock('../../../api/client', () => mocks)

const cfg: StrategyConfigItem = {
  id:1, name:'study', status:'approved', version:1, factors:['1'], combo_weights:{'1':1}, aum:10000,
  method:'equal_weight', passed:false, verdict:{}, risk_report:{}, turnover_ann:1, no_trade_band:0, created_at:null,
}
describe('实验总览', () => {
  it('定时刷新、清除超时的旧状态、卸载后停止轮询', async () => {
    vi.useFakeTimers()
    mocks.apiFetchStrategies.mockResolvedValue({ data: [cfg] })
    mocks.apiFetchExecutionStatus.mockResolvedValueOnce({ data: { mode: 'off', open_orders: [] } })
      .mockReturnValueOnce(new Promise(() => {}))
    mocks.apiFetchSchedulerStatus.mockResolvedValue({ data: { running: false } })
    try {
      const view = render(<Overview />)
      await act(async () => { await vi.advanceTimersByTimeAsync(1) })
      expect(screen.getByText('已关闭')).toBeInTheDocument()
      await act(async () => { await vi.advanceTimersByTimeAsync(45000) })
      expect(screen.getByRole('alert')).toBeInTheDocument()
      expect(screen.queryByText('已关闭')).toBeNull()
      view.unmount()
      await vi.advanceTimersByTimeAsync(60000)
      expect(mocks.apiFetchExecutionStatus).toHaveBeenCalledTimes(2)
    } finally {
      vi.useRealTimers()
    }
  })
  it('分列冻结规格与样本外结果，保留负折和零值', () => {
    render(<Study cfg={{...cfg,verdict:{scored_days:718,sharpe:1.463,procedure_oos:{
      evaluated:true, scored_days:575, sharpe:1.196, deflated_sharpe:0,
      segments:[{start:'2024-01-02',end:'2024-03-01',sharpe:-.6}]}}}}/>)
    for (const s of ['718','575','1.463','1.196','0.000','-0.60','0 / 1 折为正','严格门未全过'])
      expect(screen.getByText(s)).toBeInTheDocument()
  })
  it('隐藏跳过的样本外评分，保留资料缺失状态', () => {
    render(<Study cfg={{...cfg,verdict:{procedure_oos:{evaluated:false,sharpe:8}}}}/>)
    expect(screen.queryByText('8.000')).toBeNull()
    expect(screen.getByText('资料待齐')).toBeInTheDocument()
  })
})
