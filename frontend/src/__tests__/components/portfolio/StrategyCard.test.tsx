/**
 * StrategyCard.test.tsx — 2026-10-22 用户核验 C1 / C6
 *
 *  · C1：卡片按**最终**结论显示（verdict.passed 与 cfg.passed 都为真才是"全过"），并逐门显示原始结论；
 *        冻结规格过、流程滚动前推没过 → 显示"未全过"且两道门分别标出
 *  · C6：状态按后端的中文标签显示；approved 只能"开始纸交易（未验证）"或"进入联调"；
 *        只有 paper_running 才有"申请验证"
 */
import { describe, it, expect, vi } from 'vitest'
import { render, screen, fireEvent } from '@testing-library/react'

const client = vi.hoisted(() => ({
  apiFetchStrategiesPending: vi.fn(), apiFetchStrategies: vi.fn(), apiExperimentDecision: vi.fn(),
}))
vi.mock('../../../api/client', () => client)

import PortfolioView, { StrategyCard } from '../../../components/portfolio/PortfolioView'
import type { StrategyConfigItem } from '../../../types'

function cfg(over: Partial<StrategyConfigItem>): StrategyConfigItem {
  return {
    id: 7, name: '', status: 'proposed', version: 1, factors: ['1'], combo_weights: { '1': 1 },
    aum: 10000, method: 'equal_weight', passed: false, verdict: {}, risk_report: {},
    turnover_ann: 1, no_trade_band: 0.01, created_at: null, ...over,
  }
}

const SPLIT = {
  passed: false, paper_grade: 'C',
  gates: {
    frozen_spec: { evaluated: true, passed: true },
    procedure_oos: { evaluated: true, passed: false },
    fundamentals_quality: { evaluated: true, passed: true },
  },
}

describe('StrategyCard', () => {
  it('shows the final verdict and every gate separately', () => {
    render(<StrategyCard cfg={cfg({ verdict: SPLIT })} onDecision={() => {}} busy={false} />)
    expect(screen.getByText('必须的门未全过')).toBeInTheDocument()
    expect(screen.getByTestId('gate-frozen_spec')).toHaveTextContent('冻结规格：过')
    expect(screen.getByTestId('gate-procedure_oos')).toHaveTextContent('流程滚动前推：未过')
    expect(screen.queryByText('必须的门全过')).toBeNull()
  })

  it('an unevaluated gate is shown as such', () => {
    const v = { passed: false, gates: { frozen_spec: { evaluated: false, passed: false, error: '门崩了' } } }
    render(<StrategyCard cfg={cfg({ verdict: v })} onDecision={() => {}} busy={false} />)
    expect(screen.getByTestId('gate-frozen_spec')).toHaveTextContent('未评估')
  })

  it('an approved strategy can start paper trading or integration, not verification', () => {
    const on = vi.fn()
    render(<StrategyCard cfg={cfg({ status: 'approved', status_label: '已批准（未运行）' })}
      onDecision={on} busy={false} />)
    expect(screen.getByText('已批准（未运行）')).toBeInTheDocument()
    fireEvent.click(screen.getByText(/开始纸交易（收集证据，未验证）/))
    expect(on).toHaveBeenCalledWith(7, 'activate')
    fireEvent.click(screen.getByText(/进入工程联调/))
    expect(on).toHaveBeenCalledWith(7, 'integration')
    expect(screen.queryByText(/申请验证/)).toBeNull()
  })

  it('only a paper-running strategy can apply for verification', () => {
    const on = vi.fn()
    render(<StrategyCard cfg={cfg({ status: 'paper_running', status_label: '纸交易·收集证据（未验证）' })}
      onDecision={on} busy={false} />)
    fireEvent.click(screen.getByText(/申请验证/))
    expect(on).toHaveBeenCalledWith(7, 'verify')
  })
})

describe('实验提案', () => {
  const verdict = {
    ...SPLIT, paper_grade: 'B', spec_hash: 'a'.repeat(64),
    experiment_scope: { factor_id: '23', factor_gate: { passed: false, valid_folds: 5, n_folds: 5,
      dsl: 'momentum', reasons: ['DSR 低于门槛'] } },
  }
  it('核对完整哈希再提交具名准入，待审批列表只显示一次', async () => {
    const draft = cfg({ status: 'pending_admit', verdict })
    client.apiFetchStrategiesPending.mockResolvedValue({ data: [draft] })
    client.apiFetchStrategies.mockResolvedValue({ data: [draft] })
    const prompt = vi.spyOn(window, 'prompt')
    try {
      render(<PortfolioView />)
      const submit = await screen.findByText('准入实验因子并提案')
      prompt.mockReturnValueOnce('tester').mockReturnValueOnce('review').mockReturnValueOnce('wrong')
      fireEvent.click(submit)
      expect(client.apiExperimentDecision).not.toHaveBeenCalled()
      prompt.mockReturnValueOnce('tester').mockReturnValueOnce('review').mockReturnValueOnce(verdict.spec_hash)
      fireEvent.click(submit)
      expect(client.apiExperimentDecision).toHaveBeenCalledWith(7, 'admit', {
        actor: 'tester', reason: 'review', spec_hash: verdict.spec_hash,
      })
      await screen.findByText('准入实验因子并提案')
    } finally {
      prompt.mockRestore()
    }
  })

  it.each([
    ['pending_admit', '准入实验因子并提案', 'admit'],
    ['proposed', '批准', 'approve'],
    ['approved', '进入工程联调', 'integration'],
    ['integration', '开始纸交易', 'activate'],
    ['paper_running', '申请验证', 'verify'],
  ])('%s 仅允许相邻步骤', (status, label, action) => {
    const on = vi.fn()
    render(<StrategyCard cfg={cfg({ status, verdict })} onDecision={on} busy={false} />)
    expect(screen.getByText(/因子严格门未通过/)).toHaveTextContent('DSR 低于门槛')
    expect(screen.getByText(verdict.spec_hash)).toBeInTheDocument()
    expect(screen.queryByText(/批准并开始/)).toBeNull()
    const buttons = screen.getAllByRole('button').filter(b => b.textContent?.trim() && b.textContent.trim() !== '拒绝')
    expect(buttons).toHaveLength(1)
    expect(buttons[0]).toHaveTextContent(label)
    fireEvent.click(buttons[0])
    expect(on).toHaveBeenCalledWith(7, action)
  })
})
