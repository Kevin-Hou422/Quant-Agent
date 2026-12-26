import { describe, it, expect, vi } from 'vitest'
import { AxiosHeaders } from 'axios'
import { render, screen } from '@testing-library/react'
import ForwardPerformance from '../../../components/portfolio/ForwardPerformance'
import { apiFetchForwardPerformance } from '../../../api/client'

vi.mock('../../../api/client', () => ({ apiFetchForwardPerformance: vi.fn() }))

describe('正式前向结算', () => {
  it('distinguishes a published zero from incomplete and pending settlements', async () => {
    vi.mocked(apiFetchForwardPerformance).mockResolvedValue({
      status: 200, statusText: 'OK', headers: new AxiosHeaders(), config: { headers: new AxiosHeaders() },
      data: [
        { decision_date: '2025-03-03', outcome_date: '2025-03-04', status: 'original',
          broker_return: 0, pending_revision_ids: [], missing: [] },
        { decision_date: '2025-03-04', outcome_date: '2025-03-05', status: 'incomplete',
          broker_return: null, observed_slice_change: -0.001, pending_revision_ids: [], missing: ['costs.broker_fees'] },
        { decision_date: '2025-03-05', outcome_date: '2025-03-06', status: 'pending_review',
          broker_return: null, pending_revision_ids: [41], missing: [] },
      ],
    })
    render(<ForwardPerformance sid={9} />)
    const rows = await screen.findAllByRole('listitem')
    expect(apiFetchForwardPerformance).toHaveBeenCalledWith(9)
    expect(rows[0]).toHaveTextContent('修订待复核 · 券商净收益 — · 修订 #41')
    expect(rows[1]).toHaveTextContent('资料未齐 · 券商净收益 — · 待核对 券商费用')
    expect(rows[1]).toHaveTextContent('切片净值变动 -0.10%（观察值，费用待核）')
    expect(rows[2]).toHaveTextContent('原始结果 · 券商净收益 0.00%')
  })

  it('shows a read failure separately from a strategy with zero settlement days', async () => {
    vi.mocked(apiFetchForwardPerformance).mockRejectedValue(new Error('offline'))
    render(<ForwardPerformance sid={1} />)
    expect(await screen.findByText(/读取失败/)).toBeInTheDocument()
    expect(screen.queryByText('暂无正式结算记录')).not.toBeInTheDocument()
  })
})
