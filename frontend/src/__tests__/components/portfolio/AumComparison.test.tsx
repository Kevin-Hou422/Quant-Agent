import { describe, expect, it, vi } from 'vitest'
import { AxiosHeaders } from 'axios'
import { fireEvent, render, screen } from '@testing-library/react'
import AumComparison from '../../../components/portfolio/AumComparison'
import { apiFetchAumPair } from '../../../api/client'
import type { AumPair, PairedDays } from '../../../types'

vi.mock('../../../api/client', () => ({ apiFetchAumPair: vi.fn() }))
vi.mock('echarts-for-react', () => ({
  default: ({ option }: { option: { series: { name: string }[] } }) =>
    <div data-testid="curve">{option.series.map(s => s.name).join(' / ')}</div>,
}))

function reply(data: AumPair) {
  vi.mocked(apiFetchAumPair).mockResolvedValueOnce({
    data, status: 200, statusText: 'OK', headers: new AxiosHeaders(), config: { headers: new AxiosHeaders() },
  })
}

const book = { initial: 10000, value: 10000, cash: 4900, net: 0, invested: .51, holdings: 18,
  turnover: .52, fees: 6.5, drawdown: 0, orders: 21, filled: 18, pending: 2 }
const pair: PairedDays = { status: 'current', strategy_id: 2, parent_aum: 1_000_000, start: '2026-12-15', last: '2026-12-16',
  next: '2026-12-17', days: 1, code: 'fixed', as_of: '2026-12-16T21:34:00Z', spec_hash: 'abc',
  trial: 'id', tip: 'digest', books: { control: book, million: { ...book, initial: 1e6, value: 1.01e6, net: .01 } },
  curve: [{ day: '2026-12-15', control: 0, million: 0, benchmark: 0 },
    { day: '2026-12-16', control: 0, million: .01, benchmark: .005 }] }

describe('资金规模对照', () => {
  it('shows disabled and pending states without sample performance', async () => {
    reply({ status: 'disabled' })
    render(<AumComparison />)
    expect(await screen.findByText('尚未启用')).toBeInTheDocument()
    reply({ status: 'pending', start: pair.start })
    fireEvent.click(screen.getByText('刷新'))
    expect(await screen.findByText(/计划首日/)).toHaveTextContent(pair.start)
    expect(screen.queryByRole('table')).toBeNull()
  })
  it('distinguishes a frozen decision from a zero return and flags missing days', async () => {
    reply({ ...pair, days: 0, books: { control: { ...book, net: null }, million: { ...book, net: null } } })
    render(<AumComparison />)
    expect(await screen.findByText(/首日委托已冻结/)).toBeInTheDocument()
    expect(screen.getByText(/moomoo 父策略 #2/)).toHaveTextContent('执行切片 $1,000,000.00')
    expect(screen.queryByTestId('curve')).toBeNull()
    reply({ ...pair, status: 'gap', strategy_id: 1, parent_aum: 10_000 })
    fireEvent.click(screen.getByText('刷新'))
    expect(await screen.findByRole('alert')).toHaveTextContent(pair.last)
    expect(screen.getByText(/moomoo 父策略 #1/)).toHaveTextContent('执行切片 $10,000.00')
    expect(screen.getByTestId('curve')).toHaveTextContent('1 万美元 / 100 万美元 / 等权基准')
    expect(screen.getByRole('table')).toHaveTextContent('$1,010,000.00')
    expect(screen.getByRole('table')).toHaveTextContent('-0.50 个百分点')
    expect(screen.getByRole('table')).toHaveTextContent('0.00%')
  })
  it('clears old figures on refresh failure', async () => {
    reply(pair)
    render(<AumComparison />)
    await screen.findByRole('table')
    vi.mocked(apiFetchAumPair).mockRejectedValueOnce(new Error('offline'))
    fireEvent.click(screen.getByText('刷新'))
    expect(await screen.findByRole('alert')).toHaveTextContent('读取失败')
    expect(screen.queryByRole('table')).toBeNull()
  })
})
