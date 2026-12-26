/**
 * OverfitBadge.test.tsx — OverfitBadge 组件测试
 */
import { describe, it, expect } from 'vitest'
import { render, screen } from '@testing-library/react'
import OverfitBadge from '../../../components/analysis/OverfitBadge'

describe('OverfitBadge - full mode', () => {
  it('shows 低过拟合风险 when score < 0.4', () => {
    render(<OverfitBadge score={0.2} />)
    expect(screen.getByText('低过拟合风险')).toBeInTheDocument()
  })

  it('shows 过拟合风险 when score between 0.4 and 0.6', () => {
    render(<OverfitBadge score={0.5} />)
    expect(screen.getByText(/过拟合风险/i)).toBeInTheDocument()
  })

  it('shows 高过拟合风险 when score >= 0.6', () => {
    render(<OverfitBadge score={0.8} />)
    expect(screen.getByText(/高过拟合风险/i)).toBeInTheDocument()
  })

  it('shows percentage in 过拟合风险 badge', () => {
    render(<OverfitBadge score={0.5} />)
    expect(screen.getByText(/50%/i)).toBeInTheDocument()
  })

  it('shows percentage in 高过拟合风险 badge', () => {
    render(<OverfitBadge score={0.75} />)
    expect(screen.getByText(/75%/i)).toBeInTheDocument()
  })

  it('boundary: score 0.0 shows 低过拟合风险', () => {
    render(<OverfitBadge score={0.0} />)
    expect(screen.getByText('低过拟合风险')).toBeInTheDocument()
  })

  it('boundary: score 1.0 shows 高过拟合风险', () => {
    render(<OverfitBadge score={1.0} />)
    expect(screen.getByText(/高过拟合风险/i)).toBeInTheDocument()
  })
})

describe('OverfitBadge - inline mode', () => {
  it('renders inline without text labels', () => {
    const { container } = render(<OverfitBadge score={0.3} inline />)
    expect(screen.queryByText('低过拟合风险')).not.toBeInTheDocument()
    // Should render a span with rounded-full class
    expect(container.querySelector('.rounded-full')).toBeInTheDocument()
  })

  it('inline with high score renders with animate-pulse', () => {
    const { container } = render(<OverfitBadge score={0.7} inline />)
    const dot = container.querySelector('.animate-pulse')
    expect(dot).toBeInTheDocument()
  })

  it('inline with low score has no animate-pulse', () => {
    const { container } = render(<OverfitBadge score={0.2} inline />)
    const dot = container.querySelector('.animate-pulse')
    expect(dot).not.toBeInTheDocument()
  })
})
