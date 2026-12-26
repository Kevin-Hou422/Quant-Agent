interface Props {
  score:   number
  inline?: boolean   // compact dot-only mode for tab headers
}

export default function OverfitBadge({ score, inline }: Props) {
  if (!Number.isFinite(score)) return inline ? null : <span className="text-xs text-slate-400">过拟合评分缺失</span>
  if (inline) {
    const color = score < 0.4 ? 'bg-emerald-400' : score < 0.6 ? 'bg-amber-400' : 'bg-rose-400'
    return <span className={`w-1.5 h-1.5 rounded-full ${color} ${score >= 0.4 ? 'animate-pulse' : ''}`} />
  }

  if (score < 0.4) {
    return (
      <span className="inline-flex items-center gap-1 text-xs bg-emerald-900/40 text-emerald-400 border border-emerald-800 rounded-full px-2 py-0.5">
        <span className="w-1.5 h-1.5 rounded-full bg-emerald-400" />
        低过拟合风险
      </span>
    )
  }

  if (score < 0.6) {
    return (
      <span className="inline-flex items-center gap-1 text-xs bg-amber-900/40 text-amber-400 border border-amber-700 rounded-full px-2 py-0.5 animate-pulse">
        <span className="w-1.5 h-1.5 rounded-full bg-amber-400" />
        过拟合风险 {(score * 100).toFixed(0)}%
      </span>
    )
  }

  return (
    <span className="inline-flex items-center gap-1 text-xs bg-rose-900/40 text-rose-400 border border-rose-700 rounded-full px-2 py-0.5 animate-pulse">
      <span className="w-1.5 h-1.5 rounded-full bg-rose-400" />
      高过拟合风险 {(score * 100).toFixed(0)}%
    </span>
  )
}
