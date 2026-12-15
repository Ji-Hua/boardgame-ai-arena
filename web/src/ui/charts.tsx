import { Link } from 'react-router-dom'
import type { Bar, Chart } from '../api'
import { t } from '../lang'
import { millions } from '../text'
import { modelPath, runPath } from './parts'

const W = 540
/** A label cut to the room before the bars: a wide character takes 11 units, a narrow one 6. */
function cut(text: string, room: number) {
  let used = 0
  for (let i = 0; i < text.length; i++) {
    used += text.charCodeAt(i) > 0x2e7f ? 11 : 6
    if (used > room) return `${text.slice(0, Math.max(1, i - 1))}…`
  }
  return text
}
const pathOf = (b: Bar) => (b.link ? (/^[0-9a-f]{64}$/.test(b.link.id) ? modelPath(b.link.id) : runPath(b.link.id)) : null)
const pct = (v: number) => `${Math.round(v * 100)}%`
const show = (c: Chart, v: number) => (c.unit === 'rate' ? pct(v) : c.unit === 'elo' ? String(Math.round(v)) : c.unit === 'ms' ? `${v < 10 ? v.toFixed(2) : Math.round(v)}` : millions(v))

/** A small chart that answers one question: its title is the question's subject, the source says where the numbers come from. */
export function SmallChart({ c }: { c: Chart }) {
  return (
    <figure className="small-chart">
      <figcaption>{c.title}</figcaption>
      {c.lines.length > 0 ? <Lines c={c} /> : c.unit === 'rate' && c.bars.length > 8 && !c.bars.some(b => b.group) ? <Strip c={c} /> : <Bars c={c} />}
      <small className="muted">{c.source}</small>
    </figure>
  )
}

/** Many results of the same kind: one dot each on a line from 0 to 100 %. */
function Strip({ c }: { c: Chart }) {
  const x = (v: number) => 12 + v * (W - 24), best = c.bars.reduce((a, b) => (b.value > a.value ? b : a))
  return (
    <svg viewBox={`0 0 ${W} 62`} role="img" aria-label={c.title}>
      <line className="axis" x1={x(0)} x2={x(1)} y1={30} y2={30} />
      {c.reference !== null && c.reference !== undefined && <><line className="reference" x1={x(c.reference)} x2={x(c.reference)} y1={14} y2={46} /><text x={x(c.reference)} y={10} textAnchor="middle">{pct(c.reference)}</text></>}
      {[0, 1].map(v => <text key={v} x={x(v)} y={58} textAnchor="middle">{pct(v)}</text>)}
      {c.bars.map((b, i) => <Link key={i} to={pathOf(b) ?? ''}><circle className="dot" cx={x(b.value)} cy={30 + ((i % 5) - 2) * 3} r={4}><title>{`${b.link?.name ?? b.label} · ${b.note ?? ''} · ${pct(b.value)}（${b.detail ?? ''}）`}</title></circle></Link>)}
      <text className="strong" x={x(best.value)} y={18} textAnchor="middle">{t(`最高 ${pct(best.value)}`, `best ${pct(best.value)}`)}</text>
    </svg>
  )
}

/** A few values side by side; an interval where there is one, and groups in their own colour. */
function Bars({ c }: { c: Chart }) {
  const groups = [...new Set(c.bars.map(b => b.group).filter((g): g is string => !!g))]
  const labels = [...new Set(c.bars.map(b => b.label))]
  const values = [...c.bars.flatMap(b => [b.value, b.high ?? b.value]), ...c.marks.map(m => m.value)]
  const low = c.unit === 'rate' ? 0 : c.unit === 'elo' ? Math.floor((Math.min(...values) - 150) / 100) * 100 : 0
  const high = c.unit === 'rate' ? 1 : Math.max(...values) * (c.unit === 'elo' ? 1.04 : 1.15)
  const LEFT = 150, RIGHT = 56, TOP = c.marks.length ? 14 : 0, row = groups.length > 1 ? 10 * groups.length + 8 : 22, H = TOP + labels.length * row + 6
  const x = (v: number) => LEFT + ((v - low) / (high - low)) * (W - LEFT - RIGHT)
  return (
    <>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={c.title}>
        {c.reference !== null && c.reference !== undefined && <line className="reference" x1={x(c.reference)} x2={x(c.reference)} y1={TOP} y2={H} />}
        {c.marks.map(m => <g key={m.label}><line className="reference" x1={x(m.value)} x2={x(m.value)} y1={TOP} y2={H} /><text x={x(m.value)} y={10} textAnchor="middle">{m.label} {Math.round(m.value)}</text></g>)}
        {labels.map((label, i) => <g key={label}>
          <text className="label" x={LEFT - 6} y={TOP + i * row + row / 2 + 4} textAnchor="end">{cut(label, LEFT - 10)}<title>{label}</title></text>
          {c.bars.filter(b => b.label === label).map(b => { const g = Math.max(0, groups.indexOf(b.group ?? '')), h = groups.length > 1 ? 8 : 14, y = TOP + i * row + (groups.length > 1 ? 4 + g * 10 : 4), to = pathOf(b)
            const body = <g className={`s${g + 1}`}><rect className="bar" x={x(low)} y={y} width={Math.max(1, x(b.value) - x(low))} height={h} /><title>{[b.group, `${label} ${show(c, b.value)}`, b.detail].filter(Boolean).join(' · ')}</title>
              {b.low !== null && b.low !== undefined && b.high !== null && b.high !== undefined && <line className="whisker" x1={x(b.low)} x2={x(b.high)} y1={y + h / 2} y2={y + h / 2} />}
              <text x={x(Math.max(b.value, b.high ?? b.value)) + 4} y={y + h / 2 + 4}>{show(c, b.value)}</text></g>
            return to ? <Link key={`${b.group}${label}`} to={to}>{body}</Link> : <g key={`${b.group}${label}`}>{body}</g> })}
        </g>)}
      </svg>
      {groups.length > 1 && <p className="legend-line">{groups.map((g, i) => <span key={g} className={`s${i + 1}`}><i />{g}</span>)}</p>}
    </>
  )
}

/** How a value changed while something trained: one line each, the last value at its end. */
function Lines({ c }: { c: Chart }) {
  const xs = c.lines.flatMap(l => l.points.map(p => p[0])), [x0, x1] = [Math.min(...xs), Math.max(...xs)]
  const LEFT = 38, RIGHT = 126, TOP = 10, H = 150, BOTTOM = 20
  const x = (v: number) => LEFT + (x1 === x0 ? 0 : (v - x0) / (x1 - x0)) * (W - LEFT - RIGHT), y = (v: number) => TOP + (1 - v) * (H - TOP - BOTTOM)
  return (
    <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={c.title}>
      {[0, 0.5, 1].map(v => <g key={v}><line className={v === 0.5 ? 'reference' : 'grid'} x1={LEFT} x2={W - RIGHT} y1={y(v)} y2={y(v)} /><text x={LEFT - 4} y={y(v) + 4} textAnchor="end">{pct(v)}</text></g>)}
      {[x0, x1].map(v => <text key={v} x={x(v)} y={H - 4} textAnchor="middle">{v.toLocaleString()}</text>)}
      {c.axis && <text x={(x(x0) + x(x1)) / 2} y={H - 4} textAnchor="middle">{c.axis}</text>}
      {c.lines.map((l, i) => { const last = l.points[l.points.length - 1]; return <g key={l.label} className={`s${i + 1}`}>
        <polyline className="trace" points={l.points.map(p => `${x(p[0])},${y(p[1])}`).join(' ')} />{l.points.map(p => <circle key={p[0]} className="dot" cx={x(p[0])} cy={y(p[1])} r={2.5} />)}
        {last && <text x={x(last[0]) + 6} y={y(last[1]) + 4}>{l.label} {pct(last[1])}</text>}</g> })}
    </svg>
  )
}
