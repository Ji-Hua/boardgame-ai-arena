import { useMemo, useState } from 'react'
import { metricTitle } from '../text'

/** colour: 1 to 8, for a line that also stands in other charts. */
export interface Line { name: string; axis: string; points: [number, number][]; colour?: number }

const W = 640, H = 220, LEFT = 52, BOTTOM = 24, TOP = 8, RIGHT = 8
const AXIS: Record<string, string> = { epoch: '轮', episode: '局', update: '次更新', step: '步' }

function ticks(low: number, high: number, n = 4) {
  if (low === high) return [low]
  const raw = (high - low) / n, size = 10 ** Math.floor(Math.log10(raw))
  const step = [1, 2, 5, 10].map(k => k * size).find(s => s >= raw)!
  const out = []
  for (let v = Math.ceil(low / step) * step; v <= high + step * 1e-6; v += step) out.push(Number(v.toPrecision(12)))
  return out
}
const short = (v: number) => (Math.abs(v) >= 1e4 || (v !== 0 && Math.abs(v) < 1e-3) ? v.toExponential(1) : String(Number(v.toPrecision(4))))

/** One metric, one line per run or part. At most eight lines, coloured in a fixed order and named in the legend. */
export function Curves({ metric, lines, named = lines.length > 1 }: { metric: string; lines: Line[]; named?: boolean }) {
  const [at, setAt] = useState<number | null>(null)
  const shown = lines.slice(0, 8), colour = (l: Line, i: number) => `s${l.colour ?? i + 1}`
  const box = useMemo(() => {
    const xs = shown.flatMap(l => l.points.map(p => p[0])), ys = shown.flatMap(l => l.points.map(p => p[1]))
    const [x0, x1, y0, y1] = [Math.min(...xs), Math.max(...xs), Math.min(...ys), Math.max(...ys)]
    const pad = (y1 - y0 || Math.abs(y1) || 1) * 0.06
    return { x0, x1, y0: y0 - pad, y1: y1 + pad }
  }, [lines])
  const x = (v: number) => LEFT + ((v - box.x0) / (box.x1 - box.x0 || 1)) * (W - LEFT - RIGHT)
  const y = (v: number) => TOP + (1 - (v - box.y0) / (box.y1 - box.y0)) * (H - TOP - BOTTOM)
  const nearest = (l: Line, v: number) => l.points.reduce((a, b) => (Math.abs(b[0] - v) < Math.abs(a[0] - v) ? b : a))
  const unit = AXIS[shown[0]?.axis] ?? shown[0]?.axis
  if (!shown.length) return null
  return (
    <figure className="curves">
      <figcaption>{metricTitle(metric)}{at !== null && <small> 第 {short(at)} {unit}</small>}</figcaption>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`${metricTitle(metric)} 曲线，${shown.length} 条`}
        onPointerLeave={() => setAt(null)}
        onPointerMove={e => {
          const r = e.currentTarget.getBoundingClientRect(), v = box.x0 + (((e.clientX - r.left) / r.width) * W - LEFT) / (W - LEFT - RIGHT) * (box.x1 - box.x0)
          setAt(nearest(shown[0], v)[0])
        }}>
        {ticks(box.y0, box.y1).map(v => <g key={v}><line className="grid" x1={LEFT} x2={W - RIGHT} y1={y(v)} y2={y(v)} /><text x={LEFT - 6} y={y(v) + 4} textAnchor="end">{short(v)}</text></g>)}
        {ticks(box.x0, box.x1, 6).map(v => <text key={v} x={x(v)} y={H - 6} textAnchor="middle">{short(v)}</text>)}
        {at !== null && <line className="cursor" x1={x(at)} x2={x(at)} y1={TOP} y2={H - BOTTOM} />}
        {shown.map((l, i) => <polyline key={l.name} className={colour(l, i)} points={l.points.map(p => `${x(p[0])},${y(p[1])}`).join(' ')} />)}
        {at !== null && shown.map((l, i) => { const p = nearest(l, at); return <circle key={l.name} className={colour(l, i)} cx={x(p[0])} cy={y(p[1])} r="4" /> })}
      </svg>
      {(named || at !== null) && (
        <ul className="legend">{shown.map((l, i) => <li key={l.name}><i className={colour(l, i)} />{l.name || metric}{at !== null && <b> {short(nearest(l, at)[1])}</b>}</li>)}
          {lines.length > shown.length && <li>另有 {lines.length - shown.length} 条未绘制</li>}</ul>
      )}
    </figure>
  )
}
