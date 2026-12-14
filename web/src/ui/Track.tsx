import type { PointerEvent, ReactNode } from 'react'

const WIDTH = 760, LEFT = 46, RIGHT = 10

export interface Mark { at: number; player: 1 | 2; heavy: boolean }

/** A value over the moves of a game. Above the middle is player 1's side, below it player 2's. Shares its cursor with the charts beside it. */
export function Track({ title, note, values, first, last, low, high, height, label, marks = [], at, over, onOver, onPick }: {
  title: string; note: ReactNode; values: (number | null)[]; first: number; last: number; low: number; high: number; height: number; label: (v: number) => string
  marks?: Mark[]; at: number; over: number | null; onOver: (at: number | null) => void; onPick: (at: number) => void
}) {
  const x = (k: number) => LEFT + ((WIDTH - LEFT - RIGHT) * (k - first)) / Math.max(1, last - first), y = (v: number) => 8 + ((height - 28) * (high - v)) / (high - low)
  const middle = (low + high) / 2, points = values.map((v, k) => [k, v] as const).filter((p): p is [number, number] => p[1] !== null && p[0] >= first && p[0] <= last)
  const line = points.map(([k, v]) => `${x(k)},${y(v)}`).join(' '), area = points.length ? `${x(points[0][0])},${y(middle)} ${line} ${x(points.at(-1)![0])},${y(middle)}` : ''
  const nearest = (e: PointerEvent<SVGSVGElement>) => {
    const box = e.currentTarget.getBoundingClientRect(), at = first + (((e.clientX - box.left) / box.width) * WIDTH - LEFT) / (WIDTH - LEFT - RIGHT) * (last - first)
    return Math.min(last, Math.max(first, Math.round(at)))
  }
  const step = [5, 10, 20, 50].find(s => (last - first) / s <= 12) ?? 100, id = title.replace(/\W/g, '') + height
  return (
    <figure className="curves track-chart">
      <figcaption>{title}<small>{note}</small></figcaption>
      <svg viewBox={`0 0 ${WIDTH} ${height}`} onPointerMove={e => onOver(nearest(e))} onPointerLeave={() => onOver(null)} onClick={e => onPick(nearest(e as unknown as PointerEvent<SVGSVGElement>))} role="img" aria-label={title}>
        <clipPath id={`up${id}`}><rect x="0" y="0" width={WIDTH} height={y(middle)} /></clipPath><clipPath id={`down${id}`}><rect x="0" y={y(middle)} width={WIDTH} height={height} /></clipPath>
        {[low, middle, high].map(v => <g key={v}><line className={v === middle ? 'half' : 'grid'} x1={LEFT} x2={WIDTH - RIGHT} y1={y(v)} y2={y(v)} /><text x={LEFT - 6} y={y(v) + 4} textAnchor="end">{label(v)}</text></g>)}
        {Array.from({ length: Math.floor(last / step) + 1 }, (_, i) => i * step).filter(k => k >= first).map(k => <text key={k} x={x(k)} y={height - 5} textAnchor="middle">{k}</text>)}
        <polygon className="p1" points={area} clipPath={`url(#up${id})`} /><polygon className="p2" points={area} clipPath={`url(#down${id})`} />
        <line className="cursor now" x1={x(Math.max(first, at))} x2={x(Math.max(first, at))} y1="4" y2={height - 20} />
        {over !== null && <line className="cursor" x1={x(over)} x2={x(over)} y1="4" y2={height - 20} />}
        <polyline points={line} />
        {marks.map(m => { const v = values[m.at]; return v === null || v === undefined ? null : m.heavy
          ? <path key={m.at} className={`mark p${m.player}`} d={`M ${x(m.at)} ${y(v) - 8} l 7.5 13 h -15 z`} /> : <circle key={m.at} className={`mark p${m.player}`} cx={x(m.at)} cy={y(v)} r="4.5" /> })}
      </svg>
    </figure>
  )
}
