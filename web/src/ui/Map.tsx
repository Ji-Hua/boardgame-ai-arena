import type { CSSProperties } from 'react'
import type { MapDirection, MapModel, Roadmap } from '../api'
import { t } from '../lang'

/** Where something is chosen on the map: a model by name or a direction by id. */
export type Chosen = { model: string } | { direction: string } | null

/** The radius of a model; how far above its parent a model with no rating and nothing above it sits, in Elo. */
const R = 17, UNRATED = 45, GUTTER = 160, END = 11
/** Between two heights next to each other: pixels for one Elo point, and the fewest and most pixels. */
const K = 1.1, NEAR = 46, FAR = 150
/** Seconds between one direction growing and the next. */
const PACE = 0.11

/** A small picture of the kind of network: layers for an MLP, a grid for a CNN, a grid with a skip for a residual network. */
function Glyph({ family }: { family: string | null }) {
  if (family === 'mlp') return <g className="glyph">{[-6, -1, 4].map(v => <rect key={v} x={-8} y={v} width={16} height={3} rx={1} />)}</g>
  if (family === 'cnn' || family === 'residual') return (
    <g className="glyph">{[0, 1, 2].flatMap(i => [0, 1, 2].map(j => <rect key={`${i}${j}`} x={-8 + i * 5.8} y={-8 + j * 5.8} width={4.4} height={4.4} rx={0.8} />))}
      {family === 'residual' && <path d="M-10 1C-13 -11 13 -11 10 1" fill="none" />}</g>)
  return <g className="glyph"><circle r={6} /></g>
}

/** About how wide a text is at the given size: a wide character is as wide as the size, a narrow one a little over half. */
const measure = (text: string, size: number) => [...text].reduce((w, c) => w + (c.charCodeAt(0) > 0x2e7f ? size : size * 0.58), 0)

const day = (s: number) => { const d = new Date(s * 1000); return t(`${d.getMonth() + 1}月${d.getDate()}日`, d.toLocaleDateString('en-US', { month: 'short', day: 'numeric' })) }
/** When a stage's models were trained: one day, or from one to another. */
export const span = (a: number | null, b: number | null) => (!a || !b ? '' : day(a) === day(b) ? day(a) : `${day(a)} – ${day(b)}`)

/** The second line under a model's name. */
const reading = (m: MapModel) => m.elo !== null ? `Elo ${Math.round(m.elo)}` : m.search_elo !== null ? t(`无搜索未评分 · ${m.search} ${Math.round(m.search_elo)}`, `not rated · ${m.search} ${Math.round(m.search_elo)}`) : t('未评分', 'not rated')

interface Box { x0: number; y0: number; x1: number; y1: number }
interface Spot { x: number; y: number; side: 1 | -1 }

/** Lays the tree out growing upwards: a model's height is its Elo without search, so the line that goes furthest rises like a
 * trunk; other lines branch off beside it, and directions that led nowhere are short twigs. Nothing is put where something is. */
function layout(map: Roadmap, room: number) {
  const models = new Map(map.models.map(m => [m.name, m]))
  const parent = new Map(map.directions.filter(d => d.target).map(d => [d.target!, d.source]))
  const from = (source: string | null) => map.directions.filter(d => d.source === source)
  const reach = (name: string): number => 1 + Math.max(0, ...from(name).filter(d => d.target).map(d => reach(d.target!)))
  const main = (name: string | null) => from(name).filter(d => d.target).sort((a, b) => reach(b.target!) - reach(a.target!))[0]
  // a model with no rating stands between its parent and the first rated model above it, or a little above its parent
  const above = (name: string): number | null => { for (const d of from(name)) if (d.target) { const e = models.get(d.target)!.elo ?? above(d.target); if (e !== null) return e } return null }
  const height = (name: string): number => { const m = models.get(name)!, p = parent.get(name)
    if (m.elo !== null) return m.elo
    const base = p ? height(p) : Math.min(...map.models.map(m => m.elo ?? Infinity)), next = above(name)
    return next !== null && next > base ? (base + next) / 2 : base + UNRATED }
  // higher is stronger: heights keep their order, but close ones are pulled apart and far ones brought closer
  const steps = [...new Set([...[...models.keys()].map(height), ...map.levels.map(l => l.elo)])].sort((a, b) => b - a)
  const rows = steps.reduce<number[]>((ys, e, i) => [...ys, i === 0 ? 60 : ys[i - 1] + Math.min(FAR, Math.max(NEAR, (steps[i - 1] - e) * K))], [])
  const yOf = (elo: number) => { const i = steps.findIndex(e => e <= elo)
    if (i <= 0) return i === 0 ? rows[0] : rows[rows.length - 1]
    return rows[i] - ((elo - steps[i]) / (steps[i - 1] - steps[i])) * (rows[i] - rows[i - 1]) }

  const boxes: Box[] = []
  const free = (b: Box) => !boxes.some(o => b.x0 < o.x1 + 8 && o.x0 < b.x1 + 8 && b.y0 < o.y1 + 4 && o.y0 < b.y1 + 4)
  const label = (m: MapModel) => Math.max(measure(m.title, 13.5) + 16, measure(reading(m), 11.5)) + 4
  const nodeBox = (x: number, y: number, side: 1 | -1, room: number): Box => side > 0 ? { x0: x - R, y0: y - 20, x1: x + R + 8 + room, y1: y + 20 } : { x0: x - R - 8 - room, y0: y - 20, x1: x + R, y1: y + 20 }
  const at = new Map<string, Spot>(), ends = new Map<string, Spot>()
  const origin: Spot = { x: 0, y: rows[rows.length - 1] + 100, side: 1 }
  boxes.push({ x0: -30, y0: origin.y - 10, x1: 30, y1: origin.y + 10 })
  const place = (name: string, tries: Array<[number, 1 | -1]>) => {
    const y = yOf(height(name)), room = label(models.get(name)!)
    const found = tries.find(([x, side]) => free(nodeBox(x, y, side, room))) ?? tries[tries.length - 1]
    boxes.push(nodeBox(found[0], y, found[1], room))
    at.set(name, { x: found[0], y, side: found[1] })
  }
  // the trunk first: straight up, with a little sway, moving aside only to keep models apart
  let n = 0
  for (let d = main(null); d; d = main(d.target)) {
    const sway = Math.round(28 * Math.sin(n++ * 0.9))
    place(d.target!, [0, 1, -1, 2, -2, 3, -3, 4, -4].map(i => [sway + i * 60, 1] as [number, 1]))
  }
  // then the other lines that led to a model, out to one side; a line's own line goes on near it
  for (let left = map.directions.filter(d => d.target && !at.has(d.target)); left.length; left = left.filter(d => !at.has(d.target!))) {
    const d = left.find(d => !d.source || at.has(d.source))
    if (!d) break
    const p = d.source ? at.get(d.source)! : origin, onTrunk = Math.abs(p.x) < 200
    const out = onTrunk ? [-1, 1] as const : [Math.sign(p.x) as 1 | -1]
    place(d.target!, out.flatMap(s => [150, 220, 290, 360, 430, 500].map(v => [p.x + s * v, s] as [number, 1 | -1])))
  }
  // last the twigs: short, to the side away from the model's name where there is room
  for (const d of map.directions.filter(d => !d.target)) {
    const p = d.source ? at.get(d.source)! : origin
    const tries = [70, 105, 140, 175, 210].flatMap(v => [-p.side * v, p.side * v]).flatMap(dx => [-24, 0, -48, 24, -72].map(dy => [p.x + dx, p.y + dy] as const))
    const found = tries.find(([ex, ey]) => free({ x0: ex - END - 2, y0: ey - END - 2, x1: ex + END + 2, y1: ey + END + 2 })) ?? tries[0]
    boxes.push({ x0: found[0] - END, y0: found[1] - END, x1: found[0] + END, y1: found[1] + END })
    ends.set(d.id, { x: found[0], y: found[1], side: found[0] < p.x ? -1 : 1 })
  }
  // the trunk in the middle of the room if it fits, and nothing over the names of the height lines
  const left = Math.min(...boxes.map(b => b.x0)), right = Math.max(...boxes.map(b => b.x1))
  const shift = Math.max(GUTTER - left, Math.min(room / 2, room - 30 - right))
  for (const p of [origin, ...at.values(), ...ends.values()]) p.x += shift
  const width = Math.max(right + shift + 30, room)
  return { at, ends, origin, yOf, width, height: origin.y + 90, depth: (name: string) => { let n = 0; for (let p = parent.get(name); p; p = parent.get(p)) n++; return n } }
}

/** A few stars, always in the same places. */
function stars(width: number, height: number) {
  let seed = 7
  const next = () => (seed = (seed * 16807) % 2147483647) / 2147483647
  return Array.from({ length: Math.round(width * height / 9000) }, () => ({ x: next() * width, y: next() * height, r: 0.5 + next() * 1.1, o: 0.15 + next() * 0.45 }))
}

/** The roadmap drawn as a tree that grows from the ground: a model stands as high as its Elo, a direction is a branch to the model it led to,
 * and a direction that led nowhere is a withered twig ending in a cross. Lines across mark how strong the fixed opponents are. */
export function RoadMap({ map, chosen, onChoose, room = 0 }: { map: Roadmap; chosen: Chosen; onChoose(c: Chosen): void; room?: number }) {
  const { at, ends, origin, yOf, width, height, depth } = layout(map, room)
  const models = new Map(map.models.map(m => [m.name, m])), best = Math.max(...map.models.map(m => m.elo ?? -Infinity))
  const isModel = (m: MapModel) => chosen !== null && 'model' in chosen && chosen.model === m.name
  const isDirection = (d: MapDirection) => chosen !== null && 'direction' in chosen && chosen.direction === d.id
  const when = new Map(map.directions.map((d, i) => [d.id, i * PACE]))
  const grown = new Map(map.directions.filter(d => d.target).map(d => [d.target!, when.get(d.id)! + 0.5]))
  const deepest = Math.max(1, ...[...at.keys()].map(depth)), strongest = Math.max(...map.levels.map(l => l.elo))
  const delay = (s: number) => ({ '--d': `${s.toFixed(2)}s` }) as CSSProperties
  return (
    <svg className="road-map" width={width} height={height} role="group" aria-label={t('进化树', 'Evolution tree')}>
      <defs>
        <linearGradient id="sky" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stopColor="#060a14" /><stop offset="1" stopColor="#13213a" /></linearGradient>
        <linearGradient id="soil" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stopColor="#2b2017" /><stop offset="1" stopColor="#0d0906" /></linearGradient>
        <linearGradient id="beyond" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stopColor="#f5c451" stopOpacity="0.13" /><stop offset="1" stopColor="#f5c451" stopOpacity="0.02" /></linearGradient>
        <filter id="glow" filterUnits="userSpaceOnUse" x={0} y={0} width={width} height={height}><feGaussianBlur stdDeviation="3.5" result="b" /><feMerge><feMergeNode in="b" /><feMergeNode in="SourceGraphic" /></feMerge></filter>
        {/* a model's ring is drawn where its group was moved to, so its glow is measured on the ring itself */}
        <filter id="glow-ring" x="-60%" y="-60%" width="220%" height="220%"><feGaussianBlur stdDeviation="3.5" result="b" /><feMerge><feMergeNode in="b" /><feMergeNode in="SourceGraphic" /></feMerge></filter>
        <radialGradient id="halo"><stop offset="0" stopColor="#f5c451" stopOpacity="0.55" /><stop offset="1" stopColor="#f5c451" stopOpacity="0" /></radialGradient>
      </defs>
      <rect className="sky" width={width} height={origin.y} fill="url(#sky)" />
      {stars(width, origin.y - 40).map((s, i) => <circle key={i} className="star-dot" cx={s.x} cy={s.y} r={s.r} opacity={s.o} />)}
      <rect className="beyond" y={0} width={width} height={yOf(strongest)} fill="url(#beyond)" />
      {map.levels.map(l => (
        <g key={l.name} className={`level${l.elo === strongest ? ' top' : ''}`} style={delay(0.2)}>
          <path d={`M0 ${yOf(l.elo)}H${width}`} /><text x={14} y={yOf(l.elo) - 5}>{l.name} <tspan className="value">{Math.round(l.elo)}</tspan></text>
        </g>))}
      {strongest > -Infinity && <text className="beyond-name" x={14} y={yOf(strongest) - 22}>{t('▲ 超过所有固定对手', '▲ above every fixed opponent')}</text>}
      <rect className="soil" y={origin.y} width={width} height={height - origin.y} fill="url(#soil)" />
      <path className="horizon" d={`M0 ${origin.y}H${width}`} />
      <g className="roots">{[[-70, 46], [-34, 70], [8, 78], [42, 58], [80, 40]].map(([dx, dy], i) => <path key={i} d={`M${origin.x} ${origin.y}C${origin.x + dx * 0.2} ${origin.y + dy * 0.6} ${origin.x + dx * 0.8} ${origin.y + dy * 0.5} ${origin.x + dx} ${origin.y + dy}`} />)}</g>
      <text className="ground-name" x={14} y={origin.y + 26}>{t('从零开始', 'From scratch')}</text>

      {map.directions.map(d => {
        const a = d.source ? at.get(d.source)! : origin, dead = !d.target, b = d.target ? at.get(d.target)! : ends.get(d.id)!
        const stage = d.target ? models.get(d.target)!.stage : d.source ? models.get(d.source)!.stage : 0
        const path = dead ? `M${a.x} ${a.y}C${a.x + (b.x - a.x) * 0.55} ${a.y - 16} ${b.x - (b.x - a.x) * 0.3} ${b.y} ${b.x} ${b.y}` : `M${a.x} ${a.y}C${a.x} ${(a.y + b.y) / 2} ${b.x} ${(a.y + b.y) / 2} ${b.x} ${b.y}`
        const thick = dead ? 2 : Math.max(2.6, 11 - (8 * depth(d.target!)) / deepest)
        return (
          <g key={d.id} className={`direction ${d.verdict} st${stage}${isDirection(d) ? ' chosen' : ''}`} role="button" tabIndex={0} aria-label={d.title} aria-pressed={isDirection(d)}
            onClick={() => onChoose(isDirection(d) ? null : { direction: d.id })} onKeyDown={e => e.key === 'Enter' && onChoose({ direction: d.id })}>
            <title>{`${d.title}：${d.summary}`}</title>
            <path className="hit" d={path} />
            <path className="line grow" d={path} pathLength={1} strokeWidth={thick} style={delay(when.get(d.id)!)} />
            {d.verdict === 'dead' && <g transform={`translate(${b.x} ${b.y})`}><g className="end pop" style={delay(when.get(d.id)! + 0.5)}><circle r={END} /><path d="M-4.5 -4.5L4.5 4.5M4.5 -4.5L-4.5 4.5" /></g></g>}
            {d.verdict === 'open' && <g transform={`translate(${b.x} ${b.y})`}><g className="end pop" style={delay(when.get(d.id)! + 0.5)}><circle r={END} /><text y={4} textAnchor="middle">…</text></g></g>}
          </g>)
      })}
      <circle className="seed" cx={origin.x} cy={origin.y} r={6} />

      {[...at.entries()].map(([name, p]) => { const m = models.get(name)!, top = m.elo === best, side = p.side
        return (
          <g key={name} transform={`translate(${p.x} ${p.y})`}>
            <g className={`tile st${m.stage} ${m.family ?? ''}${m.replaced ? ' replaced' : ''}${top ? ' best' : ''}${m.elo === null ? ' unrated' : ''}${isModel(m) ? ' chosen' : ''} pop`} style={delay(grown.get(name) ?? 0)}
              role="button" tabIndex={0} aria-label={m.title} aria-pressed={isModel(m)} onClick={() => onChoose(isModel(m) ? null : { model: m.name })} onKeyDown={e => e.key === 'Enter' && onChoose({ model: m.name })}>
              <title>{m.name}</title>
              {top && <circle className="halo" r={R * 2.6} fill="url(#halo)" />}
              <rect className="hit" x={side > 0 ? -R : -R - 8 - measure(m.title, 13.5) - 20} y={-20} width={R * 2 + 8 + measure(m.title, 13.5) + 20} height={40} />
              <circle className="ring" r={R} /><Glyph family={m.family} />
              <text className="name" x={side * (R + 8)} y={-2} textAnchor={side > 0 ? 'start' : 'end'}>{m.title}{top && <tspan className="star"> ★</tspan>}</text>
              <text className="elo" x={side * (R + 8)} y={14} textAnchor={side > 0 ? 'start' : 'end'}>{reading(m)}</text>
            </g>
          </g>)
      })}
    </svg>
  )
}

/** What the marks of the tree mean, with each stage's colour and dates. */
export function MapKey({ map }: { map: Roadmap }) {
  const line = (cls: string) => <svg width={28} height={10} aria-hidden="true"><path className={`line ${cls}`} d="M1 5H27" /></svg>
  return (
    <div className="map-key">
      <p>{map.stages.map((s, i) => <span key={i} className={`key-stage st${i}`}><i />{s.name} <small>{span(s.start, s.end)}</small></span>)}</p>
      <p>
        <span className="direction dead">{line('')}{t('不通 ✕', 'did not work ✕')}</span>
        <span className="key-chip mlp"><i />MLP</span><span className="key-chip cnn"><i />CNN</span><span className="key-chip residual"><i />ResNet</span>
        <span><b className="key-star">★</b> {t('无搜索最强', 'strongest without search')}</span>
        <span>{t('越高越强（无搜索 Elo，间距按序压缩）；横线是固定对手', 'higher is stronger (Elo without search, spacing eased); lines across are the fixed opponents')}</span>
        <span className="hint">{t('点击模型或树枝查看详情 · 拖动平移', 'Click a model or a branch for details · drag to pan')}</span>
      </p>
    </div>
  )
}
