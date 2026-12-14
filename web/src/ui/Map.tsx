import type { MapDirection, MapModel, Roadmap } from '../api'
import { t } from '../lang'

/** Where something is chosen on the map: a model by name or a direction by id. */
export type Chosen = { model: string } | { direction: string } | null

const TILE = { w: 176, h: 58 }, STEP = { x: 250, y: 84 }, ORIGIN = 14, TOP = 34, END = 13

/** A small picture of the kind of network: layers for an MLP, a grid for a CNN, a grid with a skip for a residual network. */
function Glyph({ family, x, y }: { family: string | null; x: number; y: number }) {
  if (family === 'mlp') return <g className="glyph" transform={`translate(${x} ${y})`}>{[4, 11, 18].map(v => <rect key={v} x={2} y={v} width={22} height={4} rx={1.5} />)}</g>
  if (family === 'cnn' || family === 'residual') return <g className="glyph" transform={`translate(${x} ${y})`}>{[0, 1, 2].flatMap(i => [0, 1, 2].map(j => <rect key={`${i}${j}`} x={3 + i * 7} y={3 + j * 7} width={5.5} height={5.5} rx={1} />))}{family === 'residual' && <path d="M1 12 C -4 0 30 0 25 12" fill="none" />}</g>
  return <g className="glyph" transform={`translate(${x} ${y})`}><circle cx={13} cy={13} r={9} /></g>
}

interface Placed { x: number; y: number }
const columnX = (depth: number) => 80 + (depth - 1) * STEP.x

/** Lays the map out as a tree from the left: one column for each direction taken, one row for each line that ends. */
function layout(map: Roadmap) {
  const at = new Map<string, Placed>(), ends = new Map<string, Placed>()
  let row = 0
  const from = (source: string | null) => map.directions.filter(d => d.source === source)
  const walk = (key: string, source: string | null, depth: number): number => {
    const ys: number[] = []
    for (const d of from(source)) {
      if (d.target) ys.push(walk(d.target, d.target, depth + 1))
      else { const y = row++ * STEP.y; ends.set(d.id, { x: (source ? columnX(depth) + TILE.w : ORIGIN * 2) + 70, y: y + TILE.h / 2 }); ys.push(y) }
    }
    const y = ys.length ? (Math.min(...ys) + Math.max(...ys)) / 2 : row++ * STEP.y
    at.set(key, { x: key ? columnX(depth) : 0, y })
    return y
  }
  walk('', null, 0)
  for (const p of [...at.values(), ...ends.values()]) p.y += TOP
  return { at, ends }
}

/** The roadmap drawn like a tech tree: models are tiles, directions are lines between them; a line that led nowhere ends in a cross. */
export function RoadMap({ map, chosen, onChoose }: { map: Roadmap; chosen: Chosen; onChoose(c: Chosen): void }) {
  const { at, ends } = layout(map), origin = at.get('')!
  const models = new Map(map.models.map(m => [m.name, m])), best = Math.max(...map.models.map(m => m.elo ?? -Infinity))
  const all = [...at.values(), ...ends.values()], width = Math.max(...all.map(p => p.x)) + TILE.w + 20, height = Math.max(...all.map(p => p.y)) + TILE.h + 10
  const start = (d: MapDirection) => (d.source ? { x: at.get(d.source)!.x + TILE.w, y: at.get(d.source)!.y + TILE.h / 2 } : { x: origin.x + ORIGIN * 2, y: origin.y + TILE.h / 2 })
  const finish = (d: MapDirection) => (d.target ? { x: at.get(d.target)!.x, y: at.get(d.target)!.y + TILE.h / 2 } : { x: ends.get(d.id)!.x - END, y: ends.get(d.id)!.y })
  const isModel = (m: MapModel) => chosen !== null && 'model' in chosen && chosen.model === m.name
  const isDirection = (d: MapDirection) => chosen !== null && 'direction' in chosen && chosen.direction === d.id
  const stages = map.stages.map((name, i) => { const xs = map.models.filter(m => m.stage === i).map(m => at.get(m.name)!.x); return xs.length ? { name, x0: Math.min(...xs) - 30, x1: Math.max(...xs) + TILE.w + 30 } : null })
  return (
    <svg className="road-map" width={width} height={height} role="group" aria-label={t('进化路线图', 'Roadmap')}>
      {stages.map((s, i) => s && <g key={i} className="stage"><rect x={s.x0} y={2} width={s.x1 - s.x0} height={height - 4} rx={10} /><text x={s.x0 + 12} y={20}>{s.name}</text></g>)}
      <circle className="origin" cx={origin.x + ORIGIN} cy={origin.y + TILE.h / 2} r={ORIGIN - 4}><title>{t('从零开始', 'From scratch')}</title></circle>
      {map.directions.map(d => { const a = start(d), b = finish(d), path = `M${a.x} ${a.y}C${a.x + 40} ${a.y} ${b.x - 40} ${b.y} ${b.x} ${b.y}`
        return (
          <g key={d.id} className={`direction ${d.verdict}${isDirection(d) ? ' chosen' : ''}`} role="button" tabIndex={0} aria-label={d.title} aria-pressed={isDirection(d)}
            onClick={() => onChoose(isDirection(d) ? null : { direction: d.id })} onKeyDown={e => e.key === 'Enter' && onChoose({ direction: d.id })}>
            <title>{`${d.title}：${d.summary}`}</title>
            <path className="hit" d={path} /><path className="line" d={path} />
            {d.verdict === 'dead' && <g className="end" transform={`translate(${b.x + END} ${b.y})`}><circle r={END} /><path d="M-5 -5L5 5M5 -5L-5 5" /></g>}
            {d.verdict === 'open' && <g className="end" transform={`translate(${b.x + END} ${b.y})`}><circle r={END} /><text y={4} textAnchor="middle">…</text></g>}
          </g>)
      })}
      {[...at.entries()].filter(([k]) => k).map(([name, p]) => { const m = models.get(name)!
        return (
          <g key={name} className={`tile${m.replaced ? ' replaced' : ''}${m.elo === best ? ' best' : ''}${isModel(m) ? ' chosen' : ''}`} role="button" tabIndex={0} aria-label={m.name} aria-pressed={isModel(m)}
            transform={`translate(${p.x} ${p.y})`} onClick={() => onChoose(isModel(m) ? null : { model: m.name })} onKeyDown={e => e.key === 'Enter' && onChoose({ model: m.name })}>
            <rect width={TILE.w} height={TILE.h} rx={8} /><Glyph family={m.family} x={10} y={16} />
            <text className="name" x={46} y={25}>{m.name.length > 17 ? `${m.name.slice(0, 16)}…` : m.name}</text>
            <text className="elo" x={46} y={43}>{m.elo !== null ? `Elo ${Math.round(m.elo)}` : t('未评分', 'not rated')}</text>
          </g>)
      })}
    </svg>
  )
}
