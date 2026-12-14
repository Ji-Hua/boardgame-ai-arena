import type { MapDirection, MapModel, Roadmap } from '../api'
import { t } from '../lang'

/** Where something is chosen on the map: a model by name or a direction by id. */
export type Chosen = { model: string } | { direction: string } | null

const TILE = { w: 226, h: 54 }, STEP = { x: 272, y: 72 }, ORIGIN = 14, TOP = 44, END = 12

/** A small picture of the kind of network: layers for an MLP, a grid for a CNN, a grid with a skip for a residual network. */
function Glyph({ family, x, y }: { family: string | null; x: number; y: number }) {
  if (family === 'mlp') return <g className="glyph" transform={`translate(${x} ${y})`}>{[4, 11, 18].map(v => <rect key={v} x={2} y={v} width={22} height={4} rx={1.5} />)}</g>
  if (family === 'cnn' || family === 'residual') return <g className="glyph" transform={`translate(${x} ${y})`}>{[0, 1, 2].flatMap(i => [0, 1, 2].map(j => <rect key={`${i}${j}`} x={3 + i * 7} y={3 + j * 7} width={5.5} height={5.5} rx={1} />))}{family === 'residual' && <path d="M1 12 C -4 0 30 0 25 12" fill="none" />}</g>
  return <g className="glyph" transform={`translate(${x} ${y})`}><circle cx={13} cy={13} r={9} /></g>
}

/** The text cut to about the given width: a wide character takes 14 pixels, a narrow one 8. */
function fit(text: string, room: number) {
  let used = 0
  for (let i = 0; i < text.length; i++) {
    used += text.charCodeAt(i) > 0x2e7f ? 14 : 8
    if (used > room) return `${text.slice(0, i - 1)}…`
  }
  return text
}

const day = (s: number) => { const d = new Date(s * 1000); return t(`${d.getMonth() + 1}月${d.getDate()}日`, d.toLocaleDateString('en-US', { month: 'short', day: 'numeric' })) }
/** When a stage's models were trained: one day, or from one to another. */
const span = (a: number | null, b: number | null) => (!a || !b ? '' : day(a) === day(b) ? day(a) : `${day(a)} – ${day(b)}`)

interface Placed { x: number; y: number }
const columnX = (depth: number) => 80 + (depth - 1) * STEP.x

/** Lays the map out from the left, one column for each direction taken. The line that goes furthest stays on one row;
 * directions that led nowhere stack on the rows beside their model, away from that line, and so do other lines. */
function layout(map: Roadmap) {
  const at = new Map<string, Placed>(), ends = new Map<string, Placed>()
  const from = (source: string | null) => map.directions.filter(d => d.source === source)
  const reach = (name: string): number => 1 + Math.max(0, ...from(name).filter(d => d.target).map(d => reach(d.target!)))
  const place = (key: string, source: string | null, depth: number, row: number, away: number) => {
    at.set(key, { x: key ? columnX(depth) : 0, y: row * STEP.y })
    const next = from(source), main = next.filter(d => d.target).sort((a, b) => reach(b.target!) - reach(a.target!))[0]
    let side = 0
    for (const d of next) {
      if (d === main) continue
      side += 1
      if (d.target) place(d.target, d.target, depth + 1, row - away * side, away)
      else ends.set(d.id, { x: (source ? columnX(depth) + TILE.w : ORIGIN * 2) + 70, y: (row - away * side) * STEP.y + TILE.h / 2 })
    }
    if (main) place(main.target!, main.target, depth + 1, row, away)
  }
  place('', null, 0, 0, 1)
  const top = Math.min(...[...at.values()].map(p => p.y), ...[...ends.values()].map(p => p.y - TILE.h / 2))
  for (const p of [...at.values(), ...ends.values()]) p.y += TOP - top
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
  // a band from the first model of a stage to where the next stage begins
  const firsts = map.stages.map((_, i) => Math.min(...map.models.filter(m => m.stage === i).map(m => at.get(m.name)!.x)))
  const stages = map.stages.map((stage, i) => { const later = firsts.slice(i + 1).filter(Number.isFinite)
    return Number.isFinite(firsts[i]) ? { name: stage.name, date: span(stage.start, stage.end), x0: firsts[i] - 18, x1: later.length ? Math.min(...later) - 26 : width - 10 } : null })
  return (
    <svg className="road-map" width={width} height={height} role="group" aria-label={t('进化路线图', 'Roadmap')}>
      {stages.map((s, i) => s && <g key={i} className="stage"><rect x={s.x0} y={2} width={s.x1 - s.x0} height={height - 4} rx={12} /><text x={s.x0 + 14} y={24}><tspan className="name">{s.name}</tspan><tspan className="date" dx={8}>{s.date}</tspan></text></g>)}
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
          <g key={name} className={`tile ${m.family ?? ''}${m.replaced ? ' replaced' : ''}${m.elo === best ? ' best' : ''}${isModel(m) ? ' chosen' : ''}`} role="button" tabIndex={0} aria-label={m.title} aria-pressed={isModel(m)}
            transform={`translate(${p.x} ${p.y})`} onClick={() => onChoose(isModel(m) ? null : { model: m.name })} onKeyDown={e => e.key === 'Enter' && onChoose({ model: m.name })}>
            <rect className="body" width={TILE.w} height={TILE.h} rx={10} /><rect className="badge" x={8} y={11} width={32} height={32} rx={8} /><Glyph family={m.family} x={11} y={14} />
            {m.elo === best && <text className="star" x={TILE.w - 16} y={19}>★</text>}
            <title>{m.name}</title>
            <text className="name" x={50} y={24}>{fit(m.title, TILE.w - 74)}</text>
            <text className="elo" x={50} y={42}>{m.elo !== null ? `Elo ${Math.round(m.elo)}` : m.search_elo !== null ? `${m.search} · Elo ${Math.round(m.search_elo)}` : t('未评分', 'not rated')}</text>
          </g>)
      })}
    </svg>
  )
}

/** What the marks of the map mean. */
export function MapKey() {
  const line = (cls: string) => <svg width={30} height={10} aria-hidden="true"><path className={`line ${cls}`} d="M1 5H29" /></svg>
  const chip = (fam: string, label: string) => <span className={`key-chip ${fam}`}><i />{label}</span>
  return (
    <p className="map-key">
      <span className="direction works">{line('')}{t('走通', 'worked')}</span>
      <span className="direction dead">{line('')}{t('不通 ✕', 'did not work ✕')}</span>
      <span className="direction open">{line('')}{t('未定 …', 'open …')}</span>
      {chip('mlp', 'MLP')}{chip('cnn', 'CNN')}{chip('residual', 'ResNet')}
      <span><b className="key-star">★</b> {t('无搜索最强', 'strongest without search')}</span>
      <span className="hint">{t('点击模型或连线查看详情 · 拖动平移', 'Click a model or a line for details · drag to pan')}</span>
    </p>
  )
}
