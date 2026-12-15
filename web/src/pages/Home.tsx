import { useEffect, useRef, useState, type PointerEvent, type ReactNode } from 'react'
import { Link, useLoaderData, useSearchParams, type LoaderFunctionArgs } from 'react-router-dom'
import { get, type Choice, type MapDirection, type Roadmap, type Sheet, type Table as TableShape } from '../api'
import { t } from '../lang'
import { SmallChart } from '../ui/charts'
import { MapKey, RoadMap, type Chosen } from '../ui/Map'
import { time } from '../text'

export async function loader({ request: { url, signal } }: LoaderFunctionArgs) {
  const asked = new URL(url).searchParams, model = asked.get('model'), direction = asked.get('direction')
  const [map, sheet] = await Promise.all([
    get<Roadmap>('roadmap', signal),
    model ? get<Sheet>(`roadmap/models/${encodeURIComponent(model)}`, signal) : direction ? get<Sheet>(`roadmap/directions/${encodeURIComponent(direction)}`, signal) : null,
  ])
  return { map, sheet }
}

const VERDICT: Record<MapDirection['verdict'], string> = t({ works: '✓ 走通', dead: '✕ 不通', open: '… 未定' }, { works: '✓ worked', dead: '✕ did not work', open: '… open' })
const KIND = t({ model: '模型', direction: '实验方向' }, { model: 'Model', direction: 'Direction' })
const ROWS = 8

/** Where a fact or a cell leads: another page, or something else on the map. */
function Target({ x, choose, children }: { x: { link?: string | null; choose?: Choice | null }; choose(c: Chosen): void; children: ReactNode }) {
  if (x.choose?.model) return <button className="link" onClick={() => choose({ model: x.choose!.model! })}>{children}</button>
  if (x.choose?.direction) return <button className="link" onClick={() => choose({ direction: x.choose!.direction! })}>{children}</button>
  if (x.link) return <Link to={x.link}>{children}</Link>
  return <>{children}</>
}

const shown = (x: { value?: string; text?: string; when?: number | null }) => (x.when ? time(x.when) : (x.value ?? x.text ?? ''))

function Rows({ table, choose }: { table: TableShape; choose(c: Chosen): void }) {
  const [all, setAll] = useState(false), rows = all ? table.rows : table.rows.slice(0, ROWS)
  return (
    <div className="sheet-table">
      <table><thead><tr>{table.columns.map((c, i) => <th key={i} className={table.numeric[i] ? 'num' : undefined}>{c}</th>)}</tr></thead>
        <tbody>{rows.map((row, i) => <tr key={i}>{row.map((c, j) => <td key={j} className={[table.numeric[j] ? 'num' : '', c.tone ?? ''].join(' ').trim() || undefined}><Target x={c} choose={choose}>{shown(c)}</Target></td>)}</tr>)}</tbody></table>
      {table.rows.length > ROWS && <button className="link more" onClick={() => setAll(!all)}>{all ? t('收起', 'Show fewer') : t(`显示全部 ${table.rows.length} 行`, `Show all ${table.rows.length} rows`)}</button>}
    </div>
  )
}

/** Every model and every direction opens in this panel: a sentence or two, then one section for each question, with its facts, charts or table. */
function SheetPanel({ sheet, choose }: { sheet: Sheet; choose(c: Chosen): void }) {
  return (
    <aside className={`sheet ${sheet.verdict ?? ''}`} aria-label={KIND[sheet.kind]}>
      <header><small>{KIND[sheet.kind]}</small><button className="close" onClick={() => choose(null)} aria-label={t('关闭', 'Close')}>×</button></header>
      <h2>{sheet.title}{sheet.verdict && <span className={`verdict-mark ${sheet.verdict}`}>{VERDICT[sheet.verdict]}</span>}</h2>
      {sheet.summary && <p className="summary">{sheet.summary}</p>}
      {sheet.sections.map(s => (
        <section key={s.title} className="sheet-section">
          <h3>{s.title}</h3>
          {s.note && <p className="note">{s.note}</p>}
          {s.facts.length > 0 && <dl className="sheet-facts">{s.facts.map(f => <div key={f.label} className={shown(f).length > 22 ? 'span' : undefined}><dt>{f.label}</dt><dd><Target x={f} choose={choose}>{shown(f)}</Target></dd></div>)}</dl>}
          {s.charts.map(c => <SmallChart key={c.title} c={c} />)}
          {s.table && <Rows table={s.table} choose={choose} />}
          {s.links.length > 0 && <p className="sheet-links">{s.links.map(l => <Link key={l.label} to={l.link ?? ''}>{l.label}：{l.value} →</Link>)}</p>}
        </section>
      ))}
    </aside>
  )
}

/** The home page is the roadmap: models are its tiles, directions of experiment the lines between them; a chosen one opens beside it. */
export function Component() {
  const { map, sheet } = useLoaderData() as Awaited<ReturnType<typeof loader>>
  const [params, setParams] = useSearchParams()
  const chosen: Chosen = params.get('model') ? { model: params.get('model')! } : params.get('direction') ? { direction: params.get('direction')! } : null
  const choose = (c: Chosen) => setParams(c === null ? {} : 'model' in c ? { model: c.model } : { direction: c.direction })
  const area = useRef<HTMLDivElement>(null), drag = useRef<{ x: number; y: number; left: number; top: number } | null>(null)
  const down = (e: PointerEvent) => { if (area.current && e.button === 0) drag.current = { x: e.clientX, y: e.clientY, left: area.current.scrollLeft, top: area.current.scrollTop } }
  const move = (e: PointerEvent) => { const d = drag.current; if (d && area.current) { area.current.scrollLeft = d.left - (e.clientX - d.x); area.current.scrollTop = d.top - (e.clientY - d.y) } }
  const [room, setRoom] = useState(0)
  useEffect(() => {  // the tree fills the width it has
    const box = area.current
    if (!box || typeof ResizeObserver === 'undefined') return
    const watch = new ResizeObserver(() => setRoom(box.clientWidth))
    watch.observe(box)
    return () => watch.disconnect()
  }, [])
  const key = chosen === null ? '' : 'model' in chosen ? `m:${chosen.model}` : `d:${chosen.direction}`
  useEffect(() => {  // what is chosen comes into view
    const box = area.current, it = box?.querySelector('[aria-pressed="true"]')
    if (!box || !it || !it.getBoundingClientRect) return
    const a = box.getBoundingClientRect(), b = it.getBoundingClientRect()
    if (b.left < a.left || b.right > a.right) box.scrollLeft += b.left - a.left - (a.width - b.width) / 2
    if (b.top < a.top || b.bottom > a.bottom) box.scrollTop += b.top - a.top - (a.height - b.height) / 2
  }, [key])
  useEffect(() => {  // opened with nothing chosen: start at the ground and rise with the tree as it grows
    const box = area.current
    if (!box || chosen !== null || window.matchMedia?.('(prefers-reduced-motion: reduce)')?.matches) return
    const from = (box.scrollTop = box.scrollHeight), begin = performance.now(), length = map.directions.length * 110 + 700
    let frame = 0, held = false
    const hold = () => { held = true }
    const step = (now: number) => {
      if (held) return
      const k = Math.min(1, (now - begin) / length)
      box.scrollTop = from * (1 - k * k * (3 - 2 * k))
      if (k < 1) frame = requestAnimationFrame(step)
    }
    frame = requestAnimationFrame(step)
    box.addEventListener('wheel', hold); box.addEventListener('pointerdown', hold)
    return () => { cancelAnimationFrame(frame); box.removeEventListener('wheel', hold); box.removeEventListener('pointerdown', hold) }
  }, [])  // eslint-disable-line react-hooks/exhaustive-deps
  return (
    <main className="home-map">
      <div className="map-column"><MapKey map={map} />
      <div className="map-area" ref={area} onPointerDown={down} onPointerMove={move} onPointerUp={() => { drag.current = null }} onPointerLeave={() => { drag.current = null }}><RoadMap map={map} chosen={chosen} onChoose={choose} room={room} /></div></div>
      {sheet && <SheetPanel sheet={sheet} choose={choose} />}
    </main>
  )
}
