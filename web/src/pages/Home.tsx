import { useEffect, useRef, type PointerEvent, type ReactNode } from 'react'
import { Link, useLoaderData, useSearchParams, type LoaderFunctionArgs } from 'react-router-dom'
import { get, type Chart, type DirectionDetail, type Fact, type MapDirection, type ModelSheet, type Roadmap } from '../api'
import { t } from '../lang'
import { SmallChart } from '../ui/charts'
import { RoadMap, type Chosen } from '../ui/Map'
import { modelPath, runPath } from '../ui/parts'

export async function loader({ request: { url, signal } }: LoaderFunctionArgs) {
  const asked = new URL(url).searchParams, model = asked.get('model'), direction = asked.get('direction')
  const [map, sheet, detail] = await Promise.all([
    get<Roadmap>('roadmap', signal),
    model ? get<ModelSheet>(`roadmap/models/${encodeURIComponent(model)}`, signal) : null,
    direction ? get<DirectionDetail>(`roadmap/directions/${encodeURIComponent(direction)}`, signal) : null,
  ])
  return { map, sheet, detail }
}

const VERDICT: Record<MapDirection['verdict'], string> = t({ works: '✓ 走通', dead: '✕ 不通', open: '… 未定' }, { works: '✓ worked', dead: '✕ did not work', open: '… open' })
const FATE: Record<DirectionDetail['tried'][number]['fate'], string> = t({ kept: '保留', dropped: '放弃', open: '待定', untested: '未评测' }, { kept: 'kept', dropped: 'dropped', open: 'open', untested: 'untested' })
const OUTCOME = t({ win: '胜', draw: '和', loss: '负' }, { win: 'W', draw: 'D', loss: 'L' })
const pct = (wins: number, games: number) => `${Math.round((wins / games) * 100)}%`

function Facts({ facts }: { facts: Fact[] }) {
  return <dl className="sheet-facts">{facts.map(f => <div key={f.label}><dt>{f.label}</dt><dd>{f.link ? <Link to={f.link}>{f.value}</Link> : f.value}</dd></div>)}</dl>
}

/** The panel every model and every direction opens in: what it is, a sentence or two, the facts and the charts. */
function Sheet({ kind, title, mark, summary, facts, charts, children, onClose }: { kind: string; title: ReactNode; mark?: ReactNode; summary: string; facts: Fact[]; charts: Chart[]; children?: ReactNode; onClose(): void }) {
  return (
    <aside className="sheet" aria-label={kind}>
      <header><small>{kind}</small><button className="close" onClick={onClose} aria-label={t('关闭', 'Close')}>×</button></header>
      <h2>{title}{mark}</h2>
      {summary && <p className="summary">{summary}</p>}
      {facts.length > 0 && <Facts facts={facts} />}
      {charts.map(c => <SmallChart key={c.title} c={c} />)}
      {children}
    </aside>
  )
}

function ModelPanel({ s, choose }: { s: ModelSheet; choose(c: Chosen): void }) {
  return (
    <Sheet kind={t('模型', 'Model')} title={s.model.name} summary={s.summary} facts={s.facts} charts={s.charts} onClose={() => choose(null)}>
      {s.came && <p className="from">{t('来自方向', 'From the direction')} <button className="link" onClick={() => choose({ direction: s.came!.id })}>{s.came.title}</button></p>}
      {s.games.length > 0 && <section><h3>{t('对局', 'Games')} <small className="muted">{t(`共 ${s.total} 局`, `${s.total} in all`)}</small></h3>
        <ul className="sheet-games">{s.games.map(g => { const other = g.players.find(p => p.model !== s.model.id) ?? g.players[1]
          return <li key={g.id}><Link to={`/games/${g.id}`}>{g.outcome && <span className={`outcome ${g.outcome}`}>{OUTCOME[g.outcome]}</span>}{t('对', 'vs')} {other.name}<small className="muted">{t(`${g.plies} 步`, `${g.plies} plies`)}</small></Link></li> })}</ul>
        <Link to={`/games?model=${s.model.id.slice(0, 16)}`}>{t('全部对局 →', 'All games →')}</Link></section>}
      <p><Link to={modelPath(s.model.id)}>{t('模型完整页面 →', 'The full model page →')}</Link></p>
    </Sheet>
  )
}

function DirectionPanel({ d, choose, nameOf }: { d: DirectionDetail; choose(c: Chosen): void; nameOf(sha: string): string }) {
  return (
    <Sheet kind={t('实验方向', 'Direction')} title={d.direction.title} mark={<span className={`verdict-mark ${d.direction.verdict}`}>{VERDICT[d.direction.verdict]}</span>} summary={d.direction.summary} facts={d.facts} charts={d.charts} onClose={() => choose(null)}>
      <p className="from">{d.source ? <button className="link" onClick={() => choose({ model: nameOf(d.source!.id) })}>{d.source.name}</button> : t('从零开始', 'From scratch')}{' → '}
        {d.target ? <button className="link" onClick={() => choose({ model: nameOf(d.target!.id) })}>{d.target.name}</button> : d.direction.verdict === 'dead' ? '✕' : '…'}</p>
      {d.tried.length > 0 && <section><h3>{t('尝试', 'Tries')}</h3>
        <table className="sheet-runs"><thead><tr><th>{t('模型或训练', 'Model or training')}</th><th>{t('结果', 'Outcome')}</th><th className="num">Elo</th><th className="num">{t('搜索 Elo', 'Search Elo')}</th></tr></thead>
          <tbody>{d.tried.map(c => <tr key={c.title}><td>{c.model ? <Link to={modelPath(c.model.id)} title={c.model.name}>{c.title}</Link> : c.run ? <Link to={runPath(c.run.id)}>{c.title}</Link> : c.title}</td>
            <td><span className={`fate ${c.fate}`}>{FATE[c.fate]}</span></td><td className="num">{c.elo !== null ? Math.round(c.elo) : '—'}</td>
            <td className="num" title={c.search ?? undefined}>{c.search_elo !== null ? Math.round(c.search_elo) : '—'}</td></tr>)}</tbody></table></section>}
      {d.runs.length > 0 && <section><h3>{t('训练', 'Trainings')}</h3>
        <table className="sheet-runs"><thead><tr><th>{t('训练', 'Training')}</th><th>{t('网络', 'Network')}</th><th className="num">{t('局数', 'Games')}</th><th className="num">{t('对随机', 'vs Random')}</th></tr></thead>
          <tbody>{d.runs.map(r => <tr key={r.run.id}><td><Link to={runPath(r.run.id)}>{r.run.name}</Link></td><td>{r.network ?? '—'}</td><td className="num">{r.games?.toLocaleString() ?? '—'}</td>
            <td className="num">{r.wins !== null && r.checked ? pct(r.wins, r.checked) : '—'}</td></tr>)}</tbody></table></section>}
    </Sheet>
  )
}

/** The home page is the roadmap: models are its tiles, directions of experiment the lines between them; a chosen one opens beside it. */
export function Component() {
  const { map, sheet, detail } = useLoaderData() as Awaited<ReturnType<typeof loader>>
  const [params, setParams] = useSearchParams()
  const chosen: Chosen = params.get('model') ? { model: params.get('model')! } : params.get('direction') ? { direction: params.get('direction')! } : null
  const choose = (c: Chosen) => setParams(c === null ? {} : 'model' in c ? { model: c.model } : { direction: c.direction })
  const area = useRef<HTMLDivElement>(null), drag = useRef<{ x: number; y: number; left: number; top: number } | null>(null)
  const down = (e: PointerEvent) => { if (area.current && e.button === 0) drag.current = { x: e.clientX, y: e.clientY, left: area.current.scrollLeft, top: area.current.scrollTop } }
  const move = (e: PointerEvent) => { const d = drag.current; if (d && area.current) { area.current.scrollLeft = d.left - (e.clientX - d.x); area.current.scrollTop = d.top - (e.clientY - d.y) } }
  const key = chosen === null ? '' : 'model' in chosen ? `m:${chosen.model}` : `d:${chosen.direction}`
  useEffect(() => {  // what is chosen comes into view
    const box = area.current, it = box?.querySelector('[aria-pressed="true"]')
    if (!box || !it || !it.getBoundingClientRect) return
    const a = box.getBoundingClientRect(), b = it.getBoundingClientRect()
    if (b.left < a.left || b.right > a.right) box.scrollLeft += b.left - a.left - (a.width - b.width) / 2
  }, [key])
  return (
    <main className="home-map">
      <div className="map-area" ref={area} onPointerDown={down} onPointerMove={move} onPointerUp={() => { drag.current = null }} onPointerLeave={() => { drag.current = null }}><RoadMap map={map} chosen={chosen} onChoose={choose} /></div>
      {sheet && <ModelPanel s={sheet} choose={choose} />}
      {detail && <DirectionPanel d={detail} choose={choose} nameOf={sha => map.models.find(m => m.sha256 === sha)?.name ?? sha} />}
    </main>
  )
}
