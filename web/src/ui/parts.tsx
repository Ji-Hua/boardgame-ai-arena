import { useEffect, useState, type ReactNode } from 'react'
import { Link, useRevalidator } from 'react-router-dom'
import type { Difference, ModelLine, Rate, RunLine, SetRate, Strength } from '../api'
import { count, how, KIND, many, percent, PURPOSE, signed, STATUS, time } from '../text'
import { t } from '../lang'

export const modelPath = (sha: string) => `/models/${sha.slice(0, 16)}`
export const runPath = (id: string) => `/runs/${id}`
/** At most MOST models next to each other, measured against base. */
export const MOST = 5
export const comparePath = (shas: string[], base?: string) => `/models?view=compare${[...new Set(shas)].slice(0, MOST).map(s => `&m=${s.slice(0, 16)}`).join('')}${base ? `&base=${base.slice(0, 16)}` : ''}`
export const experimentPath = (id: string) => `/experiments/${encodeURIComponent(id)}`

/** How many games a result rests on: different games, recorded games if some of them were identical, and the openings they started from. */
export const gamesOf = (r: Rate) => t(
  `${r.played > r.games ? `去重后 ${count(r.games)} 局（原始 ${count(r.played)} 局）` : `${count(r.games)} 局`}，${count(r.openings)} 个开局`,
  `${r.played > r.games ? `${count(r.games)} different games (${count(r.played)} recorded)` : `${count(r.games)} games`}, ${count(r.openings)} openings`)
export const Counts = ({ r }: { r: Rate }) => <>{t(`${count(r.games)} 局`, `${count(r.games)} games`)}{r.played > r.games && <small>{t(`去重前 ${count(r.played)} 局`, `${count(r.played)} before removing repeats`)}</small>}<small>{t(`${count(r.openings)} 个开局`, `${count(r.openings)} openings`)}</small></>

const SETS = ['D2', 'D3'].flatMap(opponent => ['daily', 'acceptance'].map(purpose => ({ opponent, purpose })))
const has = (sets: SetRate[], s: { opponent: string; purpose: string }) => sets.find(x => x.opponent === s.opponent && x.purpose === s.purpose)
export const missingSets = (sets: SetRate[]) => SETS.filter(s => !has(sets, s)).map(s => `${s.opponent} ${PURPOSE[s.purpose]}`)
/** Which opponents and which kinds of openings a result covers, and which are missing. */
export function Coverage({ sets, label }: { sets: SetRate[]; label: string }) {
  const old = sets.filter(s => s.purpose === 'retired')
  return <p className="coverage"><small>{label}</small>{[...SETS, ...old].map(s => { const r = has(sets, s); return <span key={s.opponent + s.purpose} className={r ? '' : 'none'} title={r && gamesOf(r.value)}>{s.opponent} {PURPOSE[s.purpose]} {r ? <b>{percent(r.value.rate)}%{r.value.error !== null && ` ±${percent(r.value.error)}`} · {t(`${r.value.openings} 开局`, `${r.value.openings} openings`)}</b> : t('未评测', 'not evaluated')}</span> })}</p>
}

/** A win rate as a dot with its error bar on a 0-100 scale that is cut at `from`. Colour says only: in the leading group or not. */
export function RateBar({ value, leading = false, opponent, from = 0.4, counts = false }: { value: Rate | null; leading?: boolean; opponent: string; from?: number; counts?: boolean }) {
  if (!value) return <span className="rate none">{t('未评测', 'not evaluated')}</span>
  const at = (x: number) => `${Math.min(100, Math.max(0, (100 * (x - from)) / (1 - from)))}%`
  const error = value.error ?? 0
  const label = t(`对 ${opponent} 胜率 ${percent(value.rate)}%${value.error === null ? '' : ` ±${percent(error)}`}，${gamesOf(value)}`, `Win rate vs ${opponent} ${percent(value.rate)}%${value.error === null ? '' : ` ±${percent(error)}`}, ${gamesOf(value)}`)
  return (
    <span className={`rate${leading ? ' leading' : ''}`} title={label} aria-label={label}>
      <span className="track" aria-hidden="true">
        <i className="half" style={{ left: at(0.5) }} />
        <i className="span" style={{ left: at(value.rate - error), right: `calc(100% - ${at(value.rate + error)})` }} />
        <i className="dot" style={{ left: at(value.rate) }} />
      </span>
      <span className="figure">{percent(value.rate)}{value.error !== null && <small> ±{percent(error)}</small>}</span>
      {counts && <small className="counted">{gamesOf(value)}</small>}
    </span>
  )
}

export const RateText = ({ value }: { value: Rate | null }) =>
  value ? <span className="figure">{percent(value.rate)}%{value.error !== null && <small> ±{percent(value.error)}</small>}</span> : <span className="muted">{t('未评测', 'not evaluated')}</span>

const VERDICT = t<Record<Difference['verdict'], readonly [string, string]>>({ better: ['▲', '显著提升'], worse: ['▼', '显著退化'], equivalent: ['＝', '基本等效'], unclear: ['～', '证据不足'] }, { better: ['▲', 'clearly better'], worse: ['▼', 'clearly worse'], equivalent: ['＝', 'equivalent'], unclear: ['～', 'not enough evidence'] })

export function Verdict({ d }: { d: Difference }) {
  const [mark, word] = VERDICT[d.verdict]
  const title = t(`${how(d)}，对 ${d.opponent}：胜率差 ${signed(d.difference)} ±${percent(d.error)} 个百分点，${d.paired ? `${d.openings} 个相同开局配对检验` : '开局集不同，合并误差估计'}`,
    `${how(d)}, vs ${d.opponent}: difference in win rate ${signed(d.difference)} ±${percent(d.error)} points, ${d.paired ? `paired test over ${d.openings} shared openings` : 'different openings, errors combined'}`)
  return <span className={`verdict ${d.verdict}`} title={title}><b aria-hidden="true">{mark}</b> {word} {signed(d.difference)} <small>±{percent(d.error)}</small></span>
}

/** Playing directly, and the deepest plain search: enough to judge a training at a glance. */
export function mainStrengths(all: Strength[]) {
  const plain = all.filter(s => !Object.keys(s.settings).length), search = plain.filter(s => s.search === 'puct').at(-1)
  return [...plain.filter(s => !s.search), ...(search ? [search] : [])]
}

export const RunStatus = ({ run }: { run: Pick<RunLine, 'status'> }) => <span className={`status ${run.status}`}>{STATUS[run.status] ?? run.status}</span>

export function ModelName({ model, note }: { model: ModelLine; note?: ReactNode }) {
  return (
    <span className="name">
      <Link to={modelPath(model.sha256)}>{model.name}</Link>
      <small>{[model.sha256.slice(0, 4), model.parameters && many(model.parameters, t('参数', 'parameters'))].filter(Boolean).join(' · ')}{note}</small>
    </span>
  )
}

export function RunRow({ run, lead, children }: { run: RunLine; lead?: ReactNode; children?: ReactNode }) {
  return (
    <li className="run">
      <div className="line">
        {lead}<RunStatus run={run} /><Link to={runPath(run.id)}>{run.name}</Link>
        <small>{KIND[run.kind] ?? run.kind} · {time(run.created)}</small>
      </div>
      {run.error && <p className="error">{run.error}</p>}
      {children}
    </li>
  )
}

export function Page({ title, aside, children }: { title: string; aside?: ReactNode; children: ReactNode }) {
  useEffect(() => { document.title = `${title} · ${t('Quoridor 实验室', 'Quoridor lab')}` }, [title])
  return <main><header className="page"><h1>{title}</h1>{aside}</header>{children}</main>
}

/** One part of a page about a run, an experiment or a model: its answer in a few words, and everything behind it. */
export interface Section { id: string; title: string; value?: ReactNode; note?: ReactNode; detail: ReactNode }

/** The answers as tiles, then the parts in the same order, with a list of them that stays in sight. first: the part that matters most now. */
export function Sections({ items, first = null }: { items: Section[]; first?: string | null }) {
  const order = first ? [...items.filter(i => i.id === first), ...items.filter(i => i.id !== first)] : items, ids = order.map(o => o.id).join()
  const [here, setHere] = useState(order[0].id)
  useEffect(() => {
    const look = () => setHere(ids.split(',').filter(id => (document.getElementById(id)?.getBoundingClientRect().top ?? 1e9) < 160).at(-1) ?? ids.split(',')[0])
    look(); addEventListener('scroll', look, { passive: true })
    return () => removeEventListener('scroll', look)
  }, [ids])
  const number = (i: number) => String(i + 1).padStart(2, '0')
  return <>
    <ol className="tiles">{order.map((q, i) => q.value !== undefined && <li key={q.id} className={q.id === first ? 'now' : ''}><a href={`#${q.id}`}><i>{number(i)}</i>{q.title}</a><strong>{q.value}</strong>{q.note && <p>{q.note}</p>}</li>)}</ol>
    <div className="report">
      <nav className="toc" aria-label={t('页内目录', 'Contents')}>{order.map((q, i) => <a key={q.id} href={`#${q.id}`} aria-current={here === q.id ? 'true' : undefined}><i>{number(i)}</i>{q.title}</a>)}</nav>
      <div>{order.map((q, i) => <section key={q.id} id={q.id} className="panel"><h2><i>{number(i)}</i>{q.title}</h2>{q.detail}</section>)}</div>
    </div>
  </>
}

/** Reload the page's data every few seconds while something on it is still running. */
export function useLive(active: boolean, seconds = 10) {
  const { revalidate } = useRevalidator()
  useEffect(() => {
    if (!active) return
    const timer = setInterval(() => { if (document.visibilityState === 'visible') void revalidate() }, seconds * 1000)
    return () => clearInterval(timer)
  }, [active, seconds, revalidate])
}
