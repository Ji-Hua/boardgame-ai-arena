import { useEffect, useState, type ReactNode } from 'react'
import { Link, useRevalidator } from 'react-router-dom'
import type { Difference, ModelLine, Rate, RunLine, Strength } from '../api'
import { count, how, KIND, many, percent, signed, STATUS, time } from '../text'

export const modelPath = (sha: string) => `/models/${sha.slice(0, 16)}`
export const runPath = (id: string) => `/runs/${id}`
export const experimentPath = (id: string) => `/experiments/${encodeURIComponent(id)}`

/** A win rate as a dot with its error bar on a 0-100 scale that is cut at `from`. Colour says only: in the leading group or not. */
export function RateBar({ value, leading = false, opponent, from = 0.4 }: { value: Rate | null; leading?: boolean; opponent: string; from?: number }) {
  if (!value) return <span className="rate none">未评测</span>
  const at = (x: number) => `${Math.min(100, Math.max(0, (100 * (x - from)) / (1 - from)))}%`
  const error = value.error ?? 0
  const label = `对 ${opponent} 胜率 ${percent(value.rate)}%${value.error === null ? '' : ` ±${percent(error)}`}，去重后 ${count(value.games)} 局`
  return (
    <span className={`rate${leading ? ' leading' : ''}`} title={label} aria-label={label}>
      <span className="track" aria-hidden="true">
        <i className="half" style={{ left: at(0.5) }} />
        <i className="span" style={{ left: at(value.rate - error), right: `calc(100% - ${at(value.rate + error)})` }} />
        <i className="dot" style={{ left: at(value.rate) }} />
      </span>
      <span className="figure">{percent(value.rate)}{value.error !== null && <small> ±{percent(error)}</small>}</span>
    </span>
  )
}

export const RateText = ({ value }: { value: Rate | null }) =>
  value ? <span className="figure">{percent(value.rate)}%{value.error !== null && <small> ±{percent(value.error)}</small>}</span> : <span className="muted">未评测</span>

const VERDICT = { better: ['▲', '显著提升'], worse: ['▼', '显著下降'], unclear: ['≈', '无显著差异'] } as const

export function Verdict({ d }: { d: Difference }) {
  const [mark, word] = VERDICT[d.verdict]
  const title = `${how(d)}，对 ${d.opponent}：胜率差 ${signed(d.difference)} ±${percent(d.error)} 个百分点，${d.paired ? `${d.openings} 个相同开局配对检验` : '开局集不同，合并误差估计'}`
  return <span className={`verdict ${d.verdict}`} title={title}><b aria-hidden="true">{mark}</b> {word} {signed(d.difference)}</span>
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
      <small>{[model.sha256.slice(0, 4), model.parameters && many(model.parameters, '参数')].filter(Boolean).join(' · ')}{note}</small>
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
  useEffect(() => { document.title = `${title} · Quoridor 实验室` }, [title])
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
      <nav className="toc" aria-label="页内目录">{order.map((q, i) => <a key={q.id} href={`#${q.id}`} aria-current={here === q.id ? 'true' : undefined}><i>{number(i)}</i>{q.title}</a>)}</nav>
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
