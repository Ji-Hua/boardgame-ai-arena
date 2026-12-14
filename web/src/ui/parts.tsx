import { useEffect, type ReactNode } from 'react'
import { Link, useRevalidator } from 'react-router-dom'
import type { Change, Difference, ModelLine, Rate, RunLine, Strength } from '../api'
import { count, how, KIND, millions, percent, signed, STATUS, time } from '../text'

export const modelPath = (sha: string) => `/models/${sha.slice(0, 16)}`
export const runPath = (id: string) => `/runs/${id}`
export const experimentPath = (id: string) => `/experiments/${encodeURIComponent(id)}`

/** A win rate as a dot with its error bar on a 0-100 scale that is cut at `from`. Colour says only: in the leading group or not. */
export function RateBar({ value, leading = false, opponent, from = 0.4 }: { value: Rate | null; leading?: boolean; opponent: string; from?: number }) {
  if (!value) return <span className="rate none">没测过</span>
  const at = (x: number) => `${Math.min(100, Math.max(0, (100 * (x - from)) / (1 - from)))}%`
  const error = value.error ?? 0
  const label = `对 ${opponent} ${percent(value.rate)}%${value.error === null ? '' : ` ±${percent(error)}`}，${count(value.games)} 局不同的棋`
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
  value ? <span className="figure">{percent(value.rate)}%{value.error !== null && <small> ±{percent(value.error)}</small>}</span> : <span className="muted">没测过</span>

const VERDICT = { better: ['▲', '变强'], worse: ['▼', '变弱'], unclear: ['≈', '分不出'] } as const

export function Verdict({ d }: { d: Difference }) {
  const [mark, word] = VERDICT[d.verdict]
  const title = `${how(d)}，对 ${d.opponent}：相差 ${signed(d.difference)} ±${percent(d.error)} 个百分点，${d.paired ? `在 ${d.openings} 个相同开局上逐一比较` : '开局不同，合并两边误差'}`
  return <span className={`verdict ${d.verdict}`} title={title}><b aria-hidden="true">{mark}</b> {word} {signed(d.difference)}</span>
}

/** One way of playing with what it changed: directly the D2 comparison says most, with search D3. */
export function StrengthLine({ strength: s, change }: { strength: Strength; change: Change | null }) {
  const same = (change?.differences ?? []).filter(d => !Object.keys(s.settings).length && d.search === s.search && d.simulations === s.simulations)
  const d = same.find(x => x.opponent === (s.search ? 'D3' : 'D2')) ?? same[0]
  return <span>{how(s)}：D2 <RateText value={s.d2} />，D3 <RateText value={s.d3} />{d && <> <Verdict d={d} /></>}</span>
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
      <small>{[model.sha256.slice(0, 4), model.parameters && `${millions(model.parameters)}参数`].filter(Boolean).join(' · ')}{note}</small>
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

/** Reload the page's data every few seconds while something on it is still running. */
export function useLive(active: boolean, seconds = 10) {
  const { revalidate } = useRevalidator()
  useEffect(() => {
    if (!active) return
    const timer = setInterval(() => { if (document.visibilityState === 'visible') void revalidate() }, seconds * 1000)
    return () => clearInterval(timer)
  }, [active, seconds, revalidate])
}
