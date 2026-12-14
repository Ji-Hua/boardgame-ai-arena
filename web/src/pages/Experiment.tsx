import { useEffect, useMemo, useState } from 'react'
import { Link, useLoaderData, useRevalidator, useSearchParams, type LoaderFunctionArgs } from 'react-router-dom'
import { ApiError, curvesOf, get, patch, type ExperimentDetail, type ExperimentEdit, type Series } from '../api'
import { how, KIND } from '../text'
import { Curves } from '../ui/Curves'
import { headline, modelPath, Page, RateText, RunRow, useLive, Verdict } from '../ui/parts'

export const loader = ({ params, request: { signal } }: LoaderFunctionArgs) => get<ExperimentDetail>(`experiments/${encodeURIComponent(params.id!)}`, signal)
export const shouldRevalidate = ({ currentUrl, nextUrl, defaultShouldRevalidate }: { currentUrl: URL; nextUrl: URL; defaultShouldRevalidate: boolean }) =>
  currentUrl.pathname === nextUrl.pathname && currentUrl.search !== nextUrl.search ? false : defaultShouldRevalidate

/** A text that can be changed in place: the question before an experiment, the conclusion after it. */
function Note({ experiment, field, label, empty }: { experiment: ExperimentDetail; field: 'question' | 'conclusion'; label: string; empty: string }) {
  const [draft, setDraft] = useState<string | null>(null), [problem, setProblem] = useState('')
  const { revalidate } = useRevalidator()
  const save = async () => {
    try {
      await patch<ExperimentDetail>(`experiments/${encodeURIComponent(experiment.id)}`, { [field]: draft!.trim() } satisfies ExperimentEdit)
      await revalidate(); setDraft(null); setProblem('')
    } catch (e) { setProblem(`没有保存：${e instanceof ApiError ? e.message : '连不上服务'}。内容还在，可以再试。`) }
  }
  if (draft === null) return <p className="note"><b>{label}</b> {experiment[field] ?? <span className="muted">{empty}</span>} <button onClick={() => setDraft(experiment[field] ?? '')}>{experiment[field] ? '修改' : '填写'}</button></p>
  return (
    <form className="note" onSubmit={e => { e.preventDefault(); void save() }}>
      <label><b>{label}</b><textarea autoFocus rows={3} value={draft} onChange={e => setDraft(e.target.value)} /></label>
      <div className="bar"><button type="submit">保存</button><button type="button" onClick={() => { setDraft(null); setProblem('') }}>取消</button></div>
      {problem && <p className="error" role="alert">{problem}</p>}
    </form>
  )
}

/** The curves of the chosen runs on one chart per metric; the choice is part of the address. */
function Compare({ experiment }: { experiment: ExperimentDetail }) {
  const [params, setParams] = useSearchParams()
  const chosen = params.getAll('run'), key = chosen.join('\n')
  const [found, setFound] = useState<Record<string, Series[]>>({}), [problem, setProblem] = useState('')
  useEffect(() => {
    if (!chosen.length) return setFound({})
    const stop = new AbortController()
    curvesOf(chosen, stop.signal).then(f => { setFound(f); setProblem('') }, e => { if (!stop.signal.aborted) setProblem(e.message) })
    return () => stop.abort()
  }, [key])
  const metrics = useMemo(() => {
    const by = new Map<string, { runs: Set<string>; lines: { name: string; axis: string; points: [number, number][] }[] }>()
    for (const [run, series] of Object.entries(found)) for (const s of series) {
      const name = experiment.training.find(r => r.id === run)?.name ?? run, entry = by.get(s.metric) ?? { runs: new Set(), lines: [] }
      entry.runs.add(run); entry.lines.push({ name: s.part ? `${name} · ${s.part}` : name, axis: s.axis, points: s.points as [number, number][] }); by.set(s.metric, entry)
    }
    return [...by].sort((a, b) => b[1].runs.size - a[1].runs.size)
  }, [found])
  const metric = metrics.find(([m]) => m === params.get('metric')) ?? metrics.find(([m]) => ['kl', 'loss', 'cross_entropy'].includes(m)) ?? metrics[0]
  if (!chosen.length) return <p className="muted">在下面勾选几次训练，就能把它们的曲线画在一起。</p>
  return (
    <section className="compare">
      <div className="bar"><span>已选 {chosen.length} 次训练</span>
        {metrics.length > 0 && <label>指标 <select value={metric?.[0]} onChange={e => setParams(p => { p.set('metric', e.target.value); return p }, { replace: true })}>
          {metrics.map(([m, v]) => <option key={m} value={m}>{m}{v.runs.size < chosen.length ? `（${v.runs.size} 次有）` : ''}</option>)}</select></label>}
        <button onClick={() => setParams(p => { p.delete('run'); p.delete('metric'); return p }, { replace: true })}>清除选择</button></div>
      {problem ? <p className="error">没能读取曲线：{problem}</p> : metric ? <Curves metric={metric[0]} lines={metric[1].lines} /> : <p className="muted">这些训练没有记录曲线。</p>}
    </section>
  )
}

export function Component() {
  const e = useLoaderData() as ExperimentDetail
  const [params, setParams] = useSearchParams(), chosen = params.getAll('run')
  useLive(e.active > 0)
  const toggle = (id: string) => setParams(p => { const next = chosen.includes(id) ? chosen.filter(r => r !== id) : [...chosen, id].slice(-12); p.delete('run'); next.forEach(r => p.append('run', r)); return p }, { replace: true })
  return (
    <Page title={e.title}>
      <Note experiment={e} field="question" label="问题" empty="还没写这个实验想回答什么" />
      <Note experiment={e} field="conclusion" label="结论" empty="还没有结论" />
      {e.best && <p>不搜索最好的是 <Link to={modelPath(e.best.model.sha256)}>{e.best.model.name}</Link>，对 D2 <RateText value={e.best.d2} />。
        {e.baseline ? <>下面都和 <Link to={modelPath(e.baseline.id)}>{e.baseline.name}</Link> 相比。</> : '下面每个模型都和它开始训练时的那个模型相比。'}</p>}
      <h2>训练 {e.training.length}</h2>
      <Compare experiment={e} />
      <ul className="runs">{e.training.map(r => (
        <RunRow key={r.id} run={r}>
          <label className="pick"><input type="checkbox" checked={chosen.includes(r.id)} onChange={() => toggle(r.id)} /> 看曲线</label>
          {r.question && <details><summary>{r.question.slice(0, 90)}{r.question.length > 90 && '…'}</summary><p>{r.question}</p></details>}
          {r.models.filter(m => m.strengths.length > 0).map(m => (
            <div key={m.sha256} className="result"><Link to={modelPath(m.sha256)}>{m.name}</Link>
              {m.strengths.filter(s => !Object.keys(s.settings).length && (!s.search || s === m.strengths.filter(x => x.search === 'puct' && !Object.keys(x.settings).length).at(-1))).map(s =>
                <span key={s.player}>{how(s)}：D2 <RateText value={s.d2} />，D3 <RateText value={s.d3} /></span>)}
              {headline(m.change).map(d => <Verdict key={`${d.search}${d.opponent}`} d={d} />)}</div>))}
          {r.models.some(m => !m.strengths.length) && <p className="muted">另有 {r.models.filter(m => !m.strengths.length).length} 个模型没有评测：{r.models.filter(m => !m.strengths.length).map((m, i) => <span key={m.sha256}>{i > 0 && '、'}<Link to={modelPath(m.sha256)}>{m.name}</Link></span>)}</p>}
        </RunRow>))}</ul>
      {e.other.length > 0 && <><h2>评测和诊断 {e.other.length}</h2><ul className="runs">{e.other.map(r => <RunRow key={r.id} run={r} />)}</ul></>}
      {!e.training.length && !e.other.length && <p>这个实验还没有任何{Object.values(KIND).join('、')}。</p>}
    </Page>
  )
}
