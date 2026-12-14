import { useEffect, useMemo, useState } from 'react'
import { useLoaderData, useRevalidator, useSearchParams, type LoaderFunctionArgs } from 'react-router-dom'
import { ApiError, curvesOf, get, patch, type ExperimentDetail, type ExperimentEdit, type RunLine, type Series } from '../api'
import { ACTIVE, KIND, metricTitle } from '../text'
import { Curves } from '../ui/Curves'
import { CostDetail, CostShort, DataDetail, DataShort, MethodDetail, MethodShort, ModelDetail, ModelShort, ProgressLine, Questions, ResultDetail, ResultShort, Running, StatusShort } from '../ui/origins'
import { Page, RunRow, useLive } from '../ui/parts'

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
          {metrics.map(([m, v]) => <option key={m} value={m}>{metricTitle(m)}{v.runs.size < chosen.length ? `（${v.runs.size} 次有）` : ''}</option>)}</select></label>}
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
  const everything: RunLine[] = [...e.training, ...e.other], active = everything.filter(r => ACTIVE.has(r.status))
  // A run that was stopped before it did anything explains nothing about the experiment.
  const told = e.training.filter(r => r.training && (r.models.length > 0 || r.status === 'succeeded' || ACTIVE.has(r.status))), known = (told.length ? told : e.training.filter(r => r.training)).map(r => ({ run: r, training: r.training! }))
  const how = known.map(k => k.training), models = [...new Map(e.training.flatMap(r => r.models).map(m => [m.sha256, m])).values()], strengths = models.flatMap(m => m.strengths)
  return (
    <Page title={e.title}>
      <Note experiment={e} field="question" label="问题" empty="还没写这个实验想回答什么" />
      <Note experiment={e} field="conclusion" label="结论" empty="还没有结论" />
      <Questions first={active.length ? 'status' : null} items={[
        { id: 'data', title: '数据从哪里来', short: <DataShort trainings={how} />, detail: <DataDetail trainings={how} /> },
        { id: 'model', title: '模型是什么', short: <ModelShort networks={e.networks} trainings={how} strengths={strengths} />, detail: <ModelDetail networks={e.networks} trainings={how} strengths={strengths} /> },
        { id: 'method', title: '怎样训练', short: <MethodShort trainings={how} />, detail: <MethodDetail trainings={known} /> },
        { id: 'progress', title: '训练表现', short: <CostShort trainings={how} />, detail: <><CostDetail trainings={known} /><h3>曲线</h3><Compare experiment={e} />
          <ul className="runs">{e.training.map(r => (
            <RunRow key={r.id} run={r} lead={<input type="checkbox" aria-label={`${r.name} 的曲线`} checked={chosen.includes(r.id)} onChange={() => toggle(r.id)} />}>
              {r.progress && <ProgressLine p={r.progress} />}
              {r.question && <details><summary>{r.question.slice(0, 90)}{r.question.length > 90 && '…'}</summary><p>{r.question}</p></details>}
            </RunRow>))}</ul></> },
        { id: 'results', title: '实验结果', short: <ResultShort models={models} tests={e.tests} />, detail: <ResultDetail models={models} tests={e.tests} /> },
        { id: 'status', title: '运行状态', short: <StatusShort runs={active} all={everything} />, detail: <><Running runs={active} />
          {e.other.length > 0 && <details open={!e.training.length}><summary>评测和诊断 {e.other.length} 次</summary><ul className="runs">{e.other.map(r => <RunRow key={r.id} run={r} />)}</ul></details>}</> },
      ]} />
      {!everything.length && <p>这个实验还没有任何{Object.values(KIND).join('、')}。</p>}
    </Page>
  )
}
