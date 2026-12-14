import { useMemo } from 'react'
import { Link, useLoaderData, useSearchParams, type LoaderFunctionArgs } from 'react-router-dom'
import { curvesOf, get, type RunDetail, type RunLine, type Series } from '../api'
import { ACTIVE, count, duration, KIND, metricName, PURPOSE, time } from '../text'
import { changes, flatten } from '../ui/config'
import { Curves } from '../ui/Curves'
import { CostDetail, CostShort, DataDetail, DataShort, MethodDetail, MethodShort, ModelDetail, ModelShort, Questions, ResultDetail, ResultShort, Running, StatusShort } from '../ui/origins'
import { experimentPath, Page, RateText, runPath, RunStatus, useLive } from '../ui/parts'

export async function loader({ params, request: { signal, url } }: LoaderFunctionArgs) {
  const id = params['*']!, run = await get<RunDetail>(`runs/${id}`, signal)
  const [curves, same] = await Promise.all([run.curves.length ? curvesOf([id], signal) : {} as Record<string, Series[]>,
    run.experiment ? get<RunLine[]>(`runs?experiment=${encodeURIComponent(run.experiment.id)}&kind=${run.kind}`, signal) : []])
  // Compared with the run of the same kind just before it, unless the address names another one.
  const against = new URL(url).searchParams.get('against') ?? same[same.findIndex(r => r.id === id) + 1]?.id
  return { run, curves: curves[id] ?? [], same, other: against ? await get<RunDetail>(`runs/${against}`, signal) : null }
}

const FIRST = ['kl', 'loss', 'cross_entropy', 'top1', 'top1_agreement', 'mse', 'vmse', 'win_rate', 'sym_top1_agreement']

export function Component() {
  const { run, curves, same, other } = useLoaderData() as Awaited<ReturnType<typeof loader>>
  const [params, setParams] = useSearchParams()
  useLive(ACTIVE.has(run.status), 5)
  const metrics = useMemo(() => {
    const rank = (m: string) => (FIRST.includes(m) ? FIRST.indexOf(m) : m.startsWith('totals.') ? 200 : 100)
    return [...new Set(curves.map(c => c.metric))].sort((a, b) => rank(a) - rank(b))
  }, [curves])
  const all = params.has('all'), config = useMemo(() => flatten(run.config), [run]), different = useMemo(() => changes(flatten(other?.config ?? null), config), [other, config])
  const set = (key: string, value: string | null) => setParams(p => { if (value === null) p.delete(key); else p.set(key, value); return p }, { replace: true })
  const active = ACTIVE.has(run.status) ? [run] : [], known = run.training ? [{ run, training: run.training }] : [], how = known.map(k => k.training), strengths = run.models.flatMap(m => m.strengths)
  // What the first loss did, for the line on top.
  const main = curves.find(c => c.metric === metrics[0] && c.points.length > 1), short = (v: number) => String(Number(v.toPrecision(3)))
  const trend = main && ['kl', 'loss', 'cross_entropy'].includes(main.metric) ? `${metricName(main.metric)}从 ${short(main.points[0][1])} 到 ${short(main.points.at(-1)![1])}` : ''
  const charts = metrics.length > 0 ? <><div className="grid">{(all ? metrics : metrics.slice(0, 4)).map(m =>
    <Curves key={m} metric={m} lines={curves.filter(c => c.metric === m).map(c => ({ name: c.part, axis: c.axis, points: c.points as [number, number][] }))} />)}</div>
    {metrics.length > 4 && <button onClick={() => set('all', all ? null : '1')}>{all ? '只看主要指标' : `显示全部 ${metrics.length} 个指标`}</button>}</> : <p className="muted">这次训练没有记录曲线。</p>
  return (
    <Page title={run.name}>
      <p className="line"><RunStatus run={run} /><span className="muted">{[KIND[run.kind], time(run.created), duration(run.started, run.finished)].filter(Boolean).join(' · ')}</span>
        {run.experiment && <Link to={experimentPath(run.experiment.id)}>{run.experiment.name}</Link>}</p>
      {run.error && <p className="error">原因：{run.error}</p>}
      {run.question && <p>{run.question}</p>}

      {run.evaluation && <><h2>成绩</h2><p className="muted">{PURPOSE[run.evaluation.purpose ?? '']}（{run.evaluation.book}）</p>
        <table><thead><tr><th>选手</th><th>对手</th><th>胜率</th><th>局数</th></tr></thead>
          <tbody>{run.evaluation.results.map((r, i) => <tr key={i}><td>{r.player}</td><td>{r.opponent}</td><td><RateText value={r.result} /></td><td className="figure">{count(r.result.games)}</td></tr>)}</tbody></table></>}

      {run.kind === 'training' && <Questions first={ACTIVE.has(run.status) ? 'status' : null} items={[
        { id: 'data', title: '数据从哪里来', short: <DataShort trainings={how} />, detail: <DataDetail trainings={how} /> },
        { id: 'model', title: '模型是什么', short: <ModelShort networks={run.networks} trainings={how} strengths={strengths} />, detail: <ModelDetail networks={run.networks} trainings={how} strengths={strengths} /> },
        { id: 'method', title: '怎样训练', short: <MethodShort trainings={how} />, detail: <MethodDetail trainings={known} /> },
        { id: 'progress', title: '训练表现', short: <><CostShort trainings={how} />{trend && `；${trend}`}</>, detail: <><CostDetail trainings={known} /><h3>曲线</h3>{charts}</> },
        { id: 'results', title: '实验结果', short: <ResultShort models={run.models} tests={run.tests} />, detail: <ResultDetail models={run.models} tests={run.tests} /> },
        { id: 'status', title: '运行状态', short: <StatusShort runs={active} all={[run]} />, detail: <Running runs={active} /> },
      ]} />}
      {run.kind !== 'training' && <>{active.length > 0 && <><h2>运行状态</h2><Running runs={active} /></>}{metrics.length > 0 && <><h2>曲线</h2>{charts}</>}</>}

      {config.size > 0 && <><h2>配置</h2>
        {same.length > 1 && <div className="bar"><label>和哪次相比 <select value={other?.id ?? ''} onChange={e => set('against', e.target.value)}>
          {!other && <option value="">没有更早的一次</option>}{same.filter(r => r.id !== run.id).map(r => <option key={r.id} value={r.id}>{r.name}（{time(r.created)}）</option>)}</select></label>
          {other && <Link to={runPath(other.id)}>打开它</Link>}</div>}
        {other && (different.length ? <table><thead><tr><th>改动的参数</th><th>之前</th><th>这次</th></tr></thead>
          <tbody>{different.map(d => <tr key={d.key}><td className="code">{d.key}</td><td className="code">{d.before ?? '没有'}</td><td className="code">{d.after ?? '没有'}</td></tr>)}</tbody></table> : <p>两次的配置完全一样。</p>)}
        <details><summary>完整配置（{config.size} 项）</summary><table><tbody>{[...config].map(([k, v]) => <tr key={k}><td className="code">{k}</td><td className="code">{v}</td></tr>)}</tbody></table></details></>}
      <dl><dt>编号</dt><dd className="code">{run.id}</dd>{run.source_commit && <><dt>代码版本</dt><dd className="code">{run.source_commit.slice(0, 12)}</dd></>}{run.path && <><dt>目录</dt><dd className="code">{run.path}</dd></>}</dl>
    </Page>
  )
}
