import { useMemo } from 'react'
import { Link, useLoaderData, useSearchParams, type LoaderFunctionArgs } from 'react-router-dom'
import { curvesOf, get, type RunDetail, type RunLine, type Series } from '../api'
import { t } from '../lang'
import { ACTIVE, duration, KIND, metricName, PURPOSE, time } from '../text'
import { changes, flatten } from '../ui/config'
import { Curves } from '../ui/Curves'
import { CostDetail, costTile, DataDetail, dataTile, MethodDetail, methodTile, ModelDetail, modelTile, ResultDetail, resultTile, Running, statusTile } from '../ui/origins'
import { Output, RunActions } from '../ui/RunActions'
import { Counts, experimentPath, Page, RateText, runPath, RunStatus, Sections, useLive } from '../ui/parts'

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
  const trend = main && ['kl', 'loss', 'cross_entropy'].includes(main.metric) ? `${metricName(main.metric)} ${short(main.points[0][1])} → ${short(main.points.at(-1)![1])}` : ''
  const parts = [...new Set(curves.map(c => c.part))] // a part has one colour in all charts
  const charts = metrics.length > 0 ? <><div className="grid">{(all ? metrics : metrics.slice(0, 4)).map(m =>
    <Curves key={m} metric={m} lines={curves.filter(c => c.metric === m).map(c => ({ name: c.part, axis: c.axis, points: c.points as [number, number][], colour: parts.indexOf(c.part) % 8 + 1 }))} />)}</div>
    {metrics.length > 4 && <button className="more" onClick={() => set('all', all ? null : '1')}>{all ? t('仅显示主要指标', 'Show main metrics only') : t(`展开全部 ${metrics.length} 项指标`, `Show all ${metrics.length} metrics`)}</button>}</> : <p className="muted">{t('无曲线记录。', 'No recorded curves.')}</p>
  const settings = config.size > 0 && <>
    <h3>{t('配置对照', 'Configuration compared')}<small>{t('仅列出与对照运行不同的参数', 'Only the settings that differ from the other run')}</small></h3>
    {same.length > 1 && <div className="bar"><label>{t('对照运行', 'Compared with')} <select value={other?.id ?? ''} onChange={e => set('against', e.target.value)}>
      {!other && <option value="">{t('无更早的运行', 'no earlier run')}</option>}{same.filter(r => r.id !== run.id).map(r => <option key={r.id} value={r.id}>{t(`${r.name}（${time(r.created)}）`, `${r.name} (${time(r.created)})`)}</option>)}</select></label>
      {other && <Link to={runPath(other.id)}>{t('查看对照运行', 'Open the other run')}</Link>}</div>}
    {other && (different.length ? <table className="changes"><thead><tr><th>{t('参数', 'Setting')}</th><th>{t('对照运行', 'Other run')}</th><th>{t('当前运行', 'This run')}</th></tr></thead>
      <tbody>{different.map(d => <tr key={d.key}><td className="code">{d.key}</td><td className="code">{d.before ?? '—'}</td><td className="code">{d.after ?? '—'}</td></tr>)}</tbody></table> : <p>{t('配置完全一致。', 'The configurations are identical.')}</p>)}
    <details><summary>{t(`完整配置（${config.size} 项）`, `Full configuration (${config.size} settings)`)}</summary><table><tbody>{[...config].map(([k, v]) => <tr key={k}><td className="code">{k}</td><td className="code">{v}</td></tr>)}</tbody></table></details></>
  const record = <dl className="facts"><div><dt>{t('运行 ID', 'Run ID')}</dt><dd className="code">{run.id}</dd></div>{run.source_commit && <div><dt>{t('代码版本', 'Code version')}</dt><dd className="code">{run.source_commit.slice(0, 12)}</dd></div>}{run.path && <div><dt>{t('存储路径', 'Stored at')}</dt><dd className="code">{run.path}</dd></div>}</dl>
  return (
    <Page title={run.name}>
      <p className="line"><RunStatus run={run} /><span className="muted">{[KIND[run.kind], time(run.created), duration(run.started, run.finished)].filter(Boolean).join(' · ')}</span>
        {run.experiment && <Link to={experimentPath(run.experiment.id)}>{run.experiment.name}</Link>}</p>
      <RunActions run={run} />
      {run.error && <p className="error">{t('错误信息：', 'Error: ')}{run.error}</p>}
      {run.question && <p className="about">{run.question}</p>}
      <Output run={run} />

      {run.kind === 'training' && <Sections first={ACTIVE.has(run.status) ? 'status' : null} items={[
        { id: 'data', title: t('数据来源', 'Data'), ...dataTile(how), detail: <DataDetail trainings={how} /> },
        { id: 'model', title: t('模型架构', 'Architecture'), ...modelTile(run.networks, how, strengths), detail: <ModelDetail networks={run.networks} trainings={how} strengths={strengths} /> },
        { id: 'method', title: t('训练方法', 'Training method'), ...methodTile(how), detail: <><MethodDetail trainings={known} />{settings}</> },
        { id: 'progress', title: t('训练指标', 'Training metrics'), ...costTile(how, trend), detail: <><h3>{t('耗时与吞吐量', 'Time and throughput')}</h3><CostDetail trainings={known} /><h3>{t('训练曲线', 'Training curves')}</h3>{charts}</> },
        { id: 'results', title: t('评测结果', 'Evaluation results'), ...resultTile(run.models, run.tests), detail: <ResultDetail models={run.models} tests={run.tests} /> },
        { id: 'status', title: t('运行状态', 'Run status'), ...statusTile(active, [run]), detail: <><Running runs={active} />{record}</> },
      ]} />}
      {run.kind !== 'training' && <Sections items={[
        ...(active.length ? [{ id: 'status', title: t('运行状态', 'Run status'), detail: <Running runs={active} /> }] : []),
        ...(run.evaluation ? [{ id: 'results', title: t('评测结果', 'Evaluation results'), detail: <><p className="muted">{t(`${PURPOSE[run.evaluation.purpose ?? ''] ?? ''}（${run.evaluation.book}）`, `${PURPOSE[run.evaluation.purpose ?? ''] ?? ''} (${run.evaluation.book})`)} · <Link to={`/games?evaluation=${encodeURIComponent(run.evaluation.id)}`}>{t('查看对局与复盘', 'Games and reviews')}</Link></p>
          <table><thead><tr><th>{t('模型', 'Model')}</th><th>{t('对手', 'Opponent')}</th><th>{t('胜率', 'Win rate')}</th><th>{t('对局数', 'Games')}</th></tr></thead>
            <tbody>{run.evaluation.results.map((r, i) => <tr key={i}><td>{r.player}</td><td>{r.opponent}</td><td><RateText value={r.result} /></td><td className="figure"><Counts r={r.result} /></td></tr>)}</tbody></table></> }] : []),
        ...(metrics.length ? [{ id: 'progress', title: t('指标曲线', 'Metric curves'), detail: charts }] : []),
        { id: 'record', title: t('运行记录', 'Run record'), detail: <>{settings}{record}</> },
      ]} />}
    </Page>
  )
}
