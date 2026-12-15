import { useEffect, useMemo, useState } from 'react'
import { Link, useLoaderData, useRevalidator, useSearchParams, type LoaderFunctionArgs } from 'react-router-dom'
import { ApiError, type Branch, curvesOf, get, patch, type ExperimentDetail, type ExperimentEdit, type RunLine, type Series, type Tree } from '../api'
import { lang, t } from '../lang'
import { ACTIVE, KIND } from '../text'
import { branchesOf, Conclusions, RouteTags, RULE, SeedNote, VerdictCounts } from '../ui/branches'
import { Curves, type Line } from '../ui/Curves'
import { CostDetail, costTile, DataDetail, dataTile, MethodDetail, methodTile, ModelDetail, modelTile, ProgressLine, ResultDetail, resultTile, Running, statusTile } from '../ui/origins'
import { Page, RunRow, Sections, useLive } from '../ui/parts'
import { LocalTree } from '../ui/Tree'

export const loader = ({ params, request: { signal } }: LoaderFunctionArgs) =>
  Promise.all([get<ExperimentDetail>(`experiments/${encodeURIComponent(params.id!)}`, signal), get<Tree>('tree', signal)]).then(([experiment, tree]) => ({ experiment, tree }))
export const shouldRevalidate = ({ currentUrl, nextUrl, defaultShouldRevalidate }: { currentUrl: URL; nextUrl: URL; defaultShouldRevalidate: boolean }) =>
  currentUrl.pathname === nextUrl.pathname && currentUrl.search !== nextUrl.search ? false : defaultShouldRevalidate

/** A text that can be changed in place: the question before an experiment, the conclusion after it. It is kept in Chinese and in
 *  English, and both are edited together, whatever the language of the page. */
function Note({ experiment, field, label, empty }: { experiment: ExperimentDetail; field: 'question' | 'conclusion'; label: string; empty: string }) {
  const [draft, setDraft] = useState<{ zh: string; en: string } | null>(null), [problem, setProblem] = useState('')
  const { revalidate } = useRevalidator()
  const save = async () => {
    try {
      await patch<ExperimentDetail>(`experiments/${encodeURIComponent(experiment.id)}`, { [field]: draft!.zh.trim(), [`${field}_en`]: draft!.en.trim() } satisfies ExperimentEdit)
      await revalidate(); setDraft(null); setProblem('')
    } catch (e) { setProblem(t(`保存失败：${e instanceof ApiError ? e.message : '服务不可达'}。内容已保留，请重试。`, `Saving failed: ${e instanceof ApiError ? e.message : 'the service cannot be reached'}. Your text is kept; please try again.`)) }
  }
  const open = () => setDraft({ zh: experiment.texts[field] ?? '', en: experiment.texts[`${field}_en`] ?? '' })
  if (draft === null) return <p className="note"><b>{label}</b> {experiment[field] ?? <span className="muted">{empty}</span>} <button onClick={open}>{experiment[field] ? t('编辑', 'Edit') : t('添加', 'Add')}</button></p>
  const fields = [['zh', '中文', 'zh-CN'], ['en', 'English', 'en']] as const
  return (
    <form className="note" onSubmit={e => { e.preventDefault(); void save() }}>
      <b>{label}</b>
      {fields.map(([key, name, code]) => <label key={key}>{name}<textarea autoFocus={key === lang} rows={3} lang={code} value={draft[key]} onChange={e => setDraft({ ...draft, [key]: e.target.value })} /></label>)}
      <div className="bar"><button type="submit">{t('保存', 'Save')}</button><button type="button" onClick={() => { setDraft(null); setProblem('') }}>{t('取消', 'Cancel')}</button></div>
      {problem && <p className="error" role="alert">{problem}</p>}
    </form>
  )
}

const PLACES = 8
/** The curves of some runs on one chart per metric. The choice is part of the address; without one, the latest three that have finished are shown.
    Every run keeps its place, and with it its colour, until it is taken out: an empty place stays empty until another run takes it. */
function Compare({ experiment, usual }: { experiment: ExperimentDetail; usual: string[] }) {
  const [params, setParams] = useSearchParams()
  const places = (params.has('run') ? params.getAll('run') : usual).slice(0, PLACES), chosen = places.filter(Boolean), key = chosen.join('\n'), full = chosen.length === PLACES
  const choose = (next: string[]) => setParams(p => { p.delete('run'); while (next.length > 1 && !next.at(-1)) next.pop(); (next.length ? next : ['']).forEach(r => p.append('run', r)); return p }, { replace: true })
  const toggle = (run: string) => { const at = places.indexOf(run), free = places.indexOf(''); choose(at >= 0 ? places.map((r, i) => (i === at ? '' : r)) : free >= 0 ? places.map((r, i) => (i === free ? run : r)) : [...places, run]) }
  const [found, setFound] = useState<Record<string, Series[]>>({}), [problem, setProblem] = useState('')
  useEffect(() => {
    if (!chosen.length) return setFound({})
    const stop = new AbortController()
    curvesOf(chosen, stop.signal).then(f => { setFound(f); setProblem('') }, e => { if (!stop.signal.aborted) setProblem(e.message) })
    return () => stop.abort()
  }, [key])
  // Several runs: the colour is the run, the dash its part. One run: the colour is the part. A chart never mixes two kinds of axes.
  const charts = useMemo(() => {
    const by = new Map<string, { metric: string; lines: Line[] }>()
    places.forEach((run, place) => {
      const series = found[run] ?? [], parts = [...new Set(series.map(s => s.part))], title = experiment.training.find(r => r.id === run)?.name ?? run
      for (const s of series) {
        const key = `${s.metric}|${s.axis}`, part = parts.indexOf(s.part), alone = chosen.length === 1 && parts.length > 1
        by.set(key, { metric: s.metric, lines: [...(by.get(key)?.lines ?? []), { name: s.part ? `${title} · ${s.part}` : title, axis: s.axis, points: s.points as [number, number][], colour: (alone ? part : place) + 1, dash: alone ? 0 : part % 4 }] })
      }
    })
    const rank = (m: string) => { const i = ['loss', 'cross_entropy', 'kl', 'top1', 'vmse', 'mse', 'win_rate'].indexOf(m); return i < 0 ? 99 : i }
    return [...by].sort(([, a], [, b]) => b.lines.length - a.lines.length || rank(a.metric) - rank(b.metric))
  }, [found])
  const [all, setAll] = useState(false)
  return (
    <section className="compare">
      <div className="bar picks">{experiment.training.map(r => { const place = places.indexOf(r.id); return <label key={r.id} className={place >= 0 ? 'on' : ''}><input type="checkbox" checked={place >= 0} disabled={place < 0 && full} onChange={() => toggle(r.id)} />{place >= 0 && <i className={`s${place + 1}`} />}{r.name}</label> })}
        {chosen.length > 0 && <button onClick={() => choose([])}>{t('清除选择', 'Clear selection')}</button>}{full && <span className="muted">{t(`最多同时选择 ${PLACES} 次训练`, `At most ${PLACES} trainings at a time`)}</span>}</div>
      {chosen.length > 1 && <p className="caution">{t('不同训练的验证集不一定相同，验证指标不宜跨训练直接比较；模型强度以同一协议的对弈评测为准。', 'Different trainings do not necessarily use the same validation set, so validation metrics should not be compared directly across trainings; model strength is judged by evaluation games under the same protocol.')}</p>}
      {problem ? <p className="error">{t('曲线读取失败：', 'Could not load the curves: ')}{problem}</p> : charts.length ? <div className="grid">{(all ? charts : charts.slice(0, 4)).map(([key, c]) => <Curves key={key} metric={c.metric} lines={c.lines} named />)}</div>
        : <p className="muted">{chosen.length ? t('所选训练无曲线记录。', 'The selected trainings have no recorded curves.') : t('请选择训练以绘制对比曲线。', 'Select trainings to plot their curves side by side.')}</p>}
      {charts.length > 4 && <button className="more" onClick={() => setAll(!all)}>{all ? t('仅显示主要指标', 'Show main metrics only') : t(`展开全部 ${charts.length} 项指标`, `Show all ${charts.length} metrics`)}</button>}
    </section>
  )
}

/** The first few of a list of runs, and a button for the rest. */
function Runs({ title, runs }: { title: string; runs: RunLine[] }) {
  const [all, setAll] = useState(false), long = runs.length > 8
  if (!runs.length) return null
  return <><h3>{title}<small>{t(`${runs.length} 次`, `${runs.length} runs`)}</small></h3>
    <ul className="runs">{(all || !long ? runs : runs.slice(0, 6)).map(r => <RunRow key={r.id} run={r}>
      {r.progress && ACTIVE.has(r.status) && <ProgressLine p={r.progress} />}
      {r.question && <details><summary>{r.question.slice(0, 120)}{r.question.length > 120 && '…'}</summary><p>{r.question}</p></details>}</RunRow>)}</ul>
    {long && <button className="more" onClick={() => setAll(!all)}>{all ? t('收起', 'Show fewer') : t(`展开全部 ${runs.length} 项`, `Show all ${runs.length}`)}</button>}</>
}

/** Where the experiment stands in the model tree, and what came of each of its branches. */
function Family({ tree, experiment, branches, branch, onBranch }: { tree: Tree; experiment: string; branches: Branch[]; branch: string | null; onBranch(id: string | null): void }) {
  const choose = (id: string) => { onBranch(branch === id ? null : id); document.getElementById(`branch-${id}`)?.scrollIntoView?.({ block: 'nearest', behavior: 'smooth' }) }
  return (
    <section className="panel family"><h2>{t('谱系与树枝结论', 'Lineage and branch conclusions')}<small><Link to={`/models?view=tree&experiment=${encodeURIComponent(experiment)}`}>{t('在完整进化树中高亮', 'Highlight in the full model tree')}</Link></small></h2>
      <LocalTree tree={tree} experiment={experiment} branches={branches} chosen={branch} onBranch={choose} />
      <p className="muted">{t('高亮部分为本实验的模型，半透明部分为其上游与下游模型。', 'Highlighted: the models of this experiment; translucent: the models upstream and downstream of them. ')}{RULE}</p><SeedNote tree={tree} />
      <Conclusions tree={tree} branches={branches} chosen={branch} />
    </section>
  )
}

export function Component() {
  const { experiment: e, tree } = useLoaderData() as Awaited<ReturnType<typeof loader>>, branches = useMemo(() => branchesOf(tree, e.id), [tree, e.id]), [branch, setBranch] = useState<string | null>(null)
  useLive(e.active > 0)
  const everything: RunLine[] = [...e.training, ...e.other], active = everything.filter(r => ACTIVE.has(r.status))
  // A run that was stopped before it did anything explains nothing about the experiment.
  const told = e.training.filter(r => r.training && (r.models.length > 0 || r.status === 'succeeded' || ACTIVE.has(r.status))), known = (told.length ? told : e.training.filter(r => r.training)).map(r => ({ run: r, training: r.training! }))
  const how = known.map(k => k.training), models = [...new Map(e.training.flatMap(r => r.models).map(m => [m.sha256, m])).values()], strengths = models.flatMap(m => m.strengths)
  return (
    <Page title={e.title} aside={<span className="code muted">{e.id}</span>}>
      <div className="line"><RouteTags tree={tree} branches={branches} /><VerdictCounts branches={branches} /></div>
      <Note experiment={e} field="question" label={t('研究问题', 'Research question')} empty={t('未填写', 'not filled in')} />
      <Note experiment={e} field="conclusion" label={t('结论', 'Conclusion')} empty={t('未填写', 'not filled in')} />
      {branches.length > 0 && <Family tree={tree} experiment={e.id} branches={branches} branch={branch} onBranch={setBranch} />}
      {everything.length > 0 && <Sections first={active.length ? 'status' : null} items={[
        { id: 'data', title: t('数据来源', 'Data'), ...dataTile(how), detail: <DataDetail trainings={how} /> },
        { id: 'model', title: t('模型架构', 'Architecture'), ...modelTile(e.networks, how, strengths), detail: <ModelDetail networks={e.networks} trainings={how} strengths={strengths} /> },
        { id: 'method', title: t('训练方法', 'Training method'), ...methodTile(how), detail: <MethodDetail trainings={known} /> },
        { id: 'progress', title: t('训练指标', 'Training metrics'), ...costTile(how), detail: <><h3>{t('耗时与吞吐量', 'Time and throughput')}</h3><CostDetail trainings={known} /><h3>{t('训练曲线', 'Training curves')}</h3><Compare experiment={e} usual={[...known.filter(k => k.training.cost.seconds), ...known].slice(0, 3).map(k => k.run.id)} /></> },
        { id: 'results', title: t('评测结果', 'Evaluation results'), ...resultTile(models, e.tests), detail: <ResultDetail models={models} tests={e.tests} /> },
        { id: 'status', title: t('运行状态', 'Run status'), ...statusTile(active, everything), detail: <><Running runs={active} /><Runs title={t('训练任务', 'Training runs')} runs={e.training} /><Runs title={t('评测与诊断任务', 'Evaluation and diagnosis runs')} runs={e.other} /></> },
      ].filter(part => e.training.length > 0 || part.id === 'status')} />}
      {!everything.length && <p>{t(`该实验暂无${Object.values(KIND).join('、')}记录。`, `This experiment has no ${Object.values(KIND).join(', ')} records yet.`)}</p>}
    </Page>
  )
}
