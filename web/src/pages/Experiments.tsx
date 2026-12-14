import { useDeferredValue } from 'react'
import { Link, useLoaderData, useSearchParams, type LoaderFunctionArgs } from 'react-router-dom'
import { get, type Branch, type ExperimentLine, type Status, type Tree } from '../api'
import { count, percent, time } from '../text'
import { branchesOf, colourOf, RouteTags, RULE, VerdictCounts, VERDICTS, VerdictTag } from '../ui/branches'
import { EloProgress } from '../ui/EloProgress'
import { experimentPath, modelPath, Page, RateBar, RateText, useLive } from '../ui/parts'

export async function loader({ request: { signal } }: LoaderFunctionArgs) {
  const [experiments, tree, status] = await Promise.all([get<ExperimentLine[]>('experiments', signal), get<Tree>('tree', signal), get<Status>('status', signal)])
  return { experiments, tree, status }
}
/** The address also holds the view and the filters; they need no new data. */
export const shouldRevalidate = ({ currentUrl, nextUrl }: { currentUrl: URL; nextUrl: URL }) => currentUrl.pathname !== nextUrl.pathname || currentUrl.href === nextUrl.href

/** An experiment with its branches of the model tree. */
interface Row { e: ExperimentLine; branches: Branch[] }
const Active = ({ e }: { e: ExperimentLine }) => <>{e.active > 0 && <span className="status running">{e.active} 个任务运行中</span>}</>

function Overview({ rows, tree, status }: { rows: Row[]; tree: Tree; status: Status }) {
  const of = (v: Branch['verdict']) => tree.branches.filter(b => b.verdict === v).length, active = rows.reduce((n, r) => n + r.e.active, 0), failed = rows.reduce((n, r) => n + r.e.failed, 0)
  return (
    <div className="cards metrics">
      <section className="card"><h2>实验</h2><p className="big">{rows.length}</p><p>{rows.filter(r => r.branches.length).length} 个关联进化树</p></section>
      <section className="card"><h2>训练、评测与诊断</h2><p className="big">{count(status.runs)} 次</p><p>{active} 个运行中 · {failed} 次失败</p></section>
      <section className="card"><h2>模型</h2><p className="big">{count(status.models)} 个</p><p>进化树归并为 {tree.cards.length} 张卡片</p></section>
      <section className="card"><h2>对弈</h2><p className="big">{count(status.games)} 局</p><p>含评测、诊断与人机对局</p></section>
      <section className="card" title={RULE}><h2>树枝结论</h2><p className="big">{tree.branches.length} 条</p>
        <div className="share" aria-hidden="true">{(Object.keys(VERDICTS) as Branch['verdict'][]).map(v => of(v) > 0 && <i key={v} className={v} style={{ flexGrow: of(v) }} />)}</div><VerdictCounts branches={tree.branches} /></section>
    </div>
  )
}

/** One of the latest experiments: what it asked, what came of each branch, and its best model. */
function Card({ row: { e, branches }, tree }: { row: Row; tree: Tree }) {
  const newest = [...branches].reverse(), shown = newest.length > 6 ? newest.slice(0, 5) : newest
  return (
    <article className="card experiment">
      <header><h3><Link to={experimentPath(e.id)}>{e.title}</Link></h3><small>{time(e.latest)}</small></header>
      <div className="line"><RouteTags tree={tree} branches={branches} /><Active e={e} /></div>
      {(e.conclusion ?? e.question) && <p>{e.conclusion ?? e.question}</p>}
      <dl className="numbers">
        <div><dt>无搜索最优 Elo</dt><dd>{e.best?.elo ? Math.round(e.best.elo) : '—'}</dd></div>
        <div><dt>对 D2 胜率</dt><dd>{e.best?.d2 ? `${percent(e.best.d2.rate)}%` : '—'}</dd></div>
        <div><dt>模型</dt><dd>{e.models}</dd></div><div><dt>运行</dt><dd>{e.runs}</dd></div>
      </dl>
      <ul className="branches">{shown.map(b => <li key={b.id} className={colourOf(tree, b.route)}><i /><div><span>{b.title}</span>{b.conclusion && <small>{b.conclusion}</small>}</div><VerdictTag verdict={b.verdict} /></li>)}</ul>
      {shown.length < branches.length && <p><Link to={experimentPath(e.id)}>另有 {branches.length - shown.length} 条树枝</Link></p>}
    </article>
  )
}

const SORTS: Record<string, [string, (a: Row, b: Row) => number]> = {
  '': ['更新时间', (a, b) => (b.e.latest ?? 0) - (a.e.latest ?? 0)],
  elo: ['无搜索最优 Elo', (a, b) => (b.e.best?.elo ?? 0) - (a.e.best?.elo ?? 0)],
  models: ['模型数', (a, b) => b.e.models - a.e.models],
}

function Table({ rows, tree }: { rows: Row[]; tree: Tree }) {
  const [params, setParams] = useSearchParams(), value = (key: string) => params.get(key) ?? ''
  const set = (key: string, v: string) => setParams(p => { if (v) p.set(key, v); else p.delete(key); return p }, { replace: true })
  const text = useDeferredValue(value('q').trim().toLowerCase()), sort = value('sort') in SORTS ? value('sort') : ''
  const shown = rows.filter(({ e, branches }) => (!value('route') || branches.some(b => b.route === value('route'))) && (!value('verdict') || branches.some(b => b.verdict === value('verdict') && (!value('route') || b.route === value('route'))))
    && (!value('state') || (value('state') === 'active' ? e.active > 0 : e.failed > 0))
    && `${e.title} ${e.id} ${e.question ?? ''} ${e.conclusion ?? ''} ${e.best?.model.name ?? ''} ${branches.map(b => b.title).join(' ')}`.toLowerCase().includes(text)).sort(SORTS[sort][1])
  const choice = (key: string, label: string, options: [string, string][]) => <label>{label} <select value={value(key)} onChange={e => set(key, e.target.value)}>{options.map(([id, name]) => <option key={id} value={id}>{name}</option>)}</select></label>
  return <>
    <div className="bar filters"><input type="search" value={value('q')} onChange={e => set('q', e.target.value)} placeholder="名称、编号、结论或模型" aria-label="筛选实验" />
      {choice('route', '路线', [['', '全部'], ...tree.routes.map(r => [r.id, r.title] as [string, string])])}
      {choice('verdict', '树枝结论', [['', '全部'], ...Object.entries(VERDICTS).map(([id, [, name]]) => [id, name] as [string, string])])}
      {choice('state', '状态', [['', '全部'], ['active', '运行中'], ['failed', '有失败任务']])}
      {choice('sort', '排序', Object.entries(SORTS).map(([id, [name]]) => [id, name]))}
      <span className="muted">{shown.length} / {rows.length}</span></div>
    <table className="experiments"><thead><tr><th>实验</th><th>路线</th><th>树枝结论</th><th>运行</th><th>模型</th><th>无搜索最优模型</th><th>Elo</th><th>对 D2 胜率</th><th>更新时间</th></tr></thead>
      <tbody>{shown.map(({ e, branches }) => (
        <tr key={e.id}><td><Link to={experimentPath(e.id)}>{e.title}</Link></td><td><RouteTags tree={tree} branches={branches} />{!branches.length && <span className="muted">—</span>}</td><td>{branches.length ? <VerdictCounts branches={branches} /> : <span className="muted">—</span>}</td>
          <td className="figure">{e.runs}<Active e={e} />{e.failed > 0 && <small className="inline"> · {e.failed} 失败</small>}</td><td className="figure">{e.models}</td>
          <td>{e.best ? <Link to={modelPath(e.best.model.sha256)}>{e.best.model.name}</Link> : <span className="muted">—</span>}</td><td className="figure">{e.best?.elo ? Math.round(e.best.elo) : '—'}</td><td>{e.best ? <RateText value={e.best.d2} /> : <span className="muted">—</span>}</td>
          <td className="figure muted">{time(e.latest)}</td></tr>))}</tbody></table>
    {!shown.length && <p>无匹配实验，请调整筛选条件。</p>}
  </>
}

/** All experiments under the month of their last run; those without a model in the tree at the end. */
function List({ rows, tree }: { rows: Row[]; tree: Tree }) {
  const months = new Map<string, Row[]>()
  for (const r of rows.filter(x => x.branches.length)) { const d = new Date((r.e.latest ?? 0) * 1000), key = `${d.getFullYear()} 年 ${d.getMonth() + 1} 月`; months.set(key, [...(months.get(key) ?? []), r]) }
  const rest = rows.filter(r => !r.branches.length)
  const line = ({ e, branches }: Row) => (
    <li key={e.id} className={branches.length ? colourOf(tree, branches.at(-1)!.route) : ''}>
      <div><h3><Link to={experimentPath(e.id)}>{e.title}</Link><RouteTags tree={tree} branches={branches} /><Active e={e} /></h3>{(e.conclusion ?? e.question) && <p>{e.conclusion ?? e.question}</p>}
        <small>{[`${e.runs} 次运行`, e.failed && `${e.failed} 次失败`, `${e.models} 个模型`, time(e.latest)].filter(Boolean).join(' · ')}</small></div>
      <div>{branches.length > 0 && <><small>{branches.length} 条树枝</small><VerdictCounts branches={branches} /></>}</div>
      <div>{e.best && <><small>无搜索最优 <Link to={modelPath(e.best.model.sha256)}>{e.best.model.name}</Link>{e.best.elo !== null && ` · Elo ${Math.round(e.best.elo)}`} · 对 D2 胜率（%）</small><RateBar value={e.best.d2} opponent="D2" leading from={0} /></>}</div>
    </li>)
  return <>
    {[...months].map(([month, found]) => <section key={month}><h2>{month}<small> {found.length} 个实验</small></h2><ul className="experiment-list">{found.map(line)}</ul></section>)}
    {rest.length > 0 && <section><h2>未关联进化树<small> {rest.length} 个实验：平台验收、标定与评测记录</small></h2><ul className="experiment-list">{rest.map(line)}</ul></section>}
  </>
}

export function Component() {
  const { experiments, tree, status } = useLoaderData() as Awaited<ReturnType<typeof loader>>
  const [params, setParams] = useSearchParams(), list = params.get('view') === 'list'
  useLive(experiments.some(e => e.active > 0))
  const rows = experiments.map(e => ({ e, branches: branchesOf(tree, e.id) })), latest = rows.filter(r => r.branches.length || r.e.active).slice(0, 4)
  return (
    <Page title="实验" aside={<div className="bar switch" role="group" aria-label="视图">{[['', 'Dashboard'], ['list', '列表']].map(([id, name]) => <button key={id} aria-pressed={list === (id === 'list')} onClick={() => setParams(id ? { view: id } : {})}>{name}</button>)}</div>}>
      {list ? <List rows={rows} tree={tree} /> : <>
        <Overview rows={rows} tree={tree} status={status} />
        <h2>Elo 进展</h2><EloProgress tree={tree} />
        <h2>最近实验</h2><div className="latest">{latest.map(r => <Card key={r.e.id} row={r} tree={tree} />)}</div>
        <h2>全部实验</h2><Table rows={rows} tree={tree} /></>}
    </Page>
  )
}
