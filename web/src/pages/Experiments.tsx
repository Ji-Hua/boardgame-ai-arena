import { useDeferredValue } from 'react'
import { Link, useLoaderData, useSearchParams, type LoaderFunctionArgs } from 'react-router-dom'
import { get, type Branch, type ExperimentLine, type Status, type Tree } from '../api'
import { t } from '../lang'
import { count, percent, time } from '../text'
import { branchesOf, colourOf, DECISIONS, DecisionTag, RouteTags, RULE, VerdictCounts, VERDICTS, VerdictTag } from '../ui/branches'
import { EloProgress } from '../ui/EloProgress'
import { experimentPath, missingSets, modelPath, Page, RateBar, RateText, useLive } from '../ui/parts'

export async function loader({ request: { signal } }: LoaderFunctionArgs) {
  const [experiments, tree, status] = await Promise.all([get<ExperimentLine[]>('experiments', signal), get<Tree>('tree', signal), get<Status>('status', signal)])
  return { experiments, tree, status }
}
/** The address also holds the view and the filters; they need no new data. */
export const shouldRevalidate = ({ currentUrl, nextUrl }: { currentUrl: URL; nextUrl: URL }) => currentUrl.pathname !== nextUrl.pathname || currentUrl.href === nextUrl.href

/** An experiment with its branches of the model tree. */
interface Row { e: ExperimentLine; branches: Branch[] }
const Active = ({ e }: { e: ExperimentLine }) => <>{e.active > 0 && <span className="status running">{t(`${e.active} 个任务运行中`, `${e.active} running`)}</span>}</>

const SORTS: Record<string, [string, (a: Row, b: Row) => number]> = {
  '': [t('更新时间', 'last update'), (a, b) => (b.e.latest ?? 0) - (a.e.latest ?? 0)],
  elo: [t('无搜索最优 Elo', 'best Elo without search'), (a, b) => (b.e.best?.elo ?? 0) - (a.e.best?.elo ?? 0)],
  models: [t('模型数', 'number of models'), (a, b) => b.e.models - a.e.models],
}
const STATES: Record<string, [string, (e: ExperimentLine) => boolean]> = { active: [t('运行中', 'running'), e => e.active > 0], failed: [t('有失败任务', 'with failed runs'), e => e.failed > 0], incomplete: [t('记录不完整', 'incomplete records'), e => e.incomplete > 0] }
const FILTERS = ['q', 'route', 'verdict', 'decision', 'state'] as const

/** The filters and the order are part of the address and hold for both views. */
function useFilters() {
  const [params, setParams] = useSearchParams(), value = (key: string) => params.get(key) ?? ''
  const set = (next: Record<string, string>) => setParams(p => { for (const [key, v] of Object.entries(next)) if (v) p.set(key, v); else p.delete(key); return p }, { replace: true })
  const text = useDeferredValue(value('q').trim().toLowerCase()), sort = value('sort') in SORTS ? value('sort') : ''
  // Route, verdict and decision have to fit the same branch.
  const fits = (b: Branch) => (!value('route') || b.route === value('route')) && (!value('verdict') || b.verdict === value('verdict')) && (!value('decision') || b.decision === value('decision'))
  const ofBranch = ['route', 'verdict', 'decision'].some(value), active = FILTERS.some(value)
  const choose = (rows: Row[]) => rows.filter(({ e, branches }) => (!ofBranch || branches.some(fits)) && (STATES[value('state')]?.[1] ?? (() => true))(e)
    && `${e.title} ${e.id} ${e.question ?? ''} ${e.conclusion ?? ''} ${e.best?.model.name ?? ''} ${branches.map(b => b.title).join(' ')}`.toLowerCase().includes(text)).sort(SORTS[sort][1])
  return { value, set, choose, fits, active, sort }
}
type Filters = ReturnType<typeof useFilters>

function Bar({ f, tree, shown, all }: { f: Filters; tree: Tree; shown: number; all: number }) {
  const choice = (key: string, label: string, options: [string, string][]) => <label>{label} <select value={f.value(key)} onChange={e => f.set({ [key]: e.target.value })}>{options.map(([id, name]) => <option key={id} value={id}>{name}</option>)}</select></label>
  return (
    <div className="bar filters" role="search"><input type="search" value={f.value('q')} onChange={e => f.set({ q: e.target.value })} placeholder={t('名称、编号、结论或模型', 'Name, id, conclusion or model')} aria-label={t('筛选实验', 'Filter experiments')} />
      {choice('route', t('路线', 'Route'), [['', t('全部', 'All')], ...tree.routes.map(r => [r.id, r.title] as [string, string])])}
      {choice('verdict', t('统计结论', 'Statistical verdict'), [['', t('全部', 'All')], ...Object.entries(VERDICTS).map(([id, [, name]]) => [id, name] as [string, string])])}
      {choice('decision', t('研究决策', 'Research decision'), [['', t('全部', 'All')], ...Object.entries(DECISIONS)])}
      {choice('state', t('状态', 'State'), [['', t('全部', 'All')], ...Object.entries(STATES).map(([id, [name]]) => [id, name] as [string, string])])}
      {choice('sort', t('排序', 'Sort by'), Object.entries(SORTS).map(([id, [name]]) => [id, name]))}
      <span className="muted">{t(`${shown} / ${all} 个实验`, `${shown} / ${all} experiments`)}</span>{f.active && <button onClick={() => f.set(Object.fromEntries(FILTERS.map(k => [k, ''])))}>{t('清除筛选', 'Clear filters')}</button>}</div>
  )
}

/** What needs attention. Most of the tiles set the filters. */
function Overview({ rows, tree, status, f }: { rows: Row[]; tree: Tree; status: Status; f: Filters }) {
  const sum = (key: 'active' | 'failed' | 'incomplete') => rows.reduce((n, r) => n + r.e[key], 0), of = (v: Branch['verdict']) => tree.branches.filter(b => b.verdict === v).length
  const weak = tree.branches.filter(b => b.verdict === 'unclear' && b.decision === 'adopted'), best = tree.cards.filter(c => c.marks.some(m => m === 'best-direct' || m === 'best-search'))
  const Pick = ({ to, children }: { to: Record<string, string>; children: React.ReactNode }) => { const on = Object.entries(to).every(([k, v]) => f.value(k) === v); return <button className="pick" aria-pressed={on} onClick={() => f.set(on ? Object.fromEntries(Object.keys(to).map(k => [k, ''])) : to)}>{children}</button> }
  return <>
    <div className="cards metrics">
      <section className="card"><h2>{t('运行状态', 'Run status')}</h2><p className="big">{t(`${sum('active')} 个运行中`, `${sum('active')} running`)}</p><p><Pick to={{ state: 'active' }}>{t('运行中', 'Running')}</Pick><Pick to={{ state: 'failed' }}>{t(`失败 ${sum('failed')} 次`, `${sum('failed')} failed`)}</Pick></p></section>
      <section className="card"><h2>{t('证据不足但已采用', 'Adopted without sufficient evidence')}</h2><p className="big">{t(`${weak.length} 条树枝`, `${weak.length} branches`)}</p><p>{t('后续训练以其为基础，提升尚未证实', 'Later trainings build on them; the improvement is not yet proven')} <Pick to={{ verdict: 'unclear', decision: 'adopted' }}>{t('筛选', 'Filter')}</Pick></p></section>
      <section className="card"><h2>{t('最优模型待补评测', 'Evaluations missing for the best models')}</h2>{best.map(c => { const r = c.results.filter(x => (c.marks.includes('best-direct') ? !x.search : !!x.search)).reduce((a, b) => ((a.elo ?? 0) >= (b.elo ?? 0) ? a : b)), gaps = missingSets(r.sets); return (
        <p key={c.id}><Link to={modelPath(c.model!.sha256)}>{c.model!.name}</Link> <small className="inline">{r.search ? t('搜索', 'search') : t('无搜索', 'no search')}</small><small>{gaps.length ? t(`缺 ${gaps.join('、')}`, `missing ${gaps.join(', ')}`) : t('评测完整', 'evaluations complete')}</small></p>) })}{!best.length && <p>{t('尚无已评测模型', 'No evaluated models yet')}</p>}</section>
      <section className="card"><h2>{t('记录不完整', 'Incomplete records')}</h2><p className="big">{t(`${sum('incomplete')} 次运行`, `${sum('incomplete')} runs`)}</p><p>{t('缺少运行结果、配置或训练配方', 'Missing results, configuration or training recipe')} <Pick to={{ state: 'incomplete' }}>{t('筛选', 'Filter')}</Pick></p></section>
      <section className="card" title={RULE}><h2>{t('树枝统计结论', 'Statistical verdicts of branches')}</h2><p className="big">{t(`${tree.branches.length} 条`, `${tree.branches.length}`)}</p>
        <div className="share" aria-hidden="true">{(Object.keys(VERDICTS) as Branch['verdict'][]).map(v => of(v) > 0 && <i key={v} className={v} style={{ flexGrow: of(v) }} />)}</div>
        <p>{(Object.keys(VERDICTS) as Branch['verdict'][]).map(v => of(v) > 0 && <Pick key={v} to={{ verdict: v }}>{VERDICTS[v][0]} {VERDICTS[v][1]} {of(v)}</Pick>)}</p></section>
    </div>
    <p className="muted totals">{t(`${rows.length} 个实验（${rows.filter(r => r.branches.length).length} 个关联进化树） · ${count(status.runs)} 次运行 · ${count(status.models)} 个模型（归并为 ${tree.cards.length} 张卡片） · ${count(status.games)} 局对弈`, `${rows.length} experiments (${rows.filter(r => r.branches.length).length} linked to the model tree) · ${count(status.runs)} runs · ${count(status.models)} models (merged into ${tree.cards.length} cards) · ${count(status.games)} games`)}</p>
  </>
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
        <div><dt>{t('无搜索最优 Elo', 'Best Elo without search')}</dt><dd>{e.best?.elo ? Math.round(e.best.elo) : '—'}</dd></div>
        <div><dt>{t('对 D2 胜率', 'Win rate vs D2')}</dt><dd>{e.best?.d2 ? `${percent(e.best.d2.rate)}%` : '—'}</dd></div>
        <div><dt>{t('模型', 'Models')}</dt><dd>{e.models}</dd></div><div><dt>{t('运行', 'Runs')}</dt><dd>{e.runs}</dd></div>
      </dl>
      <ul className="branches">{shown.map(b => <li key={b.id} className={colourOf(tree, b.route)}><i /><div><span>{b.title}</span>{b.conclusion && <small>{b.conclusion}</small>}</div><span className="both"><VerdictTag verdict={b.verdict} /><DecisionTag b={b} /></span></li>)}</ul>
      {shown.length < branches.length && <p><Link to={experimentPath(e.id)}>{t(`另有 ${branches.length - shown.length} 条树枝`, `${branches.length - shown.length} more branches`)}</Link></p>}
    </article>
  )
}

function Table({ rows, tree }: { rows: Row[]; tree: Tree }) {
  return (
    <table className="experiments"><thead><tr><th>{t('实验', 'Experiment')}</th><th>{t('路线', 'Route')}</th><th>{t('树枝结论', 'Branch verdicts')}</th><th>{t('运行', 'Runs')}</th><th>{t('模型', 'Models')}</th><th>{t('无搜索最优模型', 'Best model without search')}</th><th>Elo</th><th>{t('对 D2 胜率', 'Win rate vs D2')}</th><th>{t('更新时间', 'Last update')}</th></tr></thead>
      <tbody>{rows.map(({ e, branches }) => (
        <tr key={e.id}><td><Link to={experimentPath(e.id)}>{e.title}</Link></td><td><RouteTags tree={tree} branches={branches} />{!branches.length && <span className="muted">—</span>}</td><td>{branches.length ? <VerdictCounts branches={branches} /> : <span className="muted">—</span>}</td>
          <td className="figure">{e.runs}<Active e={e} />{e.failed > 0 && <small className="inline"> · {t(`${e.failed} 失败`, `${e.failed} failed`)}</small>}</td><td className="figure">{e.models}</td>
          <td>{e.best ? <Link to={modelPath(e.best.model.sha256)}>{e.best.model.name}</Link> : <span className="muted">—</span>}</td><td className="figure">{e.best?.elo ? Math.round(e.best.elo) : '—'}</td><td>{e.best ? <RateText value={e.best.d2} /> : <span className="muted">—</span>}</td>
          <td className="figure muted">{time(e.latest)}</td></tr>))}</tbody></table>
  )
}

/** The experiments under the month of their last run, those without a model in the tree at the end; or all in another order. */
function List({ rows, tree, byTime }: { rows: Row[]; tree: Tree; byTime: boolean }) {
  const months = new Map<string, Row[]>()
  for (const r of rows.filter(x => x.branches.length)) { const d = new Date((r.e.latest ?? 0) * 1000), key = t(`${d.getFullYear()} 年 ${d.getMonth() + 1} 月`, d.toLocaleDateString('en-US', { year: 'numeric', month: 'long' })); months.set(key, [...(months.get(key) ?? []), r]) }
  const rest = rows.filter(r => !r.branches.length)
  const line = ({ e, branches }: Row) => (
    <li key={e.id} className={branches.length ? colourOf(tree, branches.at(-1)!.route) : ''}>
      <div><h3><Link to={experimentPath(e.id)}>{e.title}</Link><RouteTags tree={tree} branches={branches} /><Active e={e} /></h3>{(e.conclusion ?? e.question) && <p>{e.conclusion ?? e.question}</p>}
        <small>{[t(`${e.runs} 次运行`, `${e.runs} runs`), e.failed && t(`${e.failed} 次失败`, `${e.failed} failed`), e.incomplete && t(`${e.incomplete} 次记录不完整`, `${e.incomplete} incomplete records`), t(`${e.models} 个模型`, `${e.models} models`), time(e.latest)].filter(Boolean).join(' · ')}</small></div>
      <div>{branches.length > 0 && <><small>{t(`${branches.length} 条树枝`, `${branches.length} branches`)}</small><VerdictCounts branches={branches} /></>}</div>
      <div>{e.best && <><small>{t('无搜索最优 ', 'Best without search: ')}<Link to={modelPath(e.best.model.sha256)}>{e.best.model.name}</Link>{e.best.elo !== null && ` · Elo ${Math.round(e.best.elo)}`}{t(' · 对 D2 胜率（%）', ' · win rate vs D2 (%)')}</small><RateBar value={e.best.d2} opponent="D2" leading from={0} /></>}</div>
    </li>)
  if (!byTime) return <ul className="experiment-list">{rows.map(line)}</ul>
  return <>
    {[...months].map(([month, found]) => <section key={month}><h2>{month}<small> {t(`${found.length} 个实验`, `${found.length} experiments`)}</small></h2><ul className="experiment-list">{found.map(line)}</ul></section>)}
    {rest.length > 0 && <section><h2>{t('未关联进化树', 'Not linked to the model tree')}<small> {t(`${rest.length} 个实验：平台验收、标定与评测记录`, `${rest.length} experiments: platform acceptance, calibration and evaluation records`)}</small></h2><ul className="experiment-list">{rest.map(line)}</ul></section>}
  </>
}

export function Component() {
  const { experiments, tree, status } = useLoaderData() as Awaited<ReturnType<typeof loader>>, f = useFilters(), list = f.value('view') === 'list'
  useLive(experiments.some(e => e.active > 0))
  const all = experiments.map(e => ({ e, branches: branchesOf(tree, e.id) })), rows = f.choose(all), latest = rows.filter(r => r.branches.length || r.e.active).slice(0, 4)
  const keep = f.active ? new Set(rows.flatMap(r => r.branches.filter(f.fits)).flatMap(b => b.cards)) : null
  return (
    <Page title={t('实验', 'Experiments')} aside={<div className="bar switch" role="group" aria-label={t('视图', 'View')}>{[['', 'Dashboard'], ['list', t('列表', 'List')]].map(([id, name]) => <button key={id} aria-pressed={list === (id === 'list')} onClick={() => f.set({ view: id })}>{name}</button>)}<Link className="new" to="/runs/new">{t('新建运行', 'New run')}</Link></div>}>
      <Bar f={f} tree={tree} shown={rows.length} all={all.length} />
      {!rows.length && <p>{t('无匹配实验，请调整筛选条件。', 'No matching experiments; please change the filters.')}</p>}
      {list ? <List rows={rows} tree={tree} byTime={!f.sort} /> : <>
        <h2>{t('Elo 进展', 'Elo progress')}{keep && <small>{t('淡化的点不符合筛选条件', 'Faded points do not match the filters')}</small>}</h2><EloProgress tree={tree} keep={keep} />
        {latest.length > 0 && <><h2>{f.sort ? t(`按${SORTS[f.sort][0]}排列的实验`, `Experiments by ${SORTS[f.sort][0]}`) : t('最近实验', 'Latest experiments')}</h2><div className="latest">{latest.map(r => <Card key={r.e.id} row={r} tree={tree} />)}</div></>}
        {rows.length > 0 && <><h2>{t('全部实验', 'All experiments')}</h2><Table rows={rows} tree={tree} /></>}
        <details className="upkeep"><summary>{t('数据整理：运行状态、待补评测、记录完整性与结论统计', 'Upkeep: runs, missing evaluations, incomplete records and verdicts')}</summary><Overview rows={all} tree={tree} status={status} f={f} /></details></>}
    </Page>
  )
}
