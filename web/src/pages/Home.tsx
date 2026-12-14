import { Link, useLoaderData, type LoaderFunctionArgs } from 'react-router-dom'
import { get, type RankedPlayer, type Status, type Tree, type TreeCard } from '../api'
import { how, percent, time } from '../text'
import { BranchLine, Goals, treePath } from '../ui/front'
import { ProgressLine } from '../ui/origins'
import { Coverage, modelPath, Page, RunRow, useLive } from '../ui/parts'
import { t } from '../lang'

const VIEWS = t([
  ['/models?view=tree', '进化树'], ['/experiments', '实验'], ['/models', '排名'], ['/models?view=points', '散点图'],
], [
  ['/models?view=tree', 'Model tree'], ['/experiments', 'Experiments'], ['/models', 'Ranking'], ['/models?view=points', 'Scatter plot'],
])

export async function loader({ request: { signal } }: LoaderFunctionArgs) {
  const [status, tree] = await Promise.all([get<Status>('status', signal), get<Tree>('tree', signal)])
  return { status, tree }
}

/** The best models of the ranking, used by its list. */
export function Leaders({ players, stick, title }: { players: RankedPlayer[]; stick: 'd2' | 'd3'; title: string }) {
  const top = players.filter(p => p.leading), best = top[0]?.[stick]
  return (
    <section className="card"><h2>{title}</h2>
      {best ? <>
        <p className="big">{top.slice(0, 2).map((p, i) => <span key={p.player}>{i > 0 && t('、', ', ')}<Link to={modelPath(p.model.sha256)}>{p.model.name}</Link></span>)}{top.length > 2 && t(` 等 ${top.length} 个`, ` and others, ${top.length} in all`)}</p>
        <p>{how(top[0])} · {t(`对 Minimax ${stick.toUpperCase()} 胜率`, `win rate vs Minimax ${stick.toUpperCase()}`)} {percent(best.rate)}%{best.error !== null && ` ±${percent(best.error)}`}{top.length > 1 && t(' · 上述模型之间的差异证据不足', ' · not enough evidence of a difference between these models')}</p>
        <Coverage sets={top[0].sets} label={t(`${top[0].model.name} 评测覆盖`, `Evaluation coverage of ${top[0].model.name}`)} />
      </> : <p>{t('评测样本不足', 'Not enough evaluation games')}</p>}
    </section>
  )
}

/** The strongest node of one kind, with the line it grew from. */
function Strongest({ tree, mark, title }: { tree: Tree; mark: string; title: string }) {
  const by = new Map(tree.cards.map(c => [c.id, c])), top = tree.cards.filter(c => c.marks.includes(mark))
  const first = top[0], best = first && [...first.results].filter(r => (mark === 'best-direct') === (r.search === null)).sort((a, b) => (b.elo ?? 0) - (a.elo ?? 0))[0]
  const line: TreeCard[] = []
  for (let c: TreeCard | undefined = first; c && line.length < 8 && !line.includes(c); c = c.parent ? by.get(c.parent) : undefined) line.unshift(c)
  return (
    <section className="card"><h3>{title}</h3>
      {first ? <>
        <p className="big">{top.slice(0, 2).map((c, i) => <span key={c.id}>{i > 0 && t('、', ', ')}<Link to={treePath(c.id)}>{c.title}</Link></span>)}{top.length > 2 && t(` 等 ${top.length} 个`, ` and ${top.length - 2} more`)}</p>
        <p className="code"><Link to={modelPath(first.model!.sha256)}>{first.model?.name}</Link>{best && <span className="muted"> · {how(best)} · Elo {best.elo === null ? '—' : Math.round(best.elo)}{best.d2 && t(` · 对 D2 ${percent(best.d2.rate)}%`, ` · vs D2 ${percent(best.d2.rate)}%`)}{best.d3 && t(` · 对 D3 ${percent(best.d3.rate)}%`, ` · vs D3 ${percent(best.d3.rate)}%`)}</span>}</p>
        {top.length > 1 && <p className="muted">{t('与首位差异证据不足', 'No clear difference from the first')}</p>}
        {line.length > 1 && <p className="muted lineage">{t('来自：', 'Grew from: ')}{line.map((c, i) => <span key={c.id}>{i > 0 && ' → '}<Link to={treePath(c.id)}>{c.title}</Link></span>)}</p>}
      </> : <p>{t('评测样本不足', 'Not enough evaluation games')}</p>}
    </section>
  )
}

export function Component() {
  const { status, tree } = useLoaderData() as Awaited<ReturnType<typeof loader>>
  useLive(status.active.length > 0)
  const latest = [...tree.branches].filter(b => b.verdict !== 'untested' || b.cards.length > 1).sort((a, b) => b.when - a.when).slice(0, 6)
  const open = tree.branches.filter(b => b.decision === 'open' && !latest.includes(b)).sort((a, b) => b.when - a.when)
  return (
    <Page title={t('首页', 'Home')} aside={<nav className="bar">{VIEWS.map(([to, name]) => <Link key={to} to={to}>{name}</Link>)}</nav>}>
      <h2>{t('目标', 'Goals')}</h2>
      <Goals tree={tree} />
      <h2>{t('当前最强', 'Strongest now')}</h2>
      <div className="cards"><Strongest tree={tree} mark="best-direct" title={t('无搜索', 'Without search')} /><Strongest tree={tree} mark="best-search" title={t('带搜索', 'With search')} /></div>
      <h2>{t('最新树枝', 'Latest branches')}</h2>
      <ul className="branch-lines">{latest.map(b => <BranchLine key={b.id} b={b} tree={tree} />)}</ul>
      {open.length > 0 && <details><summary>{t(`其余待定树枝 ${open.length} 条`, `${open.length} more open branches`)}</summary><ul className="branch-lines">{open.map(b => <BranchLine key={b.id} b={b} tree={tree} />)}</ul></details>}
      <h2>{t('正在生长', 'Growing now')}</h2>
      {status.active.length ? <ul className="runs">{status.active.map(r => <RunRow key={r.id} run={r}><ProgressLine p={r.progress} /></RunRow>)}</ul> : <p className="muted">{t('当前无运行中任务。独立容器启动的程序不在平台监控范围内。', 'No jobs are running. Programs started in separate containers are not watched by the platform.')}</p>}
      <p className="muted">{status.sync_error ? t(`旧系统数据同步失败：${status.sync_error}`, `Copying from the old system failed: ${status.sync_error}`) : status.synced ? t(`旧系统数据同步时间：${time(status.synced)}`, `Last copied from the old system: ${time(status.synced)}`) : t('自动同步未启用', 'Automatic copying is off')}</p>
    </Page>
  )
}
