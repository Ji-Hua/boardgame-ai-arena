import { Link, useLoaderData, type LoaderFunctionArgs } from 'react-router-dom'
import { get, type RankedPlayer, type Ranking, type Status } from '../api'
import { how, percent, time } from '../text'
import { ProgressLine } from '../ui/origins'
import { Coverage, modelPath, Page, RunRow, useLive } from '../ui/parts'

const ENTRIES = [
  ['/experiments', '实验 Dashboard', '概览指标、Elo 进展、最近实验与全部实验'], ['/models?view=tree', '模型进化树', '技术路线、继承关系与各树枝的结论'],
  ['/models', '模型排名', '对 Minimax D2 / D3 的胜率与置信区间'], ['/models?view=points', '散点分析', 'Elo 与参数量、搜索量、耗时的关系'],
] as const

export async function loader({ request: { signal } }: LoaderFunctionArgs) {
  const [status, ranking] = await Promise.all([get<Status>('status', signal), get<Ranking>('models', signal)])
  return { status, ranking }
}

export function Leaders({ players, stick, title }: { players: RankedPlayer[]; stick: 'd2' | 'd3'; title: string }) {
  const top = players.filter(p => p.leading), best = top[0]?.[stick]
  return (
    <section className="card"><h2>{title}</h2>
      {best ? <>
        <p className="big">{top.slice(0, 2).map((p, i) => <span key={p.player}>{i > 0 && '、'}<Link to={modelPath(p.model.sha256)}>{p.model.name}</Link></span>)}{top.length > 2 && ` 等 ${top.length} 个`}</p>
        <p>{how(top[0])} · 对 Minimax {stick.toUpperCase()} 胜率 {percent(best.rate)}%{best.error !== null && ` ±${percent(best.error)}`}{top.length > 1 && ' · 上述模型之间的差异证据不足'}</p>
        <Coverage sets={top[0].sets} label={`${top[0].model.name} 评测覆盖`} />
      </> : <p>评测样本不足</p>}
    </section>
  )
}

export function Component() {
  const { status, ranking } = useLoaderData() as Awaited<ReturnType<typeof loader>>
  useLive(status.active.length > 0)
  return (
    <Page title="首页">
      <div className="cards">
        <Leaders title="无搜索最优模型" players={ranking.direct} stick="d2" /><Leaders title="搜索最优模型" players={ranking.search} stick="d3" />
      </div>
      <h2>运行中任务</h2>
      {status.active.length ? <ul className="runs">{status.active.map(r => <RunRow key={r.id} run={r}><ProgressLine p={r.progress} /></RunRow>)}</ul> : <p className="muted">当前无运行中任务。独立容器启动的程序不在平台监控范围内。</p>}
      <h2>数据与分析</h2>
      <div className="cards entries">{ENTRIES.map(([to, title, about]) => <Link key={to} className="card" to={to}><b>{title}</b><small>{about}</small></Link>)}</div>
      <p className="muted">{status.sync_error ? `旧系统数据同步失败：${status.sync_error}` : status.synced ? `旧系统数据同步时间：${time(status.synced)}` : '自动同步未启用'}</p>
    </Page>
  )
}
