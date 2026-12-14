import { Link, useLoaderData, type LoaderFunctionArgs } from 'react-router-dom'
import { get, type ExperimentLine, type RankedPlayer, type Ranking, type Status } from '../api'
import { count, how, percent, time } from '../text'
import { ProgressLine } from '../ui/origins'
import { modelPath, Page, RunRow, useLive } from '../ui/parts'
import { ExperimentTable } from './Experiments'

export async function loader({ request: { signal } }: LoaderFunctionArgs) {
  const [status, ranking, experiments] = await Promise.all([get<Status>('status', signal), get<Ranking>('models', signal), get<ExperimentLine[]>('experiments', signal)])
  return { status, ranking, experiments }
}

export function Leaders({ players, stick, title }: { players: RankedPlayer[]; stick: 'd2' | 'd3'; title: string }) {
  const top = players.filter(p => p.leading), best = top[0]?.[stick]
  return (
    <section className="card"><h2>{title}</h2>
      {best ? <>
        <p className="big">{top.slice(0, 2).map((p, i) => <span key={p.player}>{i > 0 && '、'}<Link to={modelPath(p.model.sha256)}>{p.model.name}</Link></span>)}{top.length > 2 && ` 等 ${top.length} 个`}</p>
        <p>{how(top[0])} · 对 Minimax {stick.toUpperCase()} 胜率 {percent(best.rate)}%{best.error !== null && ` ±${percent(best.error)}`}{top.length > 1 && ' · 统计并列'}</p>
      </> : <p>评测样本不足</p>}
    </section>
  )
}

export function Component() {
  const { status, ranking, experiments } = useLoaderData() as Awaited<ReturnType<typeof loader>>
  useLive(status.active.length > 0)
  return (
    <Page title="首页">
      <div className="cards">
        <Leaders title="无搜索最优模型" players={ranking.direct} stick="d2" /><Leaders title="搜索最优模型" players={ranking.search} stick="d3" />
        <section className="card"><h2>数据规模</h2><p className="big">{count(status.models)} 个模型</p><p>{count(status.games)} 局对弈 · {count(status.runs)} 次训练、评测与诊断</p></section>
      </div>
      <h2>运行中任务</h2>
      {status.active.length ? <ul className="runs">{status.active.map(r => <RunRow key={r.id} run={r}><ProgressLine p={r.progress} /></RunRow>)}</ul> : <p className="muted">当前无运行中任务。独立容器启动的程序不在平台监控范围内。</p>}
      <h2>近期实验</h2>
      <ExperimentTable experiments={experiments.slice(0, 6)} />
      <p className="muted">{status.sync_error ? `旧系统数据同步失败：${status.sync_error}` : status.synced ? `旧系统数据同步时间：${time(status.synced)}` : '自动同步未启用'}</p>
    </Page>
  )
}
