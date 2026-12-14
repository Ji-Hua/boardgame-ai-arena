import { ProgressLine } from '../ui/origins'
import { Link, useLoaderData, type LoaderFunctionArgs } from 'react-router-dom'
import { get, type ExperimentLine, type RankedPlayer, type Ranking, type Status } from '../api'
import { count, how, percent, time } from '../text'
import { experimentPath, modelPath, Page, RunRow, useLive } from '../ui/parts'

export async function loader({ request: { signal } }: LoaderFunctionArgs) {
  const [status, ranking, experiments] = await Promise.all([get<Status>('status', signal), get<Ranking>('models', signal), get<ExperimentLine[]>('experiments', signal)])
  return { status, ranking, experiments }
}

export function Leaders({ players, stick, title }: { players: RankedPlayer[]; stick: 'd2' | 'd3'; title: string }) {
  const top = players.filter(p => p.leading), best = top[0]?.[stick]
  return (
    <section className="card"><h2>{title}</h2>
      {best ? <>
        <p className="big">{top.slice(0, 2).map((p, i) => <span key={p.player}>{i > 0 && '、'}<Link to={modelPath(p.model.sha256)}>{p.model.name}</Link></span>)}{top.length > 2 && ` 等 ${top.length} 个`}{top.length > 1 && ' 并列'}</p>
        <p>对 {stick.toUpperCase()} 赢 {percent(best.rate)}%{best.error !== null && ` ±${percent(best.error)}`}{top[0].search && `，${how(top[0])}`}</p>
      </> : <p>还没有足够的对局</p>}
    </section>
  )
}

export function Component() {
  const { status, ranking, experiments } = useLoaderData() as Awaited<ReturnType<typeof loader>>
  useLive(status.active.length > 0)
  return (
    <Page title="首页">
      <div className="cards">
        <Leaders title="不搜索最强" players={ranking.direct} stick="d2" /><Leaders title="带搜索最强" players={ranking.search} stick="d3" />
        <section className="card"><h2>记录</h2><p className="big">{count(status.models)} 个模型</p><p>{count(status.games)} 局棋，{count(status.runs)} 次训练、评测和诊断</p></section>
      </div>
      <h2>正在运行</h2>
      {status.active.length ? <ul className="runs">{status.active.map(r => <RunRow key={r.id} run={r}><ProgressLine p={r.progress} /></RunRow>)}</ul> : <p className="muted">平台上没有任务在运行。直接用容器启动的程序不会显示在这里。</p>}
      <h2>最近的实验</h2>
      <ul className="runs">{experiments.slice(0, 5).map(e => (
        <li key={e.id} className="run"><div className="line"><Link to={experimentPath(e.id)}>{e.title}</Link><small>{time(e.latest)}</small></div>
          {(e.conclusion ?? e.question) && <p>{e.conclusion ?? e.question}</p>}</li>))}</ul>
      <p className="muted">{status.sync_error ? `从旧系统同步失败：${status.sync_error}` : status.synced ? `旧系统的数据同步到 ${time(status.synced)}` : '自动同步没有开启'}</p>
    </Page>
  )
}
