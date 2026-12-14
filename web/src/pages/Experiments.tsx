import { Link, useLoaderData, type LoaderFunctionArgs } from 'react-router-dom'
import { get, type ExperimentLine } from '../api'
import { time } from '../text'
import { experimentPath, modelPath, Page, RateText, useLive } from '../ui/parts'

export const loader = ({ request: { signal } }: LoaderFunctionArgs) => get<ExperimentLine[]>('experiments', signal)

export function ExperimentTable({ experiments }: { experiments: ExperimentLine[] }) {
  return (
    <table className="experiments"><thead><tr><th>实验</th><th>运行</th><th>模型</th><th>无搜索最优模型</th><th>Elo</th><th>对 D2 胜率</th><th>更新时间</th></tr></thead>
      <tbody>{experiments.map(e => (
        <tr key={e.id}><td><Link to={experimentPath(e.id)}>{e.title}</Link>{(e.conclusion ?? e.question) && <small>{e.conclusion ?? e.question}</small>}</td>
          <td className="figure">{e.runs}{e.active > 0 && <span className="status running">{e.active} 运行中</span>}{e.failed > 0 && <small>{e.failed} 失败</small>}</td><td className="figure">{e.models}</td>
          <td>{e.best ? <Link to={modelPath(e.best.model.sha256)}>{e.best.model.name}</Link> : <span className="muted">—</span>}</td><td className="figure">{e.best?.elo ? Math.round(e.best.elo) : '—'}</td><td>{e.best ? <RateText value={e.best.d2} /> : '—'}</td>
          <td className="figure muted">{time(e.latest)}</td></tr>))}</tbody></table>
  )
}

export function Component() {
  const all = useLoaderData() as ExperimentLine[]
  useLive(all.some(e => e.active > 0))
  return <Page title="实验"><ExperimentTable experiments={all} /></Page>
}
