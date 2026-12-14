import { Link, useLoaderData, type LoaderFunctionArgs } from 'react-router-dom'
import { get, type ExperimentLine } from '../api'
import { time } from '../text'
import { experimentPath, modelPath, Page, RateText, useLive } from '../ui/parts'

export const loader = ({ request: { signal } }: LoaderFunctionArgs) => get<ExperimentLine[]>('experiments', signal)

export function Component() {
  const all = useLoaderData() as ExperimentLine[]
  useLive(all.some(e => e.active > 0))
  return (
    <Page title="实验">
      <ul className="runs">{all.map(e => (
        <li key={e.id} className="run">
          <div className="line"><Link to={experimentPath(e.id)}>{e.title}</Link>
            <small>{[`${e.runs} 次运行`, e.active && `${e.active} 个进行中`, e.failed && `${e.failed} 次失败`, `${e.models} 个模型`, time(e.latest)].filter(Boolean).join(' · ')}</small></div>
          {(e.conclusion ?? e.question) && <p>{e.conclusion ? `结论：${e.conclusion}` : e.question}</p>}
          {e.best && <p>不搜索最好的是 <Link to={modelPath(e.best.model.sha256)}>{e.best.model.name}</Link>，对 D2 <RateText value={e.best.d2} /></p>}
        </li>))}</ul>
    </Page>
  )
}
