import { Link, useLoaderData, type LoaderFunctionArgs } from 'react-router-dom'
import { get, type ModelDetail } from '../api'
import { count, how, millions, percent, PURPOSE, signed, time } from '../text'
import { CostDetail, DataDetail, MethodDetail, NetworkView, TestTable } from '../ui/origins'
import { experimentPath, modelPath, Page, RateBar, RateText, RunRow, Verdict } from '../ui/parts'

export const loader = ({ params, request: { signal } }: LoaderFunctionArgs) => get<ModelDetail>(`models/${encodeURIComponent(params.sha!)}`, signal)

const OUTPUT: Record<string, string> = { policy_logits: '策略（每步的偏好分）', q_values: 'Q 值（每步的预期得分）' }

export function Component() {
  const m = useLoaderData() as ModelDetail
  return (
    <Page title={m.name}>
      <p className="muted">{[m.sha256.slice(0, 12), m.architecture, m.parameters && `${millions(m.parameters)}参数`, time(m.trained)].filter(Boolean).join(' · ')}</p>
      <h2>强度</h2>
      {m.strengths.length ? <>
        <div className="row head"><span>下法</span><span>对 Minimax D2 的胜率</span><span>对 Minimax D3 的胜率</span></div>
        {m.strengths.map(s => <div key={s.player} className="row"><span>{how(s)}</span><RateBar value={s.d2} opponent="D2" leading from={0} /><RateBar value={s.d3} opponent="D3" leading from={0} /></div>)}
        {m.seats.length > 0 && <p className="muted">不搜索时的先后手：{m.seats.map(s => `对 ${s.opponent} 先手 ${percent(s.first)}%、后手 ${percent(s.second)}%`).join('；')}</p>}
      </> : <p>这个模型还没有评测对局。</p>}

      <h2>和基线相比</h2>
      {m.change ? m.change.differences.length ? <>
        <p>基线是 <Link to={modelPath(m.change.baseline.id)}>{m.change.baseline.name}</Link>。</p>
        <table><thead><tr><th>下法</th><th>对手</th><th>结论</th><th>差距（百分点）</th><th>依据</th></tr></thead>
          <tbody>{m.change.differences.map(d => <tr key={`${d.search}${d.simulations}${d.opponent}`}><td>{how(d)}</td><td>{d.opponent}</td><td><Verdict d={d} /></td>
            <td className="figure">{signed(d.difference)} <small>±{percent(d.error)}</small></td><td>{d.paired ? `${d.openings} 个相同开局` : '开局不同，合并误差'}</td></tr>)}</tbody></table>
      </> : <p>和基线 <Link to={modelPath(m.change.baseline.id)}>{m.change.baseline.name}</Link> 没有可以比较的对局。</p> : <p>旧记录没有说明它从哪个模型开始训练。</p>}

      {m.tests.length > 0 && <TestTable tests={m.tests} />}

      {m.network && <><h2>网络结构</h2><NetworkView n={m.network} /></>}
      {m.training && <><h2>数据从哪里来</h2><DataDetail trainings={[m.training]} />
        <h2>怎样训练</h2><MethodDetail trainings={[{ run: m.run!, training: m.training }]} /><CostDetail trainings={[{ run: m.run!, training: m.training }]} /></>}

      <h2>记录</h2>
      <dl>
        {m.experiment && <><dt>实验</dt><dd><Link to={experimentPath(m.experiment.id)}>{m.experiment.name}</Link></dd></>}
        <dt>从哪个模型开始</dt><dd>{m.parent ? <Link to={modelPath(m.parent.id)}>{m.parent.name}</Link> : '没有记录'}</dd>
        {m.children.length > 0 && <><dt>后来由它训练出</dt><dd>{m.children.map((c, i) => <span key={c.id}>{i > 0 && '、'}<Link to={modelPath(c.id)}>{c.name}</Link></span>)}</dd></>}
        <dt>输出</dt><dd>{m.output ? OUTPUT[m.output] ?? m.output : '旧记录没有说明'}</dd>
        <dt>输入</dt><dd>{m.input ?? '没有记录'}</dd>
        {m.names.length > 1 && <><dt>其他名称</dt><dd>{m.names.filter(n => n !== m.name).join('、')}</dd></>}
        <dt>完整编号</dt><dd className="code">{m.sha256}</dd><dt>文件</dt><dd className="code">{m.path}</dd>
      </dl>
      {m.run && <ul className="runs"><RunRow run={m.run} /></ul>}

      {m.results.length > 0 && <details><summary>每次评测的结果（{m.results.length} 行）</summary>
        <table><thead><tr><th>评测</th><th>下法</th><th>对手</th><th>胜率</th><th>局数</th></tr></thead>
          <tbody>{m.results.map((r, i) => <tr key={i}><td>{r.evaluation.name}<small> {PURPOSE[r.purpose]}</small></td><td>{r.player.split(' · ')[1] ?? '不搜索'}</td><td>{r.opponent}</td><td><RateText value={r.result} /></td><td className="figure">{count(r.result.games)}</td></tr>)}</tbody></table></details>}
    </Page>
  )
}
