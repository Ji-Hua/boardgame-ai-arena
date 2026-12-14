import { Link, useLoaderData, type LoaderFunctionArgs } from 'react-router-dom'
import { get, type ModelDetail } from '../api'
import { how, interval, percent, PURPOSE, signed, time } from '../text'
import { CostDetail, costTile, DataDetail, dataTile, MethodDetail, methodTile, modelTile, NetworkView, resultTile, TestTable } from '../ui/origins'
import { comparePath, Counts, Coverage, experimentPath, modelPath, Page, RateBar, RateText, runPath, RunRow, Sections, Verdict } from '../ui/parts'

export const loader = ({ params, request: { signal } }: LoaderFunctionArgs) => get<ModelDetail>(`models/${encodeURIComponent(params.sha!)}`, signal)

const OUTPUT: Record<string, string> = { policy_logits: '策略 logits', q_values: '动作价值 Q' }

export function Component() {
  const m = useLoaderData() as ModelDetail
  const made = m.training ? [m.training] : [], known = m.training && m.run ? [{ run: m.run, training: m.training }] : [], self = [{ ...m, strengths: m.strengths, change: m.change }]
  return (
    <Page title={m.name}>
      <p className="muted">{[`SHA-256 ${m.sha256.slice(0, 12)}`, time(m.trained), m.experiment && '所属实验：'].filter(Boolean).join(' · ')}{m.experiment && <Link to={experimentPath(m.experiment.id)}>{m.experiment.name}</Link>}　<Link to={comparePath([m.sha256])}>加入模型对比</Link></p>
      <Sections items={[
        { id: 'results', title: '评测结果', ...resultTile(self, m.tests, false), detail: <>
          <h3>对弈评测<small>胜率及 95% 置信区间，区间仅包含对局抽样误差；完全相同的对局仅计一次</small></h3>
          {m.strengths.length ? <>
            <div className="row head"><span>推理方式</span><span>对 Minimax D2 胜率</span><span>对 Minimax D3 胜率</span></div>
            {m.strengths.map(s => <div key={s.player} className="row"><span>{how(s)}{s.elo !== null && <small> Elo {Math.round(s.elo)}</small>} <Link className="pick" to={`/games?player=${s.player}&result=loss`}>负局复盘</Link></span><RateBar value={s.d2} opponent="D2" leading from={0} counts /><RateBar value={s.d3} opponent="D3" leading from={0} counts /></div>)}
            {m.strengths.filter(s => !Object.keys(s.settings).length).map(s => <Coverage key={s.player} sets={s.sets} label={`${how(s)} 评测覆盖`} />)}
            {m.seats.length > 0 && <p className="muted">先后手分析（无搜索）：{m.seats.map(s => `对 ${s.opponent} 先手 ${percent(s.first)}%、后手 ${percent(s.second)}%`).join('；')}</p>}
          </> : <p className="muted">暂无对弈评测。</p>}
          <h3>相对基线{m.change && <small>基线：<Link to={modelPath(m.change.baseline.id)}>{m.change.baseline.name}</Link>　<Link to={comparePath([m.change.baseline.id, m.sha256], m.change.baseline.id)}>在对比页中查看</Link></small>}</h3>
          {m.change ? m.change.differences.length ? <table><thead><tr><th>推理方式</th><th>对手</th><th>判定</th><th>胜率差（百分点）</th><th>95% 区间</th><th>检验方式</th></tr></thead>
            <tbody>{m.change.differences.map(d => <tr key={`${d.search}${d.simulations}${d.opponent}`}><td>{how(d)}</td><td>{d.opponent}</td><td><Verdict d={d} /></td>
              <td className="figure">{signed(d.difference)}</td><td className="figure">{interval(d)}</td><td>{d.paired ? `${d.openings} 个相同开局配对` : '开局集不同，合并误差'}</td></tr>)}</tbody></table>
            : <p className="muted">与基线无可比对局。</p> : <p className="muted">旧系统未记录其初始化来源，无法确定基线。</p>}
          <TestTable tests={m.tests} />
          {m.results.length > 0 && <details><summary>评测明细（{m.results.length} 项）</summary>
            <table><thead><tr><th>评测</th><th>推理方式</th><th>对手</th><th>胜率</th><th>对局数</th></tr></thead>
              <tbody>{m.results.map((r, i) => <tr key={i}><td>{r.evaluation.name}<small>{PURPOSE[r.purpose]}</small></td><td>{r.player.split(' · ')[1] ?? '无搜索'}</td><td>{r.opponent}</td><td><RateText value={r.result} /></td><td className="figure"><Counts r={r.result} /></td></tr>)}</tbody></table></details>}</> },
        { id: 'model', title: '模型架构', ...modelTile(m.network ? [m.network] : [], [], []), detail: <>{m.network ? <NetworkView n={m.network} /> : <p className="muted">现有记录无法还原网络结构。</p>}
          <dl className="facts"><div><dt>输出</dt><dd>{m.output ? OUTPUT[m.output] ?? m.output : '未记录'}</dd></div><div><dt>输入编码</dt><dd>{m.input ?? '未记录'}</dd></div></dl></> },
        { id: 'data', title: '数据来源', ...dataTile(made), detail: <DataDetail trainings={made} /> },
        { id: 'method', title: '训练方法', ...methodTile(made), detail: <MethodDetail trainings={known} /> },
        { id: 'progress', title: '训练指标', ...costTile(made), detail: <><h3>耗时与吞吐量</h3><CostDetail trainings={known} />{m.run && <p><Link to={`${runPath(m.run.id)}#progress`}>查看训练曲线</Link></p>}</> },
        { id: 'lineage', title: '模型谱系', value: m.children.length ? `${m.children.length} 个衍生模型` : '无衍生模型', note: m.parent ? <>来源：<Link to={modelPath(m.parent.id)}>{m.parent.name}</Link></> : '无初始化来源', detail: <>
          <dl className="facts"><div><dt>权重来源</dt><dd>{m.parent ? <Link to={modelPath(m.parent.id)}>{m.parent.name}</Link> : '未记录或随机初始化'}</dd></div>
            {m.children.length > 0 && <div><dt>衍生模型</dt><dd>{m.children.map((c, i) => <span key={c.id}>{i > 0 && '、'}<Link to={modelPath(c.id)}>{c.name}</Link></span>)}</dd></div>}</dl>
          <p><Link to={`/models?view=tree&model=${m.sha256}`}>在进化树中定位</Link></p></> },
        { id: 'record', title: '模型记录', detail: <>{m.run && <ul className="runs"><RunRow run={m.run} /></ul>}
          <dl className="facts">{m.names.length > 1 && <div><dt>别名</dt><dd>{m.names.filter(n => n !== m.name).join('、')}</dd></div>}<div><dt>SHA-256</dt><dd className="code">{m.sha256}</dd></div><div><dt>存储路径</dt><dd className="code">{m.path}</dd></div></dl></> },
      ]} />
    </Page>
  )
}
