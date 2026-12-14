import { Link, useLoaderData, type LoaderFunctionArgs } from 'react-router-dom'
import { get, type ModelDetail } from '../api'
import { t } from '../lang'
import { how, interval, percent, PURPOSE, signed, time } from '../text'
import { CostDetail, costTile, DataDetail, dataTile, MethodDetail, methodTile, modelTile, NetworkView, resultTile, TestTable } from '../ui/origins'
import { comparePath, Counts, Coverage, experimentPath, modelPath, Page, RateBar, RateText, runPath, RunRow, Sections, Verdict } from '../ui/parts'

export const loader = ({ params, request: { signal } }: LoaderFunctionArgs) => get<ModelDetail>(`models/${encodeURIComponent(params.sha!)}`, signal)

const OUTPUT: Record<string, string> = t({ policy_logits: '策略 logits', q_values: '动作价值 Q' }, { policy_logits: 'policy logits', q_values: 'action values Q' })

export function Component() {
  const m = useLoaderData() as ModelDetail
  const made = m.training ? [m.training] : [], known = m.training && m.run ? [{ run: m.run, training: m.training }] : [], self = [{ ...m, strengths: m.strengths, change: m.change }]
  return (
    <Page title={m.name}>
      <p className="muted">{[`SHA-256 ${m.sha256.slice(0, 12)}`, time(m.trained), m.experiment && t('所属实验：', 'experiment: ')].filter(Boolean).join(' · ')}{m.experiment && <Link to={experimentPath(m.experiment.id)}>{m.experiment.name}</Link>}{t('　', ' · ')}<Link to={comparePath([m.sha256])}>{t('加入模型对比', 'Add to comparison')}</Link></p>
      <Sections items={[
        { id: 'results', title: t('评测结果', 'Evaluation results'), ...resultTile(self, m.tests, false), detail: <>
          <h3>{t('对弈评测', 'Evaluation games')}<small>{t('胜率及 95% 置信区间，区间仅包含对局抽样误差；完全相同的对局仅计一次', 'Win rate with its 95% interval, which covers only the sampling error of the games; identical games count once')}</small></h3>
          {m.strengths.length ? <>
            <div className="row head"><span>{t('推理方式', 'Way of playing')}</span><span>{t('对 Minimax D2 胜率', 'Win rate vs Minimax D2')}</span><span>{t('对 Minimax D3 胜率', 'Win rate vs Minimax D3')}</span></div>
            {m.strengths.map(s => <div key={s.player} className="row"><span>{how(s)}{s.elo !== null && <small> Elo {Math.round(s.elo)}</small>} <Link className="pick" to={`/games?player=${s.player}&result=loss`}>{t('负局复盘', 'Review losses')}</Link></span><RateBar value={s.d2} opponent="D2" leading from={0} counts /><RateBar value={s.d3} opponent="D3" leading from={0} counts /></div>)}
            {m.strengths.filter(s => !Object.keys(s.settings).length).map(s => <Coverage key={s.player} sets={s.sets} label={t(`${how(s)} 评测覆盖`, `${how(s)} evaluation coverage`)} />)}
            {m.seats.length > 0 && <p className="muted">{t('先后手分析（无搜索）：', 'By side (no search): ')}{m.seats.map(s => t(`对 ${s.opponent} 先手 ${percent(s.first)}%、后手 ${percent(s.second)}%`, `vs ${s.opponent} ${percent(s.first)}% as first player, ${percent(s.second)}% as second player`)).join(t('；', '; '))}</p>}
          </> : <p className="muted">{t('暂无对弈评测。', 'No evaluation games yet.')}</p>}
          <h3>{t('相对基线', 'Against the baseline')}{m.change && <small>{t('基线：', 'Baseline: ')}<Link to={modelPath(m.change.baseline.id)}>{m.change.baseline.name}</Link>{t('　', ' · ')}<Link to={comparePath([m.change.baseline.id, m.sha256], m.change.baseline.id)}>{t('在对比页中查看', 'View in the comparison')}</Link></small>}</h3>
          {m.change ? m.change.differences.length ? <table><thead><tr><th>{t('推理方式', 'Way of playing')}</th><th>{t('对手', 'Opponent')}</th><th>{t('判定', 'Verdict')}</th><th>{t('胜率差（百分点）', 'Difference in win rate (points)')}</th><th>{t('95% 区间', '95% interval')}</th><th>{t('检验方式', 'Test')}</th></tr></thead>
            <tbody>{m.change.differences.map(d => <tr key={`${d.search}${d.simulations}${d.opponent}`}><td>{how(d)}</td><td>{d.opponent}</td><td><Verdict d={d} /></td>
              <td className="figure">{signed(d.difference)}</td><td className="figure">{interval(d)}</td><td>{d.paired ? t(`${d.openings} 个相同开局配对`, `paired over ${d.openings} shared openings`) : t('开局集不同，合并误差', 'different openings, errors combined')}</td></tr>)}</tbody></table>
            : <p className="muted">{t('与基线无可比对局。', 'No games comparable with the baseline.')}</p> : <p className="muted">{t('旧系统未记录其初始化来源，无法确定基线。', 'The old system did not record where its weights came from, so there is no baseline.')}</p>}
          <TestTable tests={m.tests} />
          {m.results.length > 0 && <details><summary>{t(`评测明细（${m.results.length} 项）`, `Evaluation details (${m.results.length})`)}</summary>
            <table><thead><tr><th>{t('评测', 'Evaluation')}</th><th>{t('推理方式', 'Way of playing')}</th><th>{t('对手', 'Opponent')}</th><th>{t('胜率', 'Win rate')}</th><th>{t('对局数', 'Games')}</th></tr></thead>
              <tbody>{m.results.map((r, i) => <tr key={i}><td>{r.evaluation.name}<small>{PURPOSE[r.purpose]}</small></td><td>{r.player.split(' · ')[1] ?? t('无搜索', 'no search')}</td><td>{r.opponent}</td><td><RateText value={r.result} /></td><td className="figure"><Counts r={r.result} /></td></tr>)}</tbody></table></details>}</> },
        { id: 'model', title: t('模型架构', 'Architecture'), ...modelTile(m.network ? [m.network] : [], [], []), detail: <>{m.network ? <NetworkView n={m.network} /> : <p className="muted">{t('现有记录无法还原网络结构。', 'The records do not allow the network to be reconstructed.')}</p>}
          <dl className="facts"><div><dt>{t('输出', 'Output')}</dt><dd>{m.output ? OUTPUT[m.output] ?? m.output : t('未记录', 'not recorded')}</dd></div><div><dt>{t('输入编码', 'Input encoding')}</dt><dd>{m.input ?? t('未记录', 'not recorded')}</dd></div></dl></> },
        { id: 'data', title: t('数据来源', 'Data'), ...dataTile(made), detail: <DataDetail trainings={made} /> },
        { id: 'method', title: t('训练方法', 'Training method'), ...methodTile(made), detail: <MethodDetail trainings={known} /> },
        { id: 'progress', title: t('训练指标', 'Training metrics'), ...costTile(made), detail: <><h3>{t('耗时与吞吐量', 'Time and throughput')}</h3><CostDetail trainings={known} />{m.run && <p><Link to={`${runPath(m.run.id)}#progress`}>{t('查看训练曲线', 'View the training curves')}</Link></p>}</> },
        { id: 'lineage', title: t('模型谱系', 'Lineage'), value: m.children.length ? t(`${m.children.length} 个衍生模型`, `${m.children.length} derived models`) : t('无衍生模型', 'no derived models'), note: m.parent ? <>{t('来源：', 'From: ')}<Link to={modelPath(m.parent.id)}>{m.parent.name}</Link></> : t('无初始化来源', 'no initialization source'), detail: <>
          <dl className="facts"><div><dt>{t('权重来源', 'Weights from')}</dt><dd>{m.parent ? <Link to={modelPath(m.parent.id)}>{m.parent.name}</Link> : t('未记录或随机初始化', 'not recorded, or random initialization')}</dd></div>
            {m.children.length > 0 && <div><dt>{t('衍生模型', 'Derived models')}</dt><dd>{m.children.map((c, i) => <span key={c.id}>{i > 0 && t('、', ', ')}<Link to={modelPath(c.id)}>{c.name}</Link></span>)}</dd></div>}</dl>
          <p><Link to={`/models?view=tree&model=${m.sha256}`}>{t('在进化树中定位', 'Find in the model tree')}</Link></p></> },
        { id: 'record', title: t('模型记录', 'Record'), detail: <>{m.run && <ul className="runs"><RunRow run={m.run} /></ul>}
          <dl className="facts">{m.names.length > 1 && <div><dt>{t('别名', 'Other names')}</dt><dd>{m.names.filter(n => n !== m.name).join(t('、', ', '))}</dd></div>}<div><dt>SHA-256</dt><dd className="code">{m.sha256}</dd></div><div><dt>{t('存储路径', 'Stored at')}</dt><dd className="code">{m.path}</dd></div></dl></> },
      ]} />
    </Page>
  )
}
