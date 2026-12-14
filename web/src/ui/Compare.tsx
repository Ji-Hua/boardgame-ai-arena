import { Fragment, useState, type ReactNode } from 'react'
import { Link } from 'react-router-dom'
import type { Comparison, ModelDetail, Protocol, Ranking } from '../api'
import { count, how, many, percent, PURPOSE, seconds } from '../text'
import { facts } from './origins'
import { comparePath, Coverage, MOST, modelPath, RateText, Verdict } from './parts'

interface Row { label: ReactNode; note?: ReactNode; cells: ReactNode[]; keys?: (string | undefined)[] }

/** What was recorded about the training of each model, one fact per row; the facts they share are told apart. */
function settings(models: ModelDetail[]) {
  const network: Row[] = [{ label: '网络架构', cells: models.map(m => m.network ? <>{m.network.title}<small>{many(m.network.parameters, '参数')}</small></> : '未记录'), keys: models.map(m => m.network?.key) },
    { label: '输入', cells: models.map(m => m.network ? (m.network.planes ? `${m.network.planes} 平面` : `${m.network.inputs} 维特征`) : '未记录'), keys: models.map(m => String(m.network?.planes ?? m.network?.inputs)) }]
  const all = models.map(m => new Map((m.training ? facts(m.training) : []).map(f => [f.label, f]))), labels = [...new Set(all.flatMap(f => [...f.keys()]))]
  const rows = [...network, ...labels.map((l): Row => ({ label: l, cells: all.map((f, i) => f.get(l)?.value ?? (models[i].training ? '—' : '未记录')), keys: all.map(f => f.get(l)?.key) }))]
  const same = (r: Row) => new Set(r.keys).size === 1
  return { differ: rows.filter(r => !same(r)), shared: rows.filter(same) }
}

const counted = (p: Protocol, i: number) => { const r = p.cells[i].rate!; return `${r.openings} 个开局 · ${p.cells[i].sets.map(s => PURPOSE[s.purpose]).join('、')}` }

function strength(c: Comparison): { shared: Row[]; single: Row[] } {
  const row = (p: Protocol): Row => ({
    label: `${how(p)} · 对 ${p.opponent}`,
    cells: p.cells.map((x, i) => x.rate ? <><RateText value={x.rate} />{x.difference && <div className="difference"><Verdict d={x.difference} /></div>}<small>{counted(p, i)}{x.difference && (x.difference.paired ? `；${x.difference.openings} 个开局配对` : '；开局集与基线不同，差值仅供参考')}</small></> : <span className="muted">未评测</span>) })
  const rated = (p: Protocol) => p.cells.filter(x => x.rate).length
  const elo: Row = { label: 'Elo（无搜索）', note: '全部对局联合估计，不限于同一协议', cells: c.models.map(m => { const s = m.strengths.find(x => !x.search && !Object.keys(x.settings).length); return s?.elo ? Math.round(s.elo) : '—' }) }
  return { shared: [...c.protocols.filter(p => c.models.length === 1 || rated(p) > 1).map(row), elo], single: c.models.length > 1 ? c.protocols.filter(p => rated(p) === 1).map(row) : [] }
}

function repeats(c: Comparison): Row {
  return { label: '重复训练', note: '仅随机种子不同；无搜索，对 D2', cells: c.models.map(m => {
    const group = c.seeds.find(g => g.models.some(x => x.model.id === m.sha256))
    if (!group) return <span className="muted">无</span>
    return <>{group.models.map(x => <div key={x.model.id}>种子 {x.seed}：{x.model.id === m.sha256 ? x.model.name : <Link to={modelPath(x.model.id)}>{x.model.name}</Link>} <RateText value={x.rate} /></div>)}</>
  }) }
}

function costs(models: ModelDetail[]): Row[] {
  const data = (of: 'games' | 'positions' | 'seconds') => models.map(m => (m.training?.data ?? []).reduce((n, d) => n + (d[of] ?? 0), 0)), dash = (v: ReactNode) => v || <span className="muted">未记录</span>
  const ways = [...new Map(models.flatMap(m => m.network?.timings ?? []).map(t => [how(t), t])).values()].sort((a, b) => (a.search ?? '').localeCompare(b.search ?? '') * -1 || (a.simulations ?? 0) - (b.simulations ?? 0)).sort((a, b) => Number(!!a.search) - Number(!!b.search))
  return [
    { label: '训练数据规模', cells: data('positions').map((p, i) => dash(p > 0 && <>{many(p, '局面')}<small>{count(data('games')[i])} 局</small></>)) },
    { label: '数据生成耗时', note: '所用全部数据集之和', cells: data('seconds').map(s => dash(s > 0 && seconds(s))) },
    { label: '训练耗时', cells: models.map(m => dash(m.training?.cost.seconds && <>{seconds(m.training.cost.seconds)}{m.training.cost.students && m.training.cost.students > 1 && <small>{m.training.cost.students} 个变体合计</small>}</>)) },
    { label: '训练吞吐量', cells: models.map(m => dash(m.training?.cost.positions_per_second && `${count(Math.round(m.training.cost.positions_per_second))} 局面/秒`)) },
    ...(ways.length ? ways : [{ search: null, simulations: null }]).map((w): Row => ({ label: `单步推理耗时 · ${how(w)}`, note: 'Dev CPU 单线程', cells: models.map(m => { const t = m.network?.timings.find(x => how(x) === how(w)); return t ? seconds(t.ms / 1000) : <span className="muted">未测量</span> }) })),
  ]
}

/** Two to five models next to each other, each against the baseline. */
export function Compare({ c, ranking, onChange }: { c: Comparison | null; ranking: Ranking; onChange(models: string[], base: string | null): void }) {
  const [text, setText] = useState('')
  const lines = [...new Map([...ranking.direct, ...ranking.search].map(p => p.model).concat(ranking.untested).map(m => [m.sha256, m])).values()], shas = c?.models.map(m => m.sha256) ?? []
  const add = (value: string) => { setText(value); const m = lines.find(x => `${x.name} · ${x.sha256.slice(0, 8)}` === value); if (m && !shas.includes(m.sha256)) { onChange([...shas, m.sha256], c?.base ?? null); setText('') } }
  const adding = shas.length < MOST && <label>添加模型 <input list="models" value={text} onChange={e => add(e.target.value)} placeholder="名称或 SHA-256" /><datalist id="models">{lines.filter(m => !shas.includes(m.sha256)).map(m => <option key={m.sha256} value={`${m.name} · ${m.sha256.slice(0, 8)}`}>{m.experiment?.name}</option>)}</datalist></label>
  const top = ranking.direct.filter(p => p.enough && !Object.keys(p.settings).length).slice(0, 3).map(p => p.model)
  if (!c) return <div className="card empty"><p>选择 2–{MOST} 个模型，比较配置、数据集、同一评测协议下的胜率差、重复训练结果与成本。也可在列表或模型页中加入。</p><div className="bar">{adding}</div>{top.length > 1 && <p><Link to={comparePath(top.map(m => m.sha256))}>比较当前无搜索排名前 {top.length} 的模型（{top.map(m => m.name).join('、')}）</Link></p>}</div>
  const { differ, shared } = settings(c.models), { shared: protocols, single } = strength(c), b = shas.indexOf(c.base)
  const line = (r: Row, i: number) => <tr key={i}><th scope="row">{r.label}{r.note && <small>{r.note}</small>}</th>{r.cells.map((x, j) => <td key={j} className={`${j === b ? 'base' : ''}${r.keys && j !== b && r.keys[j] === r.keys[b] ? ' muted' : ''}`}>{x}</td>)}</tr>
  const part = (title: string, rows: Row[], note?: string) => <tbody><tr className="part"><th colSpan={shas.length + 1}>{title}{note && <small>{note}</small>}</th></tr>{rows.map(line)}</tbody>
  return <>
    <div className="bar">{adding}<span className="muted">{shas.length} / {MOST}</span></div>
    <div className="comparison"><table><thead><tr><th />{c.models.map(m => <th key={m.sha256} className={m.sha256 === c.base ? 'base' : ''}><Link to={modelPath(m.sha256)}>{m.name}</Link><small>{m.sha256.slice(0, 8)}{m.experiment && ` · ${m.experiment.name}`}</small>
      <span className="bar">{m.sha256 === c.base ? <b>基线</b> : <button onClick={() => onChange(shas, m.sha256)}>设为基线</button>}<button aria-label={`移除 ${m.name}`} onClick={() => onChange(shas.filter(s => s !== m.sha256), m.sha256 === c.base ? null : c.base)}>移除</button></span></th>)}</tr></thead>
      {part('配置与数据集差异', differ.length ? differ : [{ label: '—', cells: c.models.map(() => '一致') }], '灰色为与基线相同的取值')}
      {part('同一评测协议下的胜率', protocols, shas.length > 2 ? `差值为相对基线的百分点；显著性按 ${shas.length - 1} 次比较校正` : '差值为相对基线的百分点')}
      {part('随机种子', [repeats(c)])}
      {part('成本', costs(c.models))}
    </table></div>
    <p className="muted">95% 区间仅包含对局抽样误差，不含随机种子差异。训练配置来自训练记录；“未记录”表示旧系统没有保存该信息。</p>
    {shared.length > 0 && <details><summary>相同配置（{shared.length} 项）</summary><dl className="facts">{shared.map((r, i) => <div key={i}><dt>{r.label}</dt><dd>{r.cells[0]}</dd></div>)}</dl></details>}
    {single.length > 0 && <details><summary>仅单个模型评测过的协议（{single.length} 项）</summary><div className="comparison"><table><tbody>{single.map(line)}</tbody></table></div></details>}
    <h2>评测覆盖<small>无搜索</small></h2>
    {c.models.map(m => <Fragment key={m.sha256}><Coverage label={m.name} sets={m.strengths.find(s => !s.search && !Object.keys(s.settings).length)?.sets ?? []} /></Fragment>)}
    {c.seeds.length > 0 && <><h2>随机种子差异<small>仅随机种子不同的训练，无搜索，对 Minimax D2</small></h2>
      <div className="scrolls"><table><thead><tr><th>网络</th><th>各种子的胜率</th><th>极差（百分点）</th><th>开局数</th></tr></thead><tbody>{c.seeds.map((g, i) => { const rates = g.models.map(m => m.rate.rate); return (
        <tr key={i}><td>{g.network}</td><td>{g.models.map((m, j) => <Fragment key={m.model.id}>{j > 0 && '、'}<Link to={modelPath(m.model.id)}>{m.model.name}</Link> {percent(m.rate.rate)}%</Fragment>)}</td><td className="figure">{percent(Math.max(...rates) - Math.min(...rates))}</td><td className="figure">{[...new Set(g.models.map(m => m.rate.openings))].join(' / ')}</td></tr>) })}</tbody></table></div></>}
  </>
}
