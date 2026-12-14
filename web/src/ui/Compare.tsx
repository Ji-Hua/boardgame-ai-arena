import { Fragment, useState, type ReactNode } from 'react'
import { Link } from 'react-router-dom'
import type { Comparison, ModelDetail, Protocol, Ranking } from '../api'
import { count, how, many, percent, PURPOSE, seconds } from '../text'
import { facts } from './origins'
import { comparePath, Coverage, MOST, modelPath, RateText, Verdict } from './parts'
import { t } from '../lang'

interface Row { label: ReactNode; note?: ReactNode; cells: ReactNode[]; keys?: (string | undefined)[] }

/** What was recorded about the training of each model, one fact per row; the facts they share are told apart. */
function settings(models: ModelDetail[]) {
  const network: Row[] = [{ label: t('网络架构', 'Architecture'), cells: models.map(m => m.network ? <>{m.network.title}<small>{many(m.network.parameters, t('参数', 'parameters'))}</small></> : t('未记录', 'not recorded')), keys: models.map(m => m.network?.key) },
    { label: t('输入', 'Input'), cells: models.map(m => m.network ? (m.network.planes ? t(`${m.network.planes} 平面`, `${m.network.planes} planes`) : t(`${m.network.inputs} 维特征`, `${m.network.inputs} features`)) : t('未记录', 'not recorded')), keys: models.map(m => String(m.network?.planes ?? m.network?.inputs)) }]
  const all = models.map(m => new Map((m.training ? facts(m.training) : []).map(f => [f.label, f]))), labels = [...new Set(all.flatMap(f => [...f.keys()]))]
  const rows = [...network, ...labels.map((l): Row => ({ label: l, cells: all.map((f, i) => f.get(l)?.value ?? (models[i].training ? '—' : t('未记录', 'not recorded'))), keys: all.map(f => f.get(l)?.key) }))]
  const same = (r: Row) => new Set(r.keys).size === 1
  return { differ: rows.filter(r => !same(r)), shared: rows.filter(same) }
}

const counted = (p: Protocol, i: number) => { const r = p.cells[i].rate!; return `${t(`${r.openings} 个开局`, `${r.openings} openings`)} · ${p.cells[i].sets.map(s => PURPOSE[s.purpose]).join(t('、', ', '))}` }

function strength(c: Comparison): { shared: Row[]; single: Row[] } {
  const row = (p: Protocol): Row => ({
    label: t(`${how(p)} · 对 ${p.opponent}`, `${how(p)} · vs ${p.opponent}`),
    cells: p.cells.map((x, i) => x.rate ? <><RateText value={x.rate} />{x.difference && <div className="difference"><Verdict d={x.difference} /></div>}<small>{counted(p, i)}{x.difference && (x.difference.paired ? t(`；${x.difference.openings} 个开局配对`, `; paired over ${x.difference.openings} openings`) : t('；开局集与基线不同，差值仅供参考', '; openings differ from the baseline, the difference is indicative only'))}</small></> : <span className="muted">{t('未评测', 'not evaluated')}</span>) })
  const rated = (p: Protocol) => p.cells.filter(x => x.rate).length
  const elo: Row = { label: t('Elo（无搜索）', 'Elo (no search)'), note: t('全部对局联合估计，不限于同一协议', 'estimated from all games together, not limited to one protocol'), cells: c.models.map(m => { const s = m.strengths.find(x => !x.search && !Object.keys(x.settings).length); return s?.elo ? Math.round(s.elo) : '—' }) }
  return { shared: [...c.protocols.filter(p => c.models.length === 1 || rated(p) > 1).map(row), elo], single: c.models.length > 1 ? c.protocols.filter(p => rated(p) === 1).map(row) : [] }
}

function repeats(c: Comparison): Row {
  return { label: t('重复训练', 'Repeated trainings'), note: t('仅随机种子不同；无搜索，对 D2', 'differing only in the random seed; no search, vs D2'), cells: c.models.map(m => {
    const group = c.seeds.find(g => g.models.some(x => x.model.id === m.sha256))
    if (!group) return <span className="muted">{t('无', 'none')}</span>
    return <>{group.models.map(x => <div key={x.model.id}>{t(`种子 ${x.seed}：`, `Seed ${x.seed}: `)}{x.model.id === m.sha256 ? x.model.name : <Link to={modelPath(x.model.id)}>{x.model.name}</Link>} <RateText value={x.rate} /></div>)}</>
  }) }
}

function costs(models: ModelDetail[]): Row[] {
  const data = (of: 'games' | 'positions' | 'seconds') => models.map(m => (m.training?.data ?? []).reduce((n, d) => n + (d[of] ?? 0), 0)), dash = (v: ReactNode) => v || <span className="muted">{t('未记录', 'not recorded')}</span>
  const ways = [...new Map(models.flatMap(m => m.network?.timings ?? []).map(t => [how(t), t])).values()].sort((a, b) => (a.search ?? '').localeCompare(b.search ?? '') * -1 || (a.simulations ?? 0) - (b.simulations ?? 0)).sort((a, b) => Number(!!a.search) - Number(!!b.search))
  return [
    { label: t('训练数据规模', 'Training data size'), cells: data('positions').map((p, i) => dash(p > 0 && <>{many(p, t('局面', 'positions'))}<small>{t(`${count(data('games')[i])} 局`, `${count(data('games')[i])} games`)}</small></>)) },
    { label: t('数据生成耗时', 'Data generation time'), note: t('所用全部数据集之和', 'sum over all data sets used'), cells: data('seconds').map(s => dash(s > 0 && seconds(s))) },
    { label: t('训练耗时', 'Training time'), cells: models.map(m => dash(m.training?.cost.seconds && <>{seconds(m.training.cost.seconds)}{m.training.cost.students && m.training.cost.students > 1 && <small>{t(`${m.training.cost.students} 个变体合计`, `total of ${m.training.cost.students} variants`)}</small>}</>)) },
    { label: t('训练吞吐量', 'Training throughput'), cells: models.map(m => dash(m.training?.cost.positions_per_second && t(`${count(Math.round(m.training.cost.positions_per_second))} 局面/秒`, `${count(Math.round(m.training.cost.positions_per_second))} positions/s`))) },
    ...(ways.length ? ways : [{ search: null, simulations: null }]).map((w): Row => ({ label: t(`单步推理耗时 · ${how(w)}`, `Time per move · ${how(w)}`), note: t('Dev CPU 单线程', 'Dev CPU, one thread'), cells: models.map(m => { const timing = m.network?.timings.find(x => how(x) === how(w)); return timing ? seconds(timing.ms / 1000) : <span className="muted">{t('未测量', 'not measured')}</span> }) })),
  ]
}

/** Two to five models next to each other, each against the baseline. */
export function Compare({ c, ranking, onChange }: { c: Comparison | null; ranking: Ranking; onChange(models: string[], base: string | null): void }) {
  const [text, setText] = useState('')
  const lines = [...new Map([...ranking.direct, ...ranking.search].map(p => p.model).concat(ranking.untested).map(m => [m.sha256, m])).values()], shas = c?.models.map(m => m.sha256) ?? []
  const add = (value: string) => { setText(value); const m = lines.find(x => `${x.name} · ${x.sha256.slice(0, 8)}` === value); if (m && !shas.includes(m.sha256)) { onChange([...shas, m.sha256], c?.base ?? null); setText('') } }
  const adding = shas.length < MOST && <label>{t('添加模型', 'Add model')} <input list="models" value={text} onChange={e => add(e.target.value)} placeholder={t('名称或 SHA-256', 'name or SHA-256')} /><datalist id="models">{lines.filter(m => !shas.includes(m.sha256)).map(m => <option key={m.sha256} value={`${m.name} · ${m.sha256.slice(0, 8)}`}>{m.experiment?.name}</option>)}</datalist></label>
  const top = ranking.direct.filter(p => p.enough && !Object.keys(p.settings).length).slice(0, 3).map(p => p.model)
  if (!c) return <div className="card empty"><p>{t(`选择 2–${MOST} 个模型，比较配置、数据集、同一评测协议下的胜率差、重复训练结果与成本。也可在列表或模型页中加入。`, `Choose 2–${MOST} models to compare settings, data sets, differences in win rate under the same evaluation protocol, repeated trainings and cost. Models can also be added from the list or a model page.`)}</p><div className="bar">{adding}</div>{top.length > 1 && <p><Link to={comparePath(top.map(m => m.sha256))}>{t(`比较当前无搜索排名前 ${top.length} 的模型（${top.map(m => m.name).join('、')}）`, `Compare the top ${top.length} models without search (${top.map(m => m.name).join(', ')})`)}</Link></p>}</div>
  const { differ, shared } = settings(c.models), { shared: protocols, single } = strength(c), b = shas.indexOf(c.base)
  const line = (r: Row, i: number) => <tr key={i}><th scope="row">{r.label}{r.note && <small>{r.note}</small>}</th>{r.cells.map((x, j) => <td key={j} className={`${j === b ? 'base' : ''}${r.keys && j !== b && r.keys[j] === r.keys[b] ? ' muted' : ''}`}>{x}</td>)}</tr>
  const part = (title: string, rows: Row[], note?: string) => <tbody><tr className="part"><th colSpan={shas.length + 1}>{title}{note && <small>{note}</small>}</th></tr>{rows.map(line)}</tbody>
  return <>
    <div className="bar">{adding}<span className="muted">{shas.length} / {MOST}</span></div>
    <div className="comparison"><table><thead><tr><th />{c.models.map(m => <th key={m.sha256} className={m.sha256 === c.base ? 'base' : ''}><Link to={modelPath(m.sha256)}>{m.name}</Link><small>{m.sha256.slice(0, 8)}{m.experiment && ` · ${m.experiment.name}`}</small>
      <span className="bar">{m.sha256 === c.base ? <b>{t('基线', 'Baseline')}</b> : <button onClick={() => onChange(shas, m.sha256)}>{t('设为基线', 'Make baseline')}</button>}<button aria-label={t(`移除 ${m.name}`, `Remove ${m.name}`)} onClick={() => onChange(shas.filter(s => s !== m.sha256), m.sha256 === c.base ? null : c.base)}>{t('移除', 'Remove')}</button></span></th>)}</tr></thead>
      {part(t('配置与数据集差异', 'Differences in settings and data sets'), differ.length ? differ : [{ label: '—', cells: c.models.map(() => t('一致', 'same')) }], t('灰色为与基线相同的取值', 'grey: same value as the baseline'))}
      {part(t('同一评测协议下的胜率', 'Win rates under the same evaluation protocol'), protocols, shas.length > 2 ? t(`差值为相对基线的百分点；显著性按 ${shas.length - 1} 次比较校正`, `differences in points against the baseline; significance corrected for ${shas.length - 1} comparisons`) : t('差值为相对基线的百分点', 'differences in points against the baseline'))}
      {part(t('随机种子', 'Random seeds'), [repeats(c)])}
      {part(t('成本', 'Cost'), costs(c.models))}
    </table></div>
    <p className="muted">{t('95% 区间仅包含对局抽样误差，不含随机种子差异。训练配置来自训练记录；“未记录”表示旧系统没有保存该信息。', 'The 95% intervals cover only the sampling error of the games, not differences between random seeds. Training settings come from the training records; “not recorded” means the old system did not keep that information.')}</p>
    {shared.length > 0 && <details><summary>{t(`相同配置（${shared.length} 项）`, `Same settings (${shared.length})`)}</summary><dl className="facts">{shared.map((r, i) => <div key={i}><dt>{r.label}</dt><dd>{r.cells[0]}</dd></div>)}</dl></details>}
    {single.length > 0 && <details><summary>{t(`仅单个模型评测过的协议（${single.length} 项）`, `Protocols evaluated for one model only (${single.length})`)}</summary><div className="comparison"><table><tbody>{single.map(line)}</tbody></table></div></details>}
    <h2>{t('评测覆盖', 'Evaluation coverage')}<small>{t('无搜索', 'no search')}</small></h2>
    {c.models.map(m => <Fragment key={m.sha256}><Coverage label={m.name} sets={m.strengths.find(s => !s.search && !Object.keys(s.settings).length)?.sets ?? []} /></Fragment>)}
    {c.seeds.length > 0 && <><h2>{t('随机种子差异', 'Differences between random seeds')}<small>{t('仅随机种子不同的训练，无搜索，对 Minimax D2', 'trainings that differ only in the random seed, no search, vs Minimax D2')}</small></h2>
      <div className="scrolls"><table><thead><tr><th>{t('网络', 'Network')}</th><th>{t('各种子的胜率', 'Win rate per seed')}</th><th>{t('极差（百分点）', 'Range (points)')}</th><th>{t('开局数', 'Openings')}</th></tr></thead><tbody>{c.seeds.map((g, i) => { const rates = g.models.map(m => m.rate.rate); return (
        <tr key={i}><td>{g.network}</td><td>{g.models.map((m, j) => <Fragment key={m.model.id}>{j > 0 && t('、', ', ')}<Link to={modelPath(m.model.id)}>{m.model.name}</Link> {percent(m.rate.rate)}%</Fragment>)}</td><td className="figure">{percent(Math.max(...rates) - Math.min(...rates))}</td><td className="figure">{[...new Set(g.models.map(m => m.rate.openings))].join(' / ')}</td></tr>) })}</tbody></table></div></>}
  </>
}
