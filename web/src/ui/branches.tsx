import { Fragment, useState, type ReactNode } from 'react'
import { Link, useRevalidator } from 'react-router-dom'
import { patch, type Branch, type BranchEdit, type Changed, type Evidence, type Tree } from '../api'
import { how, interval, PURPOSE, signed } from '../text'
import { comparePath, Coverage, modelPath } from './parts'

/** What the games say about a branch of the model tree: a controlled comparison, or a card that stands alone. */
export const VERDICTS = { improved: ['▲', '显著提升'], degraded: ['▼', '显著退化'], equivalent: ['＝', '基本等效'], unclear: ['～', '证据不足'], untested: ['?', '未对照评测'] } as const
/** What was decided about it, which is a different question. */
export const DECISIONS = { adopted: '已采用', stopped: '已停止', open: '待定' } as const
export const RULE = '统计结论：相同对手、相同推理方式下与基线的胜率差，95% 置信水平。显著提升：至少一个模型显著优于基线（按比较次数校正）；显著退化：全部模型显著劣于基线；基本等效：95% 区间完全位于 ±3 个百分点内；证据不足：以上均无法确认；未对照评测：与基线无可比对局。'
const DECISION = '研究决策与统计结论相互独立。已采用：后续训练使用了该树枝的模型，或其模型为当前最优；已停止：后续工作未采用；待定：尚无后续工作。'
const MEASURED = { better: 'improved', worse: 'degraded', equivalent: 'equivalent', unclear: 'unclear' } as const

export const branchesOf = (tree: Tree, experiment: string) => tree.branches.filter(b => b.experiments.some(e => e.id === experiment))
/** Every route keeps its colour on all pages. */
export const colourOf = (tree: Tree, route: string) => `s${(Math.max(0, tree.routes.findIndex(r => r.id === route)) % 8) + 1}`

export function RouteTags({ tree, branches }: { tree: Tree; branches: Branch[] }) {
  return <span className="tags">{tree.routes.filter(r => branches.some(b => b.route === r.id)).map(r => <span key={r.id} className={`tag ${colourOf(tree, r.id)}`} title={r.about}>{r.title}</span>)}</span>
}

export const VerdictTag = ({ verdict }: { verdict: Branch['verdict'] }) => <span className={`judged ${verdict}`} title={RULE}><b aria-hidden="true">{VERDICTS[verdict][0]}</b> {VERDICTS[verdict][1]}</span>
export const DecisionTag = ({ b }: { b: Branch }) => <span className={`decided ${b.decision}`} title={`${DECISION}${b.decided ? '（人工标注）' : '（按后续训练记录自动推断）'}`}>{DECISIONS[b.decision]}</span>

/** How many branches have which verdict. */
export function VerdictCounts({ branches }: { branches: Branch[] }) {
  return <span className="counts">{(Object.keys(VERDICTS) as Branch['verdict'][]).map(v => [v, branches.filter(b => b.verdict === v).length] as const).filter(([, n]) => n > 0)
    .map(([v, n]) => <span key={v} className={`judged ${v}`} title={RULE}><b aria-hidden="true">{VERDICTS[v][0]}</b> {VERDICTS[v][1]} {n}</span>)}</span>
}

const WHAT: Record<string, string> = {
  network: '网络', planes: '输入平面', value: '价值头', data: '数据集', method: '训练范式', start: '初始化方式', parent: '初始权重', teacher: '教师', trains: '训练模块', targets: '监督目标', loss: '损失函数', optimizer: '优化器', lr: '学习率', schedule: '学习率调度',
  batch: '批大小', epochs: '训练轮数', updates: '更新步数', weight_decay: '权重衰减', value_weight: '价值损失权重', discount: '折扣因子', reward: '奖励函数', reflections: '数据增强', average: '权重 EMA', focus: '采样策略', kept: '模型选择', seed: '随机种子',
}
/** These follow from the other changes, or are luck. */
const MINOR = new Set(['updates', 'kept', 'seed'])
const told = (c: Changed) => `${WHAT[c.what] ?? c.what}${c.what === 'data' ? `${c.after ? ` +${c.after}` : ''}${c.before ? ` −${c.before}` : ''}` : c.before || c.after ? ` ${c.before ?? '无'} → ${c.after ?? '无'}` : ''}`

function Changes({ e }: { e: Evidence }) {
  if (!e.changes) return <small>变更：训练配置未记录</small>
  const order = [...e.changes].sort((a, b) => Number(MINOR.has(a.what)) - Number(MINOR.has(b.what))), all = order.map(told)
  if (!all.length) return <small>变更：已记录的配置一致</small>
  return <small title={all.join('\n')}>变更：{all.slice(0, 3).join('；')}{all.length > 3 && ` 等 ${all.length} 项`}</small>
}

/** What the verdict rests on: the baseline, what was changed, the difference with its interval, the number of openings, and how it was played. */
export function Findings({ b, tree }: { b: Branch; tree: Tree }) {
  const card = (id: string) => tree.cards.find(c => c.id === id), title = (id: string): ReactNode => { const c = card(id); return c?.model ? <Link to={modelPath(c.model.sha256)}>{c.title}</Link> : c?.title ?? id.slice(0, 8) }
  const groups = new Map<string, Evidence[]>()
  for (const e of b.evidence) { const key = JSON.stringify([e.against, e.opponent, e.search, e.simulations, e.sets]); groups.set(key, [...(groups.get(key) ?? []), e]) }
  const lead = b.evidence[0], models = [...new Set(b.evidence.flatMap(e => [e.against, e.card]))].slice(0, 5)
  const covered = lead && card(lead.card)?.results.find(r => r.search === lead.search && r.simulations === lead.simulations)
  const many = b.evidence.some(e => (e.changes ?? []).filter(c => !MINOR.has(c.what)).length > 1)
  return (
    <div className="findings">
      {[...groups.values()].map(rows => <Fragment key={rows[0].card}>
        <p className="protocol">基线 {title(rows[0].against)} · {how(rows[0])} · 对 Minimax {rows[0].opponent} · {rows[0].sets.map(s => PURPOSE[s]).join('、')}</p>
        <table><thead><tr><th>模型</th><th>胜率差与 95% 区间</th><th>开局数</th><th>检验结果</th></tr></thead>
          <tbody>{rows.map(e => <Fragment key={e.card}><tr><td>{title(e.card)}</td><td className="figure">{signed(e.difference)}<small>{interval(e)}</small></td>
            <td className="figure">{e.openings}<small>{e.paired ? '配对' : '开局集不同'}</small></td><td><VerdictTag verdict={MEASURED[e.verdict]} /></td></tr><tr className="changes"><td colSpan={4}><Changes e={e} /></td></tr></Fragment>)}</tbody></table></Fragment>)}
      <small>{[b.stated && `结论来自历史报告或人工标注${lead ? '，上表为现有对局的检验结果' : '，无可比对局'}`, !b.stated && !lead && '与基线无可比对局', b.evidence.length > 1 && `显著性按 ${b.evidence.length} 次比较校正（Bonferroni），区间未校正`,
        many && '多项配置同时变更，差异无法归因于单一因素'].filter(Boolean).join('。')}</small>
      {covered && <Coverage sets={covered.sets} label={`${card(lead.card)!.title}（${how(lead)}）评测覆盖`} />}
      {models.length > 1 && <small><Link to={comparePath(models, lead.against)}>在对比页中查看</Link></small>}
    </div>
  )
}

/** How much two trainings with the same settings differ, next to what the interval of one result covers. */
export function SeedNote({ tree }: { tree: Tree }) {
  const groups = tree.seeds.filter(g => Math.min(...g.models.map(m => m.rate.openings)) >= 200)
  if (!groups.length) return <p className="muted">区间仅包含对局抽样误差，不含随机种子差异；尚无样本充足的重复训练。</p>
  const points = (x: number) => (100 * x).toFixed(1), rates = (g: (typeof groups)[0]) => g.models.map(m => m.rate.rate)
  return <p className="muted">误差来源：区间仅包含对局抽样误差，不含随机种子差异。仅随机种子不同的重复训练（无搜索，对 D2）：{groups.map(g => `${g.models.map(m => `${m.model.name} ${points(m.rate.rate)}%`).join(' / ')}，相差 ${points(Math.max(...rates(g)) - Math.min(...rates(g)))} 个百分点`).join('；')}。小于该量级的差异不宜单独作为结论。</p>
}

function Edit({ b, onDone }: { b: Branch; onDone(): void }) {
  const [draft, setDraft] = useState<BranchEdit>({ conclusion: b.conclusion }), [problem, setProblem] = useState('')
  const { revalidate } = useRevalidator()
  const save = async () => {
    try { await patch(`branches/${encodeURIComponent(b.id)}`, draft); await revalidate(); onDone() } catch (e) { setProblem(`保存失败：${(e as Error).message}`) }
  }
  const choice = (key: 'verdict' | 'decision', label: string, automatic: string, options: [string, string][]) => (
    <label>{label} <select value={draft[key] === undefined ? 'same' : draft[key] ?? 'auto'} onChange={e => { const { [key]: _, ...rest } = draft, v = e.target.value; setDraft(v === 'same' ? rest : { ...rest, [key]: v === 'auto' ? null : v } as BranchEdit) }}>
      <option value="same">保持不变</option><option value="auto">{automatic}</option>{options.map(([id, name]) => <option key={id} value={id}>{name}</option>)}</select></label>)
  return (
    <form className="note" onSubmit={e => { e.preventDefault(); void save() }}>
      {choice('verdict', '统计结论', '按对局结果自动判定', Object.entries(VERDICTS).map(([id, [, name]]) => [id, name]))}
      {choice('decision', '研究决策', '按后续训练自动推断', Object.entries(DECISIONS))}
      <label>结论<textarea rows={3} value={draft.conclusion ?? ''} onChange={e => setDraft({ ...draft, conclusion: e.target.value })} /></label>
      <div className="bar"><button type="submit">保存</button><button type="button" onClick={onDone}>取消</button></div>
      {problem && <p className="error" role="alert">{problem}</p>}
    </form>
  )
}

/** The conclusion of every branch, with what it rests on; the chosen one stands out. */
export function Conclusions({ tree, branches, chosen }: { tree: Tree; branches: Branch[]; chosen: string | null }) {
  const [editing, setEditing] = useState<string | null>(null)
  return (
    <ul className="conclusions">{branches.map(b => (
      <li key={b.id} id={`branch-${b.id}`} className={`${colourOf(tree, b.route)}${chosen === b.id ? ' chosen' : ''}`}>
        <div className="line"><b>{b.title}</b><VerdictTag verdict={b.verdict} /><DecisionTag b={b} /><button className="plain" aria-label={`编辑 ${b.title} 的结论`} onClick={() => setEditing(editing === b.id ? null : b.id)}>编辑</button></div>
        {editing === b.id ? <Edit b={b} onDone={() => setEditing(null)} /> : <>{b.conclusion && <p>{b.conclusion}</p>}<Findings b={b} tree={tree} /></>}
      </li>))}</ul>
  )
}
