import { Fragment, useState, type ReactNode } from 'react'
import { Link, useRevalidator } from 'react-router-dom'
import { patch, type Branch, type BranchEdit, type Changed, type Evidence, type Tree } from '../api'
import { t } from '../lang'
import { how, interval, PURPOSE, signed } from '../text'
import { comparePath, Coverage, modelPath } from './parts'

/** What the games say about a branch of the model tree: a controlled comparison, or a card that stands alone. */
export const VERDICTS: Record<Branch['verdict'], readonly [string, string]> = t(
  { improved: ['▲', '显著提升'], degraded: ['▼', '显著退化'], equivalent: ['＝', '基本等效'], unclear: ['～', '证据不足'], untested: ['?', '未对照评测'] },
  { improved: ['▲', 'improved'], degraded: ['▼', 'degraded'], equivalent: ['＝', 'equivalent'], unclear: ['～', 'unclear'], untested: ['?', 'untested'] })
/** What was decided about it, which is a different question. */
export const DECISIONS: Record<Branch['decision'], string> = t({ adopted: '已采用', stopped: '已停止', open: '待定' }, { adopted: 'adopted', stopped: 'stopped', open: 'open' })
export const RULE = t('统计结论：相同对手、相同推理方式下与基线的胜率差，95% 置信水平。显著提升：至少一个模型显著优于基线（按比较次数校正）；显著退化：全部模型显著劣于基线；基本等效：95% 区间完全位于 ±3 个百分点内；证据不足：以上均无法确认；未对照评测：与基线无可比对局。',
  'Verdict: the difference in win rate to the baseline, against the same opponent and with the same way of playing, at 95% confidence. Improved: at least one model is clearly better than the baseline (corrected for the number of comparisons); degraded: all models are clearly worse than the baseline; equivalent: the whole 95% interval lies within ±3 points; unclear: none of these can be confirmed; untested: no games comparable with the baseline.')
const DECISION = t('研究决策与统计结论相互独立。已采用：后续训练使用了该树枝的模型，或其模型为当前最优；已停止：后续工作未采用；待定：尚无后续工作。',
  'The research decision is independent of the verdict. Adopted: later training used a model of this branch, or one of its models is the current best; stopped: later work did not use it; open: no later work yet.')
const MEASURED = { better: 'improved', worse: 'degraded', equivalent: 'equivalent', unclear: 'unclear' } as const

export const branchesOf = (tree: Tree, experiment: string) => tree.branches.filter(b => b.experiments.some(e => e.id === experiment))
/** Every route keeps its colour on all pages. */
export const colourOf = (tree: Tree, route: string) => `s${(Math.max(0, tree.routes.findIndex(r => r.id === route)) % 8) + 1}`

export function RouteTags({ tree, branches }: { tree: Tree; branches: Branch[] }) {
  return <span className="tags">{tree.routes.filter(r => branches.some(b => b.route === r.id)).map(r => <span key={r.id} className={`tag ${colourOf(tree, r.id)}`} title={r.about}>{r.title}</span>)}</span>
}

export const VerdictTag = ({ verdict }: { verdict: Branch['verdict'] }) => <span className={`judged ${verdict}`} title={RULE}><b aria-hidden="true">{VERDICTS[verdict][0]}</b> {VERDICTS[verdict][1]}</span>
export const DecisionTag = ({ b }: { b: Branch }) => <span className={`decided ${b.decision}`} title={`${DECISION}${b.decided ? t('（人工标注）', ' (set by a person)') : t('（按后续训练记录自动推断）', ' (inferred from the later training records)')}`}>{DECISIONS[b.decision]}</span>

/** How many branches have which verdict. */
export function VerdictCounts({ branches }: { branches: Branch[] }) {
  return <span className="counts">{(Object.keys(VERDICTS) as Branch['verdict'][]).map(v => [v, branches.filter(b => b.verdict === v).length] as const).filter(([, n]) => n > 0)
    .map(([v, n]) => <span key={v} className={`judged ${v}`} title={RULE}><b aria-hidden="true">{VERDICTS[v][0]}</b> {VERDICTS[v][1]} {n}</span>)}</span>
}

const WHAT: Record<string, string> = t({
  network: '网络', planes: '输入平面', value: '价值头', data: '数据集', method: '训练范式', start: '初始化方式', parent: '初始权重', teacher: '教师', trains: '训练模块', targets: '监督目标', loss: '损失函数', optimizer: '优化器', lr: '学习率', schedule: '学习率调度',
  batch: '批大小', epochs: '训练轮数', updates: '更新步数', weight_decay: '权重衰减', value_weight: '价值损失权重', discount: '折扣因子', reward: '奖励函数', reflections: '数据增强', average: '权重 EMA', focus: '采样策略', kept: '模型选择', seed: '随机种子',
}, {
  network: 'network', planes: 'input planes', value: 'value head', data: 'data sets', method: 'training method', start: 'initialization', parent: 'initial weights', teacher: 'teacher', trains: 'trained part', targets: 'supervised targets', loss: 'loss function', optimizer: 'optimizer', lr: 'learning rate', schedule: 'learning-rate schedule',
  batch: 'batch size', epochs: 'epochs', updates: 'updates', weight_decay: 'weight decay', value_weight: 'value loss weight', discount: 'discount factor', reward: 'reward function', reflections: 'data augmentation', average: 'weight EMA', focus: 'sampling strategy', kept: 'model selection', seed: 'random seed',
})
/** These follow from the other changes, or are luck. */
const MINOR = new Set(['updates', 'kept', 'seed'])
const told = (c: Changed) => `${WHAT[c.what] ?? c.what}${c.what === 'data' ? `${c.after ? ` +${c.after}` : ''}${c.before ? ` −${c.before}` : ''}` : c.before || c.after ? ` ${c.before ?? t('无', 'none')} → ${c.after ?? t('无', 'none')}` : ''}`

function Changes({ e }: { e: Evidence }) {
  if (!e.changes) return <small>{t('变更：训练配置未记录', 'Changes: training configuration not recorded')}</small>
  const order = [...e.changes].sort((a, b) => Number(MINOR.has(a.what)) - Number(MINOR.has(b.what))), all = order.map(told)
  if (!all.length) return <small>{t('变更：已记录的配置一致', 'Changes: the recorded configurations are the same')}</small>
  return <small title={all.join('\n')}>{t('变更：', 'Changes: ')}{all.slice(0, 3).join(t('；', '; '))}{all.length > 3 && t(` 等 ${all.length} 项`, ` and more (${all.length} in all)`)}</small>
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
        <p className="protocol">{t('基线', 'Baseline')} {title(rows[0].against)} · {how(rows[0])} · {t('对', 'vs')} Minimax {rows[0].opponent} · {rows[0].sets.map(s => PURPOSE[s]).join(t('、', ', '))}</p>
        <table><thead><tr><th>{t('模型', 'Model')}</th><th>{t('胜率差与 95% 区间', 'Win-rate difference and 95% interval')}</th><th>{t('开局数', 'Openings')}</th><th>{t('检验结果', 'Test result')}</th></tr></thead>
          <tbody>{rows.map(e => <Fragment key={e.card}><tr><td>{title(e.card)}</td><td className="figure">{signed(e.difference)}<small>{interval(e)}</small></td>
            <td className="figure">{e.openings}<small>{e.paired ? t('配对', 'paired') : t('开局集不同', 'different opening sets')}</small></td><td><VerdictTag verdict={MEASURED[e.verdict]} /></td></tr><tr className="changes"><td colSpan={4}><Changes e={e} /></td></tr></Fragment>)}</tbody></table></Fragment>)}
      <small>{[b.stated && t(`结论来自历史报告或人工标注${lead ? '，上表为现有对局的检验结果' : '，无可比对局'}`, `The verdict comes from a past report or a person${lead ? '; the table shows the test on the existing games' : '; there are no comparable games'}`),
        !b.stated && !lead && t('与基线无可比对局', 'No games comparable with the baseline'), b.evidence.length > 1 && t(`显著性按 ${b.evidence.length} 次比较校正（Bonferroni），区间未校正`, `Significance corrected for ${b.evidence.length} comparisons (Bonferroni); intervals are not corrected`),
        many && t('多项配置同时变更，差异无法归因于单一因素', 'Several settings changed at once, so the difference cannot be attributed to a single cause')].filter(Boolean).join(t('。', '. '))}</small>
      {covered && <Coverage sets={covered.sets} label={t(`${card(lead.card)!.title}（${how(lead)}）评测覆盖`, `Evaluation coverage of ${card(lead.card)!.title} (${how(lead)})`)} />}
      {models.length > 1 && <small><Link to={comparePath(models, lead.against)}>{t('在对比页中查看', 'View on the comparison page')}</Link></small>}
    </div>
  )
}

/** How much two trainings with the same settings differ, next to what the interval of one result covers. */
export function SeedNote({ tree }: { tree: Tree }) {
  const groups = tree.seeds.filter(g => Math.min(...g.models.map(m => m.rate.openings)) >= 200)
  if (!groups.length) return <p className="muted">{t('区间仅包含对局抽样误差，不含随机种子差异；尚无样本充足的重复训练。', 'The intervals cover only the sampling error of the games, not the differences between random seeds; there are no repeated trainings with enough games yet.')}</p>
  const points = (x: number) => (100 * x).toFixed(1), rates = (g: (typeof groups)[0]) => g.models.map(m => m.rate.rate)
  const listed = groups.map(g => t(`${g.models.map(m => `${m.model.name} ${points(m.rate.rate)}%`).join(' / ')}，相差 ${points(Math.max(...rates(g)) - Math.min(...rates(g)))} 个百分点`,
    `${g.models.map(m => `${m.model.name} ${points(m.rate.rate)}%`).join(' / ')}, ${points(Math.max(...rates(g)) - Math.min(...rates(g)))} points apart`)).join(t('；', '; '))
  return <p className="muted">{t(<>误差来源：区间仅包含对局抽样误差，不含随机种子差异。仅随机种子不同的重复训练（无搜索，对 D2）：{listed}。小于该量级的差异不宜单独作为结论。</>,
    <>Sources of error: the intervals cover only the sampling error of the games, not the differences between random seeds. Repeated trainings that differ only in the random seed (no search, vs D2): {listed}. A difference smaller than this should not be a conclusion on its own.</>)}</p>
}

function Edit({ b, onDone }: { b: Branch; onDone(): void }) {
  const [draft, setDraft] = useState<BranchEdit>({ conclusion: b.texts.conclusion ?? null, conclusion_en: b.texts.conclusion_en ?? null }), [problem, setProblem] = useState('')
  const { revalidate } = useRevalidator()
  const save = async () => {
    try { await patch(`branches/${encodeURIComponent(b.id)}`, draft); await revalidate(); onDone() } catch (e) { setProblem(t(`保存失败：${(e as Error).message}`, `Could not save: ${(e as Error).message}`)) }
  }
  const choice = (key: 'verdict' | 'decision', label: string, automatic: string, options: [string, string][]) => (
    <label>{label} <select value={draft[key] === undefined ? 'same' : draft[key] ?? 'auto'} onChange={e => { const { [key]: _, ...rest } = draft, v = e.target.value; setDraft(v === 'same' ? rest : { ...rest, [key]: v === 'auto' ? null : v } as BranchEdit) }}>
      <option value="same">{t('保持不变', 'Keep as it is')}</option><option value="auto">{automatic}</option>{options.map(([id, name]) => <option key={id} value={id}>{name}</option>)}</select></label>)
  return (
    <form className="note" onSubmit={e => { e.preventDefault(); void save() }}>
      {choice('verdict', t('统计结论', 'Verdict'), t('按对局结果自动判定', 'Decide from the games'), Object.entries(VERDICTS).map(([id, [, name]]) => [id, name]))}
      {choice('decision', t('研究决策', 'Decision'), t('按后续训练自动推断', 'Infer from later training'), Object.entries(DECISIONS))}
      <label>{t('结论（中文）', 'Conclusion (Chinese)')}<textarea rows={3} lang="zh-CN" value={draft.conclusion ?? ''} onChange={e => setDraft({ ...draft, conclusion: e.target.value })} /></label>
      <label>{t('结论（英文）', 'Conclusion (English)')}<textarea rows={3} lang="en" value={draft.conclusion_en ?? ''} onChange={e => setDraft({ ...draft, conclusion_en: e.target.value })} /></label>
      <div className="bar"><button type="submit">{t('保存', 'Save')}</button><button type="button" onClick={onDone}>{t('取消', 'Cancel')}</button></div>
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
        <div className="line"><b>{b.title}</b><VerdictTag verdict={b.verdict} /><DecisionTag b={b} /><button className="plain" aria-label={t(`编辑 ${b.title} 的结论`, `Edit the conclusion of ${b.title}`)} onClick={() => setEditing(editing === b.id ? null : b.id)}>{t('编辑', 'Edit')}</button></div>
        {editing === b.id ? <Edit b={b} onDone={() => setEditing(null)} /> : <>{b.conclusion && <p>{b.conclusion}</p>}<Findings b={b} tree={tree} /></>}
      </li>))}</ul>
  )
}
