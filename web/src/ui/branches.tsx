import { useState } from 'react'
import { useRevalidator } from 'react-router-dom'
import { patch, type Branch, type BranchEdit, type Evidence, type Tree } from '../api'
import { how, percent, signed } from '../text'

/** What came of a branch of the model tree: a controlled comparison, or a card that stands alone. */
export const VERDICTS = { effective: ['✓', '有效'], ineffective: ['✕', '无效'], pending: ['?', '待评测'] } as const
export const RULE = '有效：至少一个模型显著优于基线（相同对手，95% 置信水平）。无效：无显著提升。待评测：尚无可用对局。'
const MEASURED = { better: '显著提升', worse: '显著下降', unclear: '无显著差异' } as const

export const branchesOf = (tree: Tree, experiment: string) => tree.branches.filter(b => b.experiments.some(e => e.id === experiment))
/** Every route keeps its colour on all pages. */
export const colourOf = (tree: Tree, route: string) => `s${(Math.max(0, tree.routes.findIndex(r => r.id === route)) % 8) + 1}`

export function RouteTags({ tree, branches }: { tree: Tree; branches: Branch[] }) {
  return <span className="tags">{tree.routes.filter(r => branches.some(b => b.route === r.id)).map(r => <span key={r.id} className={`tag ${colourOf(tree, r.id)}`} title={r.about}>{r.title}</span>)}</span>
}

export const VerdictTag = ({ verdict }: { verdict: Branch['verdict'] }) => <span className={`judged ${verdict}`} title={RULE}><b aria-hidden="true">{VERDICTS[verdict][0]}</b> {VERDICTS[verdict][1]}</span>

/** How many branches worked, did not work, and wait for games. */
export function VerdictCounts({ branches }: { branches: Branch[] }) {
  return <span className="counts">{(Object.keys(VERDICTS) as Branch['verdict'][]).map(v => [v, branches.filter(b => b.verdict === v).length] as const).filter(([, n]) => n > 0)
    .map(([v, n]) => <span key={v} className={`judged ${v}`} title={RULE}><b aria-hidden="true">{VERDICTS[v][0]}</b> {VERDICTS[v][1]} {n}</span>)}</span>
}

const measured = (e: Evidence, title: (id: string) => string) =>
  `${title(e.card)} 对比 ${title(e.against)}：${how(e)}，对 ${e.opponent} 胜率差 ${signed(e.difference)} ±${percent(e.error)} 个百分点，${MEASURED[e.verdict]}${e.paired ? '' : '（开局集不同，合并误差估计）'}`
/** What the verdict rests on. */
export function basis(b: Branch, tree: Tree) {
  const title = (id: string) => tree.cards.find(c => c.id === id)?.title ?? id.slice(0, 8)
  return [b.stated && '判定依据：历史报告或人工标注', b.evidence && measured(b.evidence, title), !b.stated && !b.evidence && (b.verdict === 'pending' ? '尚无可用对局' : '判定依据：历史报告')].filter(Boolean).join('。')
}

function Edit({ b, onDone }: { b: Branch; onDone(): void }) {
  const [draft, setDraft] = useState<BranchEdit>({ conclusion: b.conclusion }), [problem, setProblem] = useState('')
  const { revalidate } = useRevalidator()
  const save = async () => {
    try { await patch(`branches/${encodeURIComponent(b.id)}`, draft); await revalidate(); onDone() } catch (e) { setProblem(`保存失败：${(e as Error).message}`) }
  }
  return (
    <form className="note" onSubmit={e => { e.preventDefault(); void save() }}>
      <label>判定 <select value={draft.verdict === undefined ? 'same' : draft.verdict ?? 'auto'} onChange={e => { const { verdict: _, ...rest } = draft, v = e.target.value; setDraft(v === 'same' ? rest : { ...rest, verdict: v === 'auto' ? null : v as Branch['verdict'] }) }}>
        <option value="same">保持不变</option><option value="auto">按对局结果自动判定</option>{Object.entries(VERDICTS).map(([id, [, name]]) => <option key={id} value={id}>{name}</option>)}</select></label>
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
        <div className="line"><b>{b.title}</b><VerdictTag verdict={b.verdict} /><button className="plain" aria-label={`编辑 ${b.title} 的结论`} onClick={() => setEditing(editing === b.id ? null : b.id)}>编辑</button></div>
        {editing === b.id ? <Edit b={b} onDone={() => setEditing(null)} /> : <>{b.conclusion && <p>{b.conclusion}</p>}<small>{basis(b, tree)}</small></>}
      </li>))}</ul>
  )
}
