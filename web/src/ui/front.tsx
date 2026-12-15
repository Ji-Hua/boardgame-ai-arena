import { Link } from 'react-router-dom'
import type { Branch, GoalHit, Tree } from '../api'
import { t } from '../lang'
import { count, how, percent, time } from '../text'
import { colourOf, DecisionTag, VerdictTag } from './branches'
import { experimentPath, modelPath } from './parts'

/** Where a card is in the model tree. */
export const treePath = (card: string) => `/models?view=tree&model=${encodeURIComponent(card)}`
/** The address of a branch in the tree: its first card, with the branch shown. */
export const branchPath = (b: Branch) => treePath(b.cards[b.cards.length - 1])

const Hit = ({ h, tree }: { h: GoalHit; tree: Tree }) => {
  const c = tree.cards.find(x => x.id === h.card)
  return <><Link to={treePath(h.card)}>{c?.title ?? h.model.name}</Link> <small className="code"><Link to={modelPath(h.model.id)}>{h.model.name}</Link></small>
    <span className="muted"> · {how(h)} · {t(`${count(h.wins)} / ${count(h.games)} 局`, `${count(h.wins)} / ${count(h.games)} games`)} = <b className="figure">{percent(h.rate)}%</b>
      {h.ms !== null && t(` · 每步 ${Math.round(h.ms)} 毫秒`, ` · ${Math.round(h.ms)} ms a move`)} · {time(h.when)}</span></>
}

/** The goals of the project and the node of the tree that first crossed each. */
export function Goals({ tree }: { tree: Tree }) {
  return (
    <div className="cards goals">{tree.goals.map(g => (
      <section key={g.id} className={`card goal${g.first ? ' reached' : ''}`}>
        <h3>{g.first ? '✓ ' : ''}{g.title}</h3>
        <p className="muted">{g.about}{g.limit !== null && t(`（D3 每步 ${Math.round(g.limit)} 毫秒）`, ` (D3: ${Math.round(g.limit)} ms a move)`)}</p>
        {g.first ? <p>{t('首次达成：', 'First reached by ')}<Hit h={g.first} tree={tree} /></p> : <p>{t('尚未达成。', 'Not reached yet.')}</p>}
        {g.best && g.best.player !== g.first?.player && <p>{t('目前最好：', 'Best so far: ')}<Hit h={g.best} tree={tree} /></p>}
        {g.reached > 1 && <p className="muted">{t(`共 ${g.reached} 个节点达成`, `${g.reached} nodes have reached it`)}</p>}
      </section>))}
    </div>
  )
}

/** One branch in a line: what it asked, what the games say, what was decided, where it was done. */
export function BranchLine({ b, tree }: { b: Branch; tree: Tree }) {
  const route = tree.routes.find(r => r.id === b.route)
  return (
    <li className="branch-line">
      <p className="line"><span className={`tag ${colourOf(tree, b.route)}`}>{route?.title}</span><Link to={branchPath(b)}><b>{b.title}</b></Link><VerdictTag verdict={b.verdict} /><DecisionTag b={b} /><small className="muted">{time(b.when)}</small></p>
      {b.conclusion && <p>{b.conclusion}</p>}
      {b.experiments.length > 0 && <p className="muted">{t('实验：', 'Experiment: ')}{b.experiments.map((e, i) => <span key={e.id}>{i > 0 && t('、', ', ')}<Link to={experimentPath(e.id)}>{e.name}</Link></span>)}</p>}
    </li>
  )
}
