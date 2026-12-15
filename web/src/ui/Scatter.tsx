import { useMemo, useState } from 'react'
import { Link } from 'react-router-dom'
import type { Point, Points, Tree, TreeCard } from '../api'
import { count, how, many, millions, seconds } from '../text'
import { colourOf, VerdictTag } from './branches'
import { branchPath, treePath } from './front'
import { modelPath } from './parts'
import { MODES, type Mode } from './Tree'
import { t } from '../lang'

type Dot = Point & { order: number | null; when: number | null }
const day = (s: number) => { const d = new Date(s * 1000); return `${d.getMonth() + 1}-${String(d.getDate()).padStart(2, '0')}` }

/** What the points can be drawn against. Apart from the order of training, they span several powers of ten: those axes are logarithmic. */
export const AXES = {
  order: { title: t('训练顺序', 'Order of training'), short: (v: number) => String(Math.round(v)), of: (p: Dot) => p.order, log: false },
  parameters: { title: t('参数量', 'Parameters'), short: millions, of: (p: Dot) => p.parameters, log: true },
  simulations: { title: t('每步模拟次数', 'Simulations per move'), short: (v: number) => (v < 50 ? t('无搜索', 'no search') : String(Math.round(v))), of: (p: Dot) => (p.search ? p.simulations : 25), log: true },
  ms: { title: t('单步推理耗时', 'Time per move'), short: (v: number) => (v >= 1000 ? `${Number((v / 1000).toPrecision(2))} ${t('秒', 's')}` : `${Number(v.toPrecision(2))} ${t('毫秒', 'ms')}`), of: (p: Dot) => p.ms, log: true },
  positions: { title: t('训练局面数', 'Training positions'), short: millions, of: (p: Dot) => p.positions, log: true },
  seconds: { title: t('训练耗时', 'Training time'), short: seconds, of: (p: Dot) => p.seconds, log: true },
} as const
export type Axis = keyof typeof AXES
/** The ways of playing a point can stand for: one of the tree's, or all of them at once. */
export type Way = Mode | 'all'
const W = 1000, H = 540, LEFT = 52, RIGHT = 130, TOP = 18, BOTTOM = 34

function ticks(axis: Axis, low: number, high: number) {
  if (axis === 'simulations') return [25, 50, 100, 200, 400, 800].filter(v => v >= low && v <= high)
  const all = []
  for (let e = Math.floor(Math.log10(low)); e <= Math.ceil(Math.log10(high)); e++) for (const k of [1, 2, 5]) all.push(k * 10 ** e)
  const inside = all.filter(v => v >= low && v <= high)
  return inside.length > 9 ? inside.filter(v => /^1/.test(String(Number(v.toPrecision(1))).replace(/^0\.0*/, ''))) : inside
}

/** The cards a chosen card came from and those that came from it. */
function lineOf(tree: Tree, chosen: string | null) {
  const by = new Map(tree.cards.map(c => [c.id, c]))
  if (!chosen || !by.has(chosen)) return null
  const found = new Set([chosen])
  for (let c = by.get(chosen); c?.parent && !found.has(c.parent); c = by.get(c.parent)) found.add(c.parent)
  const below = (id: string) => { for (const c of tree.cards) if (c.parent === id && !found.has(c.id)) { found.add(c.id); below(c.id) } }
  below(chosen)
  return found
}

/** A slice of the model tree: every node is a point at its strength, joined to the node it came from by a line that shows the gain.
 *  The colour is the line of work; the main line is gold. The chosen node is shared with the tree. */
export function Scatter({ data, tree, axis, way, route, chosen, experiment, onAxis, onWay, onRoute, onChoose }: {
  data: Points; tree: Tree; axis: Axis; way: Way; route: string; chosen: string | null; experiment: string | null
  onAxis(a: Axis): void; onWay(w: Way): void; onRoute(r: string): void; onChoose(card: string | null): void
}) {
  const [at, setAt] = useState<Dot | null>(null)
  const by = useMemo(() => new Map(tree.cards.map(c => [c.id, c])), [tree])
  const order = useMemo(() => new Map([...tree.cards].sort((a, b) => a.when - b.when).map((c, i) => [c.id, i + 1])), [tree])
  const dots: Dot[] = useMemo(() => data.points.map(p => ({ ...p, order: order.get(p.card) ?? null, when: by.get(p.card)?.when ?? null })), [data, order, by])
  const a = AXES[axis]
  // One point for every card in one way of playing: its own model, or else its strongest variant.
  const chosenWay = MODES.find(m => m[0] === way)
  const inWay = way === 'all' ? dots : dots.filter(p => p.search === chosenWay![2] && (p.simulations ?? null) === chosenWay![3])
  const perCard = new Map<string, Dot>()
  if (way !== 'all') for (const p of inWay) { const had = perCard.get(p.card); if (!had || (p.model.id === p.card) > (had.model.id === had.card) || (p.model.id === p.card) === (had.model.id === had.card) && p.elo > had.elo) perCard.set(p.card, p) }
  const candidates = way === 'all' ? inWay : [...perCard.values()]
  const shown = candidates.filter(p => a.of(p))
  const missing = candidates.length - shown.length
  const xs = shown.map(a.of) as number[], fixed = axis === 'ms' ? data.opponents.filter(o => o.ms) : []
  const span = a.log ? [Math.min(...xs, ...fixed.map(o => o.ms!)) / 1.25, Math.max(...xs, ...fixed.map(o => o.ms!)) * 1.25] : [Math.min(...xs) - 2, Math.max(...xs) + 2]
  const [x0, x1] = span, ys = shown.map(p => p.elo)
  const [y0, y1] = [Math.floor(Math.min(...ys, 1400) / 100) * 100, Math.ceil(Math.max(...ys) / 100) * 100]
  const x = (v: number) => LEFT + (a.log ? Math.log(v / x0) / Math.log(x1 / x0) : (v - x0) / (x1 - x0)) * (W - LEFT - RIGHT), y = (v: number) => TOP + (1 - (v - y0) / (y1 - y0)) * (H - TOP - BOTTOM)

  // The edges of the tree: from the nearest card above that has a point. A dashed edge passes over cards without one.
  // The gain does not depend on the axis: it is found among all the points of this way of playing, and drawn where both ends are.
  const main = new Set(tree.main), placed = new Map(candidates.map(p => [p.card, p])), drawn = new Set(shown)
  const links = way === 'all' ? [] : candidates.flatMap(p => {
    let c = by.get(p.card), steps = 0
    for (c = c?.parent ? by.get(c.parent) : undefined, steps = 1; c && !placed.has(c.id) && steps < 30; c = c.parent ? by.get(c.parent) : undefined) steps++
    const from = c && placed.get(c.id)
    return from ? [{ from, to: p, skipped: steps > 1, main: main.has(p.card) && main.has(from.card), gain: p.elo - from.elo }] : []
  })
  const source = new Map(links.map(e => [e.to.card, e])), edges = links.filter(e => drawn.has(e.from) && drawn.has(e.to))
  // The same model with more and more search is one line, when all ways of playing are shown.
  const searches = new Map<string, Dot[]>()
  if (way === 'all' && (axis === 'simulations' || axis === 'ms')) for (const p of shown) if (p.search) { const key = `${p.model.id}|${p.search}`; searches.set(key, [...(searches.get(key) ?? []), p]) }
  const paths = [...searches].map(([key, ps]) => {
    const start = shown.find(p => p.model.id === ps[0].model.id && !p.search)
    return { key, card: ps[0].card, points: [...(start ? [start] : []), ...ps].sort((p, q) => a.of(p)! - a.of(q)!) }
  }).filter(l => l.points.length > 1)

  const line = useMemo(() => lineOf(tree, chosen), [tree, chosen])
  const mine = useMemo(() => (experiment ? new Set(tree.branches.filter(b => b.experiments.some(e => e.id === experiment)).flatMap(b => b.cards)) : null), [tree, experiment])
  const lit = line ?? mine
  const dim = (card: string) => (route && by.get(card)?.route !== route) || (lit !== null && !lit.has(card))
  const colour = (card: string) => colourOf(tree, by.get(card)?.route ?? 'other')
  const name = (p: Dot) => by.get(p.card)?.title ?? p.model.name
  // Names for the chosen node and the main line (or the chosen line), the most important first; one that would cover another is left out.
  const wanted = shown.filter(p => p.card === chosen || (way !== 'all' && (lit ? lit.has(p.card) : main.has(p.card))))
    .sort((p, q) => Number(q.card === chosen) - Number(p.card === chosen) || q.elo - p.elo)
  const labelled: Dot[] = []
  for (const p of wanted) if (!labelled.some(q => Math.abs(y(q.elo) - y(p.elo)) < 16 && Math.abs(x(a.of(q)!) - x(a.of(p)!)) < 120)) labelled.push(p)
  const card = chosen ? by.get(chosen) : undefined
  const ticksX = a.log ? ticks(axis, x0, x1) : [...new Map(shown.filter(p => p.when).sort((p, q) => p.order! - q.order!).map(p => [day(p.when!), p.order!])).entries()].filter((_, i, all) => i % Math.ceil(all.length / 10) === 0).map(([label, v]) => ({ label, v }))
  return (
    <div>
      <div className="bar">
        <span className="muted">{t('推理方式', 'Way of playing')}</span>{[...MODES.map(m => [m[0], m[1]] as const), ['all', t('全部', 'All')] as const].map(([id, label]) => <button key={id} aria-pressed={way === id} onClick={() => onWay(id)}>{label}</button>)}
        <label>{t('横轴', 'Horizontal axis')} <select value={axis} onChange={e => onAxis(e.target.value as Axis)}>{Object.entries(AXES).map(([k, v]) => <option key={k} value={k}>{v.title}</option>)}</select></label>
        <label>{t('路线', 'Line of work')} <select value={route} onChange={e => onRoute(e.target.value)}><option value="">{t('全部', 'All')}</option>{tree.routes.map(r => <option key={r.id} value={r.id}>{r.title}</option>)}</select></label>
      </div>
      <div className="map">
        <figure className="curves scatter view">
          <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={t(`${shown.length} 个节点：Elo 与${a.title}`, `${shown.length} nodes: Elo against ${a.title.toLowerCase()}`)} onPointerLeave={() => setAt(null)}>
            {Array.from({ length: (y1 - y0) / 200 + 1 }, (_, i) => y0 + i * 200).filter(v => v <= y1).map(v => <g key={v}><line className="grid" x1={LEFT} x2={W - RIGHT} y1={y(v)} y2={y(v)} /><text x={LEFT - 6} y={y(v) + 4} textAnchor="end">{v}</text></g>)}
            {a.log ? (ticksX as number[]).map(v => <text key={v} x={x(v)} y={H - 12} textAnchor="middle">{a.short(v)}</text>)
              : (ticksX as { label: string; v: number }[]).map(({ label, v }) => <text key={label} x={x(v)} y={H - 12} textAnchor="middle">{label}</text>)}
            {data.opponents.filter(o => o.elo >= y0 && o.elo <= y1).map(o => <g key={o.name}><line className="fixed" x1={LEFT} x2={W - RIGHT} y1={y(o.elo)} y2={y(o.elo)} />
              <text x={W - RIGHT + 6} y={y(o.elo) + (o.name === 'Minimax D1' ? 12 : 1)}>{o.name} {Math.round(o.elo)}</text>{axis === 'ms' && o.ms && <path className="cross" d={`M${x(o.ms) - 5} ${y(o.elo) - 5}l10 10m0 -10l-10 10`} />}</g>)}
            {paths.map(l => <polyline key={l.key} className={`${colour(l.card)} thin${dim(l.card) ? ' dim' : ''}`} points={l.points.map(p => `${x(a.of(p)!)},${y(p.elo)}`).join(' ')} />)}
            {[...edges].sort((e, f) => Number(e.main) - Number(f.main)).map(e => <line key={`${e.from.card}>${e.to.card}`} className={`edge-line ${colour(e.to.card)}${e.main ? ' main' : ''}${e.skipped ? ' skipped' : ''}${dim(e.to.card) || dim(e.from.card) ? ' dim' : ''}`}
              x1={x(a.of(e.from)!)} y1={y(e.from.elo)} x2={x(a.of(e.to)!)} y2={y(e.to.elo)} />)}
            {shown.map(p => <circle key={`${p.model.id}${p.search}${p.simulations}`} className={`${colour(p.card)}${dim(p.card) ? ' dim' : ''}${main.has(p.card) && way !== 'all' ? ' main' : ''}${p.card === chosen ? ' chosen' : ''}`} cx={x(a.of(p)!)} cy={y(p.elo)} r={at === p || p.card === chosen ? 7 : way === 'all' && p.model.id !== p.card ? 3.5 : 5}
              role="button" tabIndex={-1} aria-label={t(`${name(p)}（${p.model.name}），${how(p)}，Elo ${Math.round(p.elo)}`, `${name(p)} (${p.model.name}), ${how(p)}, Elo ${Math.round(p.elo)}`)} aria-pressed={p.card === chosen}
              onPointerEnter={() => setAt(p)} onClick={() => onChoose(p.card === chosen ? null : p.card)} />)}
            {labelled.map(p => <text key={`label${p.model.id}${p.search}${p.simulations}`} className="point-label" x={x(a.of(p)!) + 8} y={y(p.elo) - 8}>{name(p).length > 18 ? `${name(p).slice(0, 17)}…` : name(p)}</text>)}
            {at && <line className="span" x1={x(a.of(at)!)} x2={x(a.of(at)!)} y1={y(at.elo - (at.error ?? 0))} y2={y(at.elo + (at.error ?? 0))} />}
          </svg>
          <figcaption className="line">{at ? <><b>{name(at)}</b><span className="code">{at.model.name}</span><span>{how(at)}</span><span>Elo {Math.round(at.elo)}{at.error !== null && ` ±${Math.round(at.error)}`}</span>
            {source.get(at.card) && <span className={source.get(at.card)!.gain >= 0 ? 'up' : 'down'}>{t(`较“${name(source.get(at.card)!.from)}” `, `vs “${name(source.get(at.card)!.from)}” `)}{source.get(at.card)!.gain >= 0 ? '+' : '−'}{Math.abs(Math.round(source.get(at.card)!.gain))}</span>}
            <small>{[a.title + ' ' + (axis === 'order' && at.when ? day(at.when) : a.short(a.of(at)!)), at.network, at.parameters && many(at.parameters, t('参数', 'parameters'))].filter(Boolean).join(' · ')}</small></>
            : <span className="muted">{t(`每个点是进化树上的一个节点，连线指向它的来源模型，线越陡提升越大；金色为主干。横轴：${a.title}${a.log ? '（对数刻度）' : ''}；纵轴：Elo。点击节点查看它在树上的位置。`, `Every point is a node of the model tree; a line goes to the model it came from, and the steeper it is, the bigger the gain; the main line is gold. Horizontal: ${a.title.toLowerCase()}${a.log ? ' (logarithmic)' : ''}; vertical: Elo. Click a node to see where it is in the tree.`)}</span>}</figcaption>
        </figure>
        {card && <Node c={card} tree={tree} dot={placed.get(card.id)} from={source.get(card.id)} onChoose={onChoose} />}
      </div>
      <ul className="legend key">{tree.routes.filter(r => shown.some(p => by.get(p.card)?.route === r.id)).map(r => <li key={r.id} className={colourOf(tree, r.id)}><i />{r.title}</li>)}
        {way !== 'all' && <><li><svg width="34" height="10"><line className="edge-line main" x1="0" y1="5" x2="34" y2="5" /></svg>{t('主干', 'Main line')}</li><li><svg width="34" height="10"><line className="edge-line skipped" x1="0" y1="5" x2="34" y2="5" /></svg>{t('跨过未评测的节点', 'Over nodes not evaluated')}</li></>}</ul>
      <p className="muted">{t(`${shown.length} 个节点（${MODES.find(m => m[0] === way)?.[1] ?? '全部推理方式'}）。`, `${shown.length} nodes (${MODES.find(m => m[0] === way)?.[1] ?? 'all ways of playing'}). `)}{missing > 0 && t(`另有 ${count(missing)} 个缺少“${a.title}”记录，未绘制。`, `${count(missing)} more have no record of “${a.title.toLowerCase()}” and are not drawn. `)}
        {axis === 'ms' && data.setup && t('单步推理耗时在 Dev（i7-6820HQ，CPU 单线程）统一测量，同结构网络仅测一个样本；绝对值不代表训练服务器或 GPU 性能，相对关系可供比较。', 'Time per move was measured the same way for all on Dev (i7-6820HQ, one CPU thread), one sample per network structure; the absolute values do not stand for the training server or a GPU, but they can be compared with each other. ')}{axis === 'seconds' && t('训练耗时不含数据生成；并行训练的多个模型按平均值计。', 'Training time without generating the data; models trained in parallel count with the average. ')}{axis === 'positions' && t('仅统计直接用于训练该模型的局面，不含其来源模型的训练数据。', 'Only the positions used directly to train the model, not the training data of the models it came from. ')}{t(' 不同批次评测的 Elo 可能存在数十分的系统偏差。', 'Elo from different evaluation batches may be off by some tens of points.')}</p>
    </div>
  )
}

/** The chosen node: where it is in the tree, what it came from and gained, and what its branch concluded. */
function Node({ c, tree, dot, from, onChoose }: { c: TreeCard; tree: Tree; dot?: Dot; from?: { from: Dot; gain: number }; onChoose(card: string | null): void }) {
  const branch = tree.branches.find(b => b.cards.includes(c.id)), route = tree.routes.find(r => r.id === c.route)
  const children = tree.cards.filter(x => x.parent === c.id)
  return (
    <aside className="detail" aria-label={t('节点详情', 'Node details')}>
      <div className="page"><h2>{c.title}</h2><button onClick={() => onChoose(null)} aria-label={t('关闭', 'Close')}>✕</button></div>
      <p className="code">{c.model ? <Link to={modelPath(c.model.sha256)}>{c.model.name}</Link> : c.run?.name}</p>
      <p><span className={`tag ${colourOf(tree, c.route)}`}>{route?.title}</span></p>
      {dot ? <p>{how(dot)} · Elo <b>{Math.round(dot.elo)}</b>{dot.error !== null && <small> ±{Math.round(dot.error)}</small>}</p> : <p className="muted">{t('此推理方式未评测', 'Not evaluated this way')}</p>}
      {from && <p>{t('来自 ', 'From ')}<button className="plain" onClick={() => onChoose(from.from.card)}>{tree.cards.find(x => x.id === from.from.card)?.title}</button> <b className={from.gain >= 0 ? 'up' : 'down'}>{from.gain >= 0 ? '+' : '−'}{Math.abs(Math.round(from.gain))}</b></p>}
      {children.length > 0 && <><h3>{t('衍生节点', 'Grew into')}</h3><ul>{children.map(x => <li key={x.id}><button className="plain" onClick={() => onChoose(x.id)}>{x.title}</button></li>)}</ul></>}
      {branch && <><h3>{t('所属树枝', 'Branch')}</h3><p className="line"><Link to={branchPath(branch)}><b>{branch.title}</b></Link> <VerdictTag verdict={branch.verdict} /></p>{branch.conclusion && <p>{branch.conclusion}</p>}</>}
      <p className="bar"><Link to={treePath(c.id)}>{t('在进化树中查看', 'Show in the tree')}</Link>{c.model && <Link to={modelPath(c.model.sha256)}>{t('打开模型', 'Open the model')}</Link>}</p>
    </aside>
  )
}
