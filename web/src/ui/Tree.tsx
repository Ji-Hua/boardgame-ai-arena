import { useEffect, useMemo, useRef, useState, type MouseEvent as ReactMouseEvent, type PointerEvent as ReactPointerEvent, type RefObject } from 'react'
import { Link, useNavigate, useRevalidator } from 'react-router-dom'
import { patch, type Branch, type CardEdit, type Tree as TreeData, type TreeCard } from '../api'
import { count, how, many, percent, time } from '../text'
import { colourOf, DecisionTag, Findings, VERDICTS, VerdictTag } from './branches'
import { around, CARD, HEAD, layout, type Layout } from './layout'
import { experimentPath, modelPath, RateText, runPath } from './parts'

/** The ways of playing whose rating the boxes can show. */
export const MODES = [['direct', '无搜索', null, null], ['puct100', 'PUCT 100', 'puct', 100], ['puct400', 'PUCT 400', 'puct', 400], ['gumbel400', 'Gumbel 400', 'gumbel', 400]] as const
export type Mode = (typeof MODES)[number][0]
const FATE = { kept: '已被后续模型采用', dropped: '已淘汰', open: '未延续', untested: '未评测' } as const
const MARKS: Record<string, string> = { 'best-direct': '无搜索最优', 'best-search': '搜索最优', 'first-d3': '首次超越 D3', 'biggest-step': '最大单步提升' }
const RELATION = { weights: '权重继承', teacher: '蒸馏教师', player: '对局数据' } as const

const eloOf = (c: TreeCard | undefined, mode: Mode) => { const [, , search, simulations] = MODES.find(m => m[0] === mode)!; return c?.results.find(r => r.search === search && r.simulations === simulations)?.elo ?? null }

/** What a box says about its strength: the rating, and what it gained over the model it came from. */
function strength(c: TreeCard, by: Map<string, TreeCard>, mode: Mode): { value: string; step: number | null } {
  const elo = eloOf(c, mode), before = eloOf(by.get(c.parent ?? ''), mode)
  if (elo === null) return { value: mode === 'direct' && c.greedy ? `Greedy ${percent(c.greedy.value)}%` : c.results.length || c.greedy ? '无此模式评测' : '未评测', step: null }
  const frozen = mode === 'direct' && c.trains === 'value' // a new value head leaves direct play as it was
  return { value: String(Math.round(elo)), step: before === null || frozen ? null : Math.round(elo - before) }
}

function Box({ c, x, y, by, mode, chosen, look, onChoose }: { c: TreeCard; x: number; y: number; by: Map<string, TreeCard>; mode: Mode; chosen: boolean; look: string; onChoose(): void }) {
  const { value, step } = strength(c, by, mode), name = c.model?.name ?? c.run?.name ?? c.title
  const marks = [...c.marks.map(m => MARKS[m]), ...(c.mark ? [c.mark] : [])]
  return (
    <button className={`box ${c.fate}${c.marks.some(m => m.startsWith('best')) ? ' best' : ''}${look}`} style={{ left: x, top: y, width: CARD.width, height: CARD.height }} aria-pressed={chosen} onClick={onChoose}
      title={`${c.title}\n${name}\n${time(c.when)} · ${value}${step !== null ? `（较来源模型 ${step >= 0 ? '+' : '−'}${Math.abs(step)}）` : ''}\n${FATE[c.fate]}${c.note ? `\n${c.note}` : ''}`}>
      <span className="top"><b>{c.title}</b>{c.fate === 'dropped' && <i className="cross" aria-label="已淘汰">✕</i>}{c.fate === 'untested' && <i aria-label="未评测">?</i>}</span>
      <span className="bottom"><span className="figure">{value}{step !== null && <em className={step >= 0 ? 'up' : 'down'}> {step >= 0 ? '+' : '−'}{Math.abs(step)}</em>}</span><small>{name}</small></span>
      {marks.length > 0 && <span className="badge">{marks.join(' · ')}</span>}
    </button>
  )
}

function Reason({ c, by }: { c: TreeCard; by: Map<string, TreeCard> }) {
  if (!c.reason) return null
  const other = by.get(c.reason.against)
  return <p>{c.reason.kind === 'sibling' ? `同组对照中显著弱于“${other?.title}”` : `相对来源模型“${other?.title}”无显著提升`}：相同开局下胜率差 {percent(Math.abs(c.reason.difference))} 个百分点。</p>
}

/** Change what people see about a model: its name on the map, what came of it, a mark, whether it counts as dropped. */
function Edit({ c, onDone }: { c: TreeCard; onDone(): void }) {
  const [draft, setDraft] = useState<CardEdit>({ title: c.title, note: c.note, mark: c.mark }), [problem, setProblem] = useState('')
  const { revalidate } = useRevalidator()
  const save = async () => {
    try { await patch(`tree/${encodeURIComponent(c.id)}`, draft); await revalidate(); onDone() } catch (e) { setProblem(`保存失败：${(e as Error).message}`) }
  }
  return (
    <form className="note" onSubmit={e => { e.preventDefault(); void save() }}>
      <label>显示名称<input value={draft.title ?? ''} onChange={e => setDraft({ ...draft, title: e.target.value })} /></label>
      <label>说明<textarea rows={4} value={draft.note ?? ''} onChange={e => setDraft({ ...draft, note: e.target.value })} /></label>
      <label>标记<input value={draft.mark ?? ''} onChange={e => setDraft({ ...draft, mark: e.target.value })} placeholder="例如：转折点" /></label>
      <label>状态 <select value={draft.fate === undefined ? 'same' : draft.fate ?? 'auto'} onChange={e => { const { fate: _, ...rest } = draft, v = e.target.value; setDraft(v === 'same' ? rest : { ...rest, fate: v === 'auto' ? null : v as 'kept' | 'dropped' }) }}>
        <option value="same">保持不变</option><option value="auto">按评测结果自动判定</option><option value="kept">保留</option><option value="dropped">淘汰</option></select></label>
      <div className="bar"><button type="submit">保存</button><button type="button" onClick={onDone}>取消</button></div>
      {problem && <p className="error" role="alert">{problem}</p>}
    </form>
  )
}

function Detail({ c, tree, by, onChoose, onClose }: { c: TreeCard; tree: TreeData; by: Map<string, TreeCard>; onChoose(id: string): void; onClose(): void }) {
  const [editing, setEditing] = useState(false)
  const children = [...by.values()].filter(x => x.id !== c.id && x.sources.some(s => s.card === c.id))
  const branch = tree.branches.find(b => b.cards.includes(c.id))
  useEffect(() => setEditing(false), [c.id])
  return (
    <aside className="detail" aria-label="模型详情">
      <div className="page"><h2>{c.title}</h2><button onClick={onClose} aria-label="关闭">✕</button></div>
      <p className="code">{c.model ? <Link to={modelPath(c.model.sha256)}>{c.model.name}</Link> : c.run && <Link to={runPath(c.run.id)}>{c.run.name}</Link>}</p>
      <p className="muted">{[time(c.when), c.model?.parameters && many(c.model.parameters, '参数'), FATE[c.fate]].filter(Boolean).join(' · ')}</p>
      {editing ? <Edit c={c} onDone={() => setEditing(false)} /> : <>{c.note && <p>{c.note}</p>}<Reason c={c} by={by} /></>}
      {c.results.length > 0 && <table><thead><tr><th>推理方式</th><th>Elo</th><th>对 D2</th><th>对 D3</th></tr></thead>
        <tbody>{c.results.map(r => <tr key={`${r.search}${r.simulations}`}><td>{how(r)}</td><td className="figure">{r.elo === null ? '—' : Math.round(r.elo)}{r.error !== null && <small> ±{Math.round(r.error)}</small>}</td><td><RateText value={r.d2} /></td><td><RateText value={r.d3} /></td></tr>)}</tbody></table>}
      {c.greedy && <p>对 Greedy 胜率 {percent(c.greedy.value)}%{c.greedy.before !== null && `（初始化模型 ${percent(c.greedy.before)}%）`}<small> 来源：历史报告，原始对局未保存</small></p>}
      {c.sources.length > 0 && <><h3>来源模型</h3><ul>{c.sources.map(s => <li key={s.card}><button className="plain" onClick={() => onChoose(s.card)}>{by.get(s.card)?.title ?? s.name}</button> <small>{RELATION[s.relation]}</small></li>)}</ul></>}
      {children.length > 0 && <><h3>衍生模型</h3><ul>{children.map(x => <li key={x.id}><button className="plain" onClick={() => onChoose(x.id)}>{x.title}</button> <small>{RELATION[x.sources.find(s => s.card === c.id)!.relation]}</small></li>)}</ul></>}
      {branch && <><h3>所属树枝</h3><p className="line"><b>{branch.title}</b><VerdictTag verdict={branch.verdict} /><DecisionTag b={branch} /></p>{branch.cards.length > 1 && branch.conclusion && <p>{branch.conclusion}</p>}<Findings b={branch} tree={tree} /></>}
      {branch && branch.experiments.length > 0 && <><h3>相关实验</h3><ul>{branch.experiments.map(e => <li key={e.id}><Link to={experimentPath(e.id)}>{e.name}</Link></li>)}</ul></>}
      {c.also.length > 0 && <details><summary>同组变体 {c.also.length} 个</summary><ul>{c.also.map(m => <li key={m.id} className="code"><Link to={modelPath(m.id)}>{m.name}</Link></li>)}</ul></details>}
      <p className="bar">{c.run && <Link to={runPath(c.run.id)}>训练记录</Link>}{!editing && <button onClick={() => setEditing(true)}>编辑</button>}</p>
    </aside>
  )
}

/** The drawing: cards, lines and the frames of the branches, with a scroll bar on top. lit: the cards that are not dimmed. focus: branches that stand out.
 *  A click on a branch opens its experiment, or lets one choose between several. here: the experiment whose page this is; its own branches only call onBranch. */
function Canvas({ tree, map, mode, scale, scroller, chosen = null, lit = null, context = null, focus = null, here = null, overview = false, onCard, onBranch }: {
  tree: TreeData; map: Layout; mode: Mode; scale: number; scroller: RefObject<HTMLDivElement>; chosen?: string | null; lit?: Set<string> | null; context?: Set<string> | null
  focus?: Set<string> | null; here?: string | null; overview?: boolean; onCard(id: string): void; onBranch?(id: string): void
}) {
  const slider = useRef<HTMLDivElement>(null), drag = useRef<{ x: number; y: number; moved: boolean } | null>(null), go = useNavigate()
  const by = useMemo(() => new Map(tree.cards.map(c => [c.id, c])), [tree]), branches = useMemo(() => new Map(tree.branches.map(b => [b.id, b])), [tree])
  const [menu, setMenu] = useState<string | null>(null), list = useRef<HTMLDivElement>(null)
  useEffect(() => {
    if (!menu) return
    const close = (e: Event) => { if (e instanceof KeyboardEvent ? e.key === 'Escape' : !list.current?.contains(e.target as Node)) setMenu(null) }
    document.addEventListener('pointerdown', close); document.addEventListener('keydown', close)
    return () => { document.removeEventListener('pointerdown', close); document.removeEventListener('keydown', close) }
  }, [menu])
  const open = (b: Branch | undefined) => {
    if (!b) return
    const own = b.experiments.some(e => e.id === here), others = b.experiments.filter(e => e.id !== here)
    if (own) onBranch?.(b.id)
    if (!own && others.length === 1) go(experimentPath(others[0].id)); else if (others.length) setMenu(b.id)
  }
  // The bar and the map move each other. A move that only answers the other one is not answered again: that would stop a smooth scroll.
  const answer = useRef(new Map<HTMLElement, number>())
  const follow = (from: HTMLDivElement | null, to: HTMLDivElement | null) => {
    if (!from || !to || Math.abs((answer.current.get(from) ?? -9) - from.scrollLeft) <= 1) return
    answer.current.delete(from)
    if (Math.abs(from.scrollLeft - to.scrollLeft) > 1) { to.scrollLeft = from.scrollLeft; answer.current.set(to, to.scrollLeft) }
  }
  const pull = {
    onPointerDown: (e: ReactPointerEvent) => { drag.current = e.pointerType === 'mouse' && e.button === 0 ? { x: e.clientX, y: e.clientY, moved: false } : null },
    onPointerMove: (e: ReactPointerEvent) => {
      const d = drag.current, box = scroller.current
      if (!d || !box || !(e.buttons & 1) || (!d.moved && Math.hypot(e.clientX - d.x, e.clientY - d.y) < 5)) return
      if (!d.moved) box.setPointerCapture?.(e.pointerId) // from here on it is not a click on a card
      box.scrollLeft -= e.clientX - d.x; box.scrollTop -= e.clientY - d.y
      drag.current = { x: e.clientX, y: e.clientY, moved: true }
    },
    onClickCapture: (e: ReactMouseEvent) => { if (drag.current?.moved) e.stopPropagation(); drag.current = null },
  }
  const part = (v: number, of: number) => `${(100 * v) / of}%`, regions = map.regions.map(g => ({ ...g, route: tree.routes.find(r => r.id === g.id)!, colour: colourOf(tree, g.id) }))
  const alone = new Set(tree.branches.filter(b => b.cards.length === 1 && focus?.has(b.id)).map(b => b.cards[0])) // these have no frame that could stand out
  const asked = map.frames.find(f => f.id === menu)
  return (
    <div className="view">
      {overview && <div className="overview" aria-hidden="true" title="点击定位" onClick={e => { const r = e.currentTarget.getBoundingClientRect(), box = scroller.current!; box.scrollTo?.({ left: ((e.clientX - r.left) / r.width) * box.scrollWidth - box.clientWidth / 2, behavior: 'smooth' }) }}>
        {regions.map(g => <i key={g.id} className={g.colour} style={{ left: part(g.x, map.width), top: part(g.y - HEAD, map.height - HEAD), width: part(g.width, map.width), height: part(g.height, map.height - HEAD) }} />)}</div>}
      <div className="slider" ref={slider} onScroll={() => follow(slider.current, scroller.current)} tabIndex={-1} aria-hidden="true"><div style={{ width: map.width * scale }} /></div>
      <div className="scroller" ref={scroller} onScroll={() => follow(scroller.current, slider.current)} tabIndex={0} aria-label="模型进化树，可横向滚动或拖动" {...pull}>
        <div style={{ width: map.width * scale, height: map.height * scale }}>
          <div className="axis" style={{ height: HEAD * scale }}><div className="canvas" style={{ width: map.width, height: HEAD, transform: `scale(${scale})` }}>
            {map.months.map(m => <div key={m.x} className="month" style={{ left: m.x, width: m.width }}><span>{m.label}</span></div>)}
            {map.days.map(d => <div key={d.x} className="day" style={{ left: d.x }}>{d.label}</div>)}</div></div>
          <div className="canvas" style={{ width: map.width, height: map.height, marginTop: -HEAD * scale, transform: `scale(${scale})` }}>
            {map.breaks.map(b => <div key={b.x} className="break" style={{ left: b.x, height: map.height - 24 }}><span>间隔 {b.days} 天</span></div>)}
            {regions.map(g => <section key={g.id} className={`region ${g.colour}`} style={{ left: g.x, top: g.y, width: g.width, height: g.height }}><h3 title={g.route.about}>{g.route.title}</h3></section>)}
            {map.frames.map(f => { const b = branches.get(f.id), foreign = context && !b?.cards.some(id => context.has(id)); return (
              <button key={`${f.x}|${f.y}`} className={`frame${focus?.has(f.id) ? ' focus' : foreign || (focus && !context) ? ' off' : ''}`} style={{ left: f.x, top: f.y, width: f.width, height: f.height }} onClick={() => open(b)} aria-label={`树枝 ${f.title}${b ? `，${VERDICTS[b.verdict][1]}` : ''}`}
                title={b && [`${f.title}：${VERDICTS[b.verdict][1]}`, b.conclusion, b.experiments.length ? `相关实验：${b.experiments.map(e => e.name).join('、')}` : '无相关实验'].filter(Boolean).join('\n')}>
                <span style={{ maxWidth: f.width - 16 }}>{b && <b className={b.verdict} aria-hidden="true">{VERDICTS[b.verdict][0]}</b>}{f.title}</span></button>) })}
            <svg width={map.width} height={map.height} aria-hidden="true">
              <defs>{['', 'gold'].map(k => <marker key={k} id={`arrow${k}`} className={k} viewBox="0 0 8 8" refX="7" refY="4" markerWidth={k ? 4 : 6} markerHeight={k ? 4 : 6} orient="auto"><path d="M0 0L8 4L0 8z" /></marker>)}</defs>
              {[...map.edges].sort((a, b) => Number(a.main) - Number(b.main)).map(e => <path key={`${e.from}${e.to[0]}`} d={e.path} markerEnd={`url(#arrow${e.main ? 'gold' : ''})`} className={`edge ${e.relation}${e.main ? ' main' : ''}${lit && !(lit.has(e.from) && e.to.some(id => lit.has(id))) ? ' dim' : ''}`} />)}
            </svg>
            {map.cards.map(({ card, x, y }) => <Box key={card.id} c={card} x={x} y={y} by={by} mode={mode} chosen={chosen === card.id} look={`${lit && !lit.has(card.id) ? ' dim' : ''}${context && !context.has(card.id) ? ' context' : ''}${alone.has(card.id) ? ' focus' : ''}`} onChoose={() => onCard(card.id)} />)}
            {asked && <div className="menu" ref={list} role="dialog" aria-label="相关实验" style={{ left: asked.x + 8, top: asked.y + 14 }}><b>相关实验</b>{branches.get(asked.id)!.experiments.filter(e => e.id !== here).map(e => <Link key={e.id} to={experimentPath(e.id)}>{e.name}</Link>)}</div>}
          </div>
        </div>
      </div>
    </div>
  )
}

/** The models as a technology tree: time from left to right, one coloured block for every line of work, the main line in gold. */
export function Tree({ tree, mode, chosen, experiment, onChoose, hideDropped }: { tree: TreeData; mode: Mode; chosen: string | null; experiment: string | null; onChoose(id: string | null): void; hideDropped: boolean }) {
  const scroller = useRef<HTMLDivElement>(null), [scale, setScale] = useState(1)
  const by = useMemo(() => new Map(tree.cards.map(c => [c.id, c])), [tree])
  const map = useMemo(() => layout({ ...tree, cards: hideDropped ? tree.cards.filter(c => c.fate !== 'dropped') : tree.cards }), [tree, hideDropped])
  // The line of a chosen model: everything it came from, and everything that came from it.
  const line = useMemo(() => {
    if (!chosen || !by.has(chosen)) return null
    const found = new Set([chosen]), up = by.get(chosen)
    for (let c = up; c?.parent && !found.has(c.parent); c = by.get(c.parent)) found.add(c.parent)
    for (let grew = true; grew;) { grew = false; for (const c of tree.cards) if (c.parent && !found.has(c.id) && found.has(c.parent) && (c.parent === chosen || descends(c, chosen, by))) { found.add(c.id); grew = true } }
    return found
  }, [tree, chosen])
  const mine = useMemo(() => (experiment ? tree.branches.filter(b => b.experiments.some(e => e.id === experiment)) : []), [tree, experiment])
  const focus = useMemo(() => (mine.length ? new Set(mine.map(b => b.id)) : null), [mine]), core = useMemo(() => (mine.length ? new Set(mine.flatMap(b => b.cards)) : null), [mine])
  const show = (x: number, smooth = true) => scroller.current?.scrollTo?.({ left: x * scale - 40, behavior: smooth ? 'smooth' : 'auto' })
  const first = () => Math.min(...map.cards.filter(p => core?.has(p.card.id)).map(p => p.x))
  useEffect(() => { const c = chosen && map.cards.find(p => p.card.id === chosen); if (c) show(c.x - 200); else if (Number.isFinite(first())) show(first(), false); else show(map.width, false) }, []) // the newest models first
  useEffect(() => { if (Number.isFinite(first())) show(first()) }, [experiment])
  useEffect(() => { // the details take some of the width: keep the chosen card in sight
    const box = scroller.current, c = chosen && map.cards.find(p => p.card.id === chosen)
    if (box && c && (c.x + CARD.width) * scale > box.scrollLeft + box.clientWidth) show(c.x + CARD.width + 80 - box.clientWidth / scale)
  }, [chosen])
  const pick = (id: string) => { const p = map.cards.find(x => x.card.id === id); if (p) show(p.x - 200); onChoose(id) }
  return (
    <div className="wide">
      <div className="bar routes"><span className="muted">技术路线</span>{map.regions.map(g => { const r = tree.routes.find(x => x.id === g.id)!; return <button key={r.id} className={colourOf(tree, r.id)} title={r.about} onClick={() => show(g.x)}><i />{r.title}</button> })}
        <label>缩放 <select value={scale} onChange={e => setScale(Number(e.target.value))}><option value={1}>100%</option><option value={0.7}>70%</option><option value={0.4}>40%</option></select></label></div>
      <div className="map">
        <Canvas tree={tree} map={map} mode={mode} scale={scale} scroller={scroller} chosen={chosen} lit={line ?? core} focus={focus} overview onCard={id => onChoose(chosen === id ? null : id)} />
        {chosen && by.has(chosen) && <Detail c={by.get(chosen)!} tree={tree} by={by} onChoose={pick} onClose={() => onChoose(null)} />}
      </div>
      <ul className="legend key"><li><svg width="34" height="10"><path className="edge main" d="M0 5H34" /></svg>主干：当前无搜索最优模型的谱系</li><li><svg width="34" height="10"><path className="edge weights" d="M0 5H34" /></svg>权重继承</li>
        <li><svg width="34" height="10"><path className="edge teacher" d="M0 5H34" /></svg>知识蒸馏（随机初始化）</li><li><b className="cross">✕</b> 已淘汰（研究决策）</li><li><b>?</b> 未评测</li><li><span className="sample" />树枝：同组对照，点击标题打开相关实验（统计结论：▲ 显著提升，▼ 显著退化，＝ 基本等效，～ 证据不足，? 未对照评测）</li></ul>
      <p className="muted">共 {count(tree.cards.reduce((n, c) => n + 1 + c.also.length, 0))} 个模型；同一训练的检查点、学习率与随机种子变体合并为一张卡片。仅展示有记录的继承关系。淘汰判定依据相同开局下的胜率差；不同批次评测的 Elo 可能存在数十分的系统偏差。</p>
    </div>
  )
}

/** The part of the tree an experiment belongs to: its branches, the models they came from and the models that came from them. */
export function LocalTree({ tree, experiment, branches, chosen, onBranch }: { tree: TreeData; experiment: string; branches: Branch[]; chosen: string | null; onBranch(id: string): void }) {
  const scroller = useRef<HTMLDivElement>(null), go = useNavigate()
  const { near, core } = useMemo(() => around(tree, branches), [tree, experiment]), map = useMemo(() => layout(tree, near), [tree, near])
  const focus = useMemo(() => (chosen ? new Set([chosen]) : null), [chosen])
  useEffect(() => {
    const at = map.cards.filter(p => (chosen ? branches.find(b => b.id === chosen)?.cards.includes(p.card.id) : core.has(p.card.id))).map(p => p.x)
    if (at.length) scroller.current?.scrollTo?.({ left: Math.min(...at) - 60, behavior: chosen ? 'smooth' : 'auto' })
  }, [map, chosen])
  return <div className="local"><Canvas tree={tree} map={map} mode="direct" scale={1} scroller={scroller} context={core} focus={focus} here={experiment} onBranch={onBranch}
    onCard={id => { const c = tree.cards.find(x => x.id === id)!; go(c.model ? modelPath(c.model.sha256) : runPath(c.run!.id)) }} /></div>
}

function descends(c: TreeCard, from: string, by: Map<string, TreeCard>) {
  for (let p = c.parent, n = 0; p && n < 99; p = by.get(p)?.parent ?? null, n++) if (p === from) return true
  return false
}
