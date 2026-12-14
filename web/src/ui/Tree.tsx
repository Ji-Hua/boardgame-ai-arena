import { useEffect, useMemo, useRef, useState } from 'react'
import { Link, useRevalidator } from 'react-router-dom'
import { patch, type CardEdit, type Tree as TreeData, type TreeCard } from '../api'
import { count, how, millions, percent, time } from '../text'
import { CARD, layout } from './layout'
import { experimentPath, modelPath, RateText, runPath } from './parts'

/** The ways of playing whose rating the boxes can show. */
export const MODES = [['direct', '不搜索', null, null], ['puct100', 'PUCT 100', 'puct', 100], ['puct400', 'PUCT 400', 'puct', 400], ['gumbel400', 'Gumbel 400', 'gumbel', 400]] as const
export type Mode = (typeof MODES)[number][0]
const FATE = { kept: '被后来的模型继承', dropped: '淘汰', open: '没有继续', untested: '没有评测' } as const
const MARKS: Record<string, string> = { 'best-direct': '不搜索最强', 'best-search': '带搜索最强', 'first-d3': '第一个赢过 D3', 'biggest-step': '最大一步' }
const RELATION = { weights: '继承权重', teacher: '从零训练，老师是', player: '用了它下的棋' } as const

const eloOf = (c: TreeCard | undefined, mode: Mode) => { const [, , search, simulations] = MODES.find(m => m[0] === mode)!; return c?.results.find(r => r.search === search && r.simulations === simulations)?.elo ?? null }

/** What a box says about its strength: the rating, and what it gained over the model it came from. */
function strength(c: TreeCard, by: Map<string, TreeCard>, mode: Mode): { value: string; step: number | null } {
  const elo = eloOf(c, mode), before = eloOf(by.get(c.parent ?? ''), mode)
  if (elo === null) return { value: mode === 'direct' && c.greedy ? `对 Greedy ${percent(c.greedy.value)}%` : c.results.length || c.greedy ? '这样没测过' : '没有评测', step: null }
  const frozen = mode === 'direct' && c.trains === 'value' // a new value head leaves direct play as it was
  return { value: String(Math.round(elo)), step: before === null || frozen ? null : Math.round(elo - before) }
}

function Box({ c, x, y, by, mode, chosen, dim, onChoose }: { c: TreeCard; x: number; y: number; by: Map<string, TreeCard>; mode: Mode; chosen: boolean; dim: boolean; onChoose(): void }) {
  const { value, step } = strength(c, by, mode), name = c.model?.name ?? c.run?.name ?? c.title
  const marks = [...c.marks.map(m => MARKS[m]), ...(c.mark ? [c.mark] : [])]
  return (
    <button className={`box ${c.fate}${c.marks.some(m => m.startsWith('best')) ? ' best' : ''}${dim ? ' dim' : ''}`} style={{ left: x, top: y, width: CARD.width, height: CARD.height }} aria-pressed={chosen} onClick={onChoose}
      title={`${c.title}\n${name}\n${time(c.when)} · ${value}${step !== null ? `（比上一个 ${step >= 0 ? '+' : '−'}${Math.abs(step)}）` : ''}\n${FATE[c.fate]}${c.note ? `\n${c.note}` : ''}`}>
      <span className="top"><b>{c.title}</b>{c.fate === 'dropped' && <i className="cross" aria-label="淘汰">✕</i>}{c.fate === 'untested' && <i aria-label="没有评测">?</i>}</span>
      <span className="bottom"><span className="figure">{value}{step !== null && <em className={step >= 0 ? 'up' : 'down'}> {step >= 0 ? '+' : '−'}{Math.abs(step)}</em>}</span><small>{name}</small></span>
      {marks.length > 0 && <span className="badge">{marks.join(' · ')}</span>}
    </button>
  )
}

function Reason({ c, by }: { c: TreeCard; by: Map<string, TreeCard> }) {
  if (!c.reason) return null
  const other = by.get(c.reason.against)
  return <p>{c.reason.kind === 'sibling' ? `同一组对照里，“${other?.title}”更好` : `没有比“${other?.title}”更好`}：在相同的开局上，胜率差 {percent(Math.abs(c.reason.difference))} 个百分点。</p>
}

/** Change what people see about a model: its name on the map, what came of it, a mark, whether it counts as dropped. */
function Edit({ c, onDone }: { c: TreeCard; onDone(): void }) {
  const [draft, setDraft] = useState<CardEdit>({ title: c.title, note: c.note, mark: c.mark }), [problem, setProblem] = useState('')
  const { revalidate } = useRevalidator()
  const save = async () => {
    try { await patch(`tree/${encodeURIComponent(c.id)}`, draft); await revalidate(); onDone() } catch (e) { setProblem(`没有保存：${(e as Error).message}`) }
  }
  return (
    <form className="note" onSubmit={e => { e.preventDefault(); void save() }}>
      <label>图上的名字<input value={draft.title ?? ''} onChange={e => setDraft({ ...draft, title: e.target.value })} /></label>
      <label>说明<textarea rows={4} value={draft.note ?? ''} onChange={e => setDraft({ ...draft, note: e.target.value })} /></label>
      <label>特殊标记<input value={draft.mark ?? ''} onChange={e => setDraft({ ...draft, mark: e.target.value })} placeholder="例如：转折点" /></label>
      <label>结局 <select value={draft.fate === undefined ? 'same' : draft.fate ?? 'auto'} onChange={e => { const { fate: _, ...rest } = draft, v = e.target.value; setDraft(v === 'same' ? rest : { ...rest, fate: v === 'auto' ? null : v as 'kept' | 'dropped' }) }}>
        <option value="same">不改动</option><option value="auto">由对局结果决定</option><option value="kept">保留</option><option value="dropped">淘汰</option></select></label>
      <div className="bar"><button type="submit">保存</button><button type="button" onClick={onDone}>取消</button></div>
      {problem && <p className="error" role="alert">{problem}</p>}
    </form>
  )
}

function Detail({ c, by, onChoose, onClose }: { c: TreeCard; by: Map<string, TreeCard>; onChoose(id: string): void; onClose(): void }) {
  const [editing, setEditing] = useState(false)
  const children = [...by.values()].filter(x => x.id !== c.id && x.sources.some(s => s.card === c.id))
  useEffect(() => setEditing(false), [c.id])
  return (
    <aside className="detail" aria-label="模型详情">
      <div className="page"><h2>{c.title}</h2><button onClick={onClose} aria-label="关闭">✕</button></div>
      <p className="code">{c.model ? <Link to={modelPath(c.model.sha256)}>{c.model.name}</Link> : c.run && <Link to={runPath(c.run.id)}>{c.run.name}</Link>}</p>
      <p className="muted">{[time(c.when), c.model?.parameters && `${millions(c.model.parameters)}参数`, FATE[c.fate]].filter(Boolean).join(' · ')}</p>
      {editing ? <Edit c={c} onDone={() => setEditing(false)} /> : <>{c.note && <p>{c.note}</p>}<Reason c={c} by={by} /></>}
      {c.results.length > 0 && <table><thead><tr><th>下法</th><th>Elo</th><th>对 D2</th><th>对 D3</th></tr></thead>
        <tbody>{c.results.map(r => <tr key={`${r.search}${r.simulations}`}><td>{how(r)}</td><td className="figure">{r.elo === null ? '—' : Math.round(r.elo)}{r.error !== null && <small> ±{Math.round(r.error)}</small>}</td><td><RateText value={r.d2} /></td><td><RateText value={r.d3} /></td></tr>)}</tbody></table>}
      {c.greedy && <p>对 Greedy 赢 {percent(c.greedy.value)}%{c.greedy.before !== null && `，出发时的模型是 ${percent(c.greedy.before)}%`}。<small>旧报告里的数字，对局没有保存。</small></p>}
      {c.sources.length > 0 && <><h3>它从哪里来</h3><ul>{c.sources.map(s => <li key={s.card}>{RELATION[s.relation]} <button className="plain" onClick={() => onChoose(s.card)}>{by.get(s.card)?.title ?? s.name}</button></li>)}</ul></>}
      {children.length > 0 && <><h3>后来用到它的</h3><ul>{children.map(x => <li key={x.id}><button className="plain" onClick={() => onChoose(x.id)}>{x.title}</button> <small>{RELATION[x.sources.find(s => s.card === c.id)!.relation].replace('从零训练，老师是', '它是老师')}</small></li>)}</ul></>}
      {c.also.length > 0 && <details><summary>放在同一张卡里的 {c.also.length} 个模型</summary><ul>{c.also.map(m => <li key={m.id} className="code"><Link to={modelPath(m.id)}>{m.name}</Link></li>)}</ul></details>}
      <p className="bar">{c.run && <Link to={runPath(c.run.id)}>这次训练</Link>}{c.model?.experiment && <Link to={experimentPath(c.model.experiment.id)}>所属实验</Link>}{!editing && <button onClick={() => setEditing(true)}>修改说明</button>}</p>
    </aside>
  )
}

/** The models as a technology tree: time from left to right, one coloured block for every line of work, the main line in gold. */
export function Tree({ tree, mode, chosen, onChoose, hideDropped }: { tree: TreeData; mode: Mode; chosen: string | null; onChoose(id: string | null): void; hideDropped: boolean }) {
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
  const show = (x: number, smooth = true) => scroller.current?.scrollTo?.({ left: x * scale - 40, behavior: smooth ? 'smooth' : 'auto' })
  useEffect(() => { const c = chosen && map.cards.find(p => p.card.id === chosen); if (c) show(c.x - 200); else show(map.width, false) }, []) // the newest models first
  useEffect(() => { // the details take some of the width: keep the chosen card in sight
    const box = scroller.current, c = chosen && map.cards.find(p => p.card.id === chosen)
    if (box && c && (c.x + CARD.width) * scale > box.scrollLeft + box.clientWidth) show(c.x + CARD.width + 80 - box.clientWidth / scale)
  }, [chosen])
  const routes = tree.routes.map((r, i) => ({ ...r, colour: `s${(i % 8) + 1}`, region: map.regions.find(g => g.id === r.id) })).filter(r => r.region)
  const pick = (id: string) => { const p = map.cards.find(x => x.card.id === id); if (p) show(p.x - 200); onChoose(id) }
  return (
    <div className="wide">
      <div className="bar routes"><span className="muted">跳到路线</span>{routes.map(r => <button key={r.id} className={r.colour} title={r.about} onClick={() => show(r.region!.x)}><i />{r.title}</button>)}
        <label>大小 <select value={scale} onChange={e => setScale(Number(e.target.value))}><option value={1}>100%</option><option value={0.7}>70%</option><option value={0.4}>40%</option></select></label></div>
      <div className="map">
        <div className="scroller" ref={scroller} tabIndex={0} aria-label="模型进化树，可以左右滚动">
          <div style={{ width: map.width * scale, height: map.height * scale }}>
            <div className="canvas" style={{ width: map.width, height: map.height, transform: `scale(${scale})` }}>
              {map.months.map(m => <div key={m.x} className="month" style={{ left: m.x, width: m.width }}><span>{m.label}</span></div>)}
              {map.days.map(d => <div key={d.x} className="day" style={{ left: d.x }}>{d.label}</div>)}
              {map.breaks.map(b => <div key={b.x} className="break" style={{ left: b.x, height: map.height - 24 }}><span>隔 {b.days} 天</span></div>)}
              {routes.map(r => <section key={r.id} className={`region ${r.colour}`} style={{ left: r.region!.x, top: r.region!.y, width: r.region!.width, height: r.region!.height }}><h3 title={r.about}>{r.title}</h3></section>)}
              {map.frames.map(f => <div key={`${f.x}|${f.y}`} className="frame" style={{ left: f.x, top: f.y, width: f.width, height: f.height }}><span title={f.title} style={{ maxWidth: f.width - 16 }}>{f.title}</span></div>)}
              <svg width={map.width} height={map.height} aria-hidden="true">
                <defs>{['', 'gold'].map(k => <marker key={k} id={`arrow${k}`} className={k} viewBox="0 0 8 8" refX="7" refY="4" markerWidth={k ? 4 : 6} markerHeight={k ? 4 : 6} orient="auto"><path d="M0 0L8 4L0 8z" /></marker>)}</defs>
                {[...map.edges].sort((a, b) => Number(a.main) - Number(b.main)).map(e => <path key={`${e.from}${e.to[0]}`} d={e.path} markerEnd={`url(#arrow${e.main ? 'gold' : ''})`} className={`edge ${e.relation}${e.main ? ' main' : ''}${line && !(line.has(e.from) && e.to.some(id => line.has(id))) ? ' dim' : ''}`} />)}
              </svg>
              {map.cards.map(({ card, x, y }) => <Box key={card.id} c={card} x={x} y={y} by={by} mode={mode} chosen={chosen === card.id} dim={line !== null && !line.has(card.id)} onChoose={() => onChoose(chosen === card.id ? null : card.id)} />)}
            </div>
          </div>
        </div>
        {chosen && by.has(chosen) && <Detail c={by.get(chosen)!} by={by} onChoose={pick} onClose={() => onChoose(null)} />}
      </div>
      <ul className="legend key"><li><svg width="34" height="10"><path className="edge main" d="M0 5H34" /></svg>主线：通向现在不搜索最强的模型</li><li><svg width="34" height="10"><path className="edge weights" d="M0 5H34" /></svg>继承权重</li>
        <li><svg width="34" height="10"><path className="edge teacher" d="M0 5H34" /></svg>从零训练，学习那个模型（带搜索）标出的着法</li><li><b className="cross">✕</b> 淘汰</li><li><b>?</b> 没有评测</li><li><span className="sample" />同一组对照，只画一条线连到整组</li></ul>
      <p className="muted">共 {count(tree.cards.reduce((n, c) => n + 1 + c.also.length, 0))} 个模型，同一次训练的检查点、学习率和随机种子放在一张卡里。只画有记录的继承关系。把鼠标放在卡片上看完整名字，点击看详情。不同日期的评测之间，Elo 可能相差几十分；淘汰与否看相同开局上的胜率。</p>
    </div>
  )
}

function descends(c: TreeCard, from: string, by: Map<string, TreeCard>) {
  for (let p = c.parent, n = 0; p && n < 99; p = by.get(p)?.parent ?? null, n++) if (p === from) return true
  return false
}
