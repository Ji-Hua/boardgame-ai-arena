import { useMemo, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import type { Tree, TreeCard, TreeResult } from '../api'
import { how, time } from '../text'
import { dayOf } from './layout'
import { modelPath } from './parts'

const W = 1400, H = 380, LEFT = 50, RIGHT = 150, TOP = 22, BOTTOM = 30
const SURE = 60 // a rating with a wider interval does not count as a record
interface Dot { card: TreeCard; result: TreeResult; x: number; record: boolean }
const SERIES = [['direct', '无搜索', 's1'], ['search', '搜索（取该模型最高 Elo）', 's2']] as const

/** The best result of every model with and without search, in the order of training, and the record so far. */
export function progress(cards: TreeCard[]) {
  const rated = cards.filter(c => c.model && c.results.some(r => r.elo !== null)).sort((a, b) => a.when - b.when)
  const series = (wanted: (r: TreeResult) => boolean) => {
    let best = -Infinity
    return rated.flatMap((card, x): Dot[] => {
      const result = card.results.filter(r => r.elo !== null && wanted(r)).reduce<TreeResult | null>((a, b) => (a && a.elo! >= b.elo! ? a : b), null)
      if (!result) return []
      const record = result.elo! > best && result.error !== null && result.error <= SURE
      if (record) best = result.elo!
      return [{ card, result, x, record }]
    })
  }
  const days = rated.map((c, x) => ({ x, day: dayOf(c.when) })).filter((d, i, all) => !i || all[i - 1].day !== d.day)
  return { count: rated.length, days, direct: series(r => !r.search), search: series(r => !!r.search) }
}

export function EloProgress({ tree }: { tree: Tree }) {
  const data = useMemo(() => progress(tree.cards), [tree]), [at, setAt] = useState<{ dot: Dot; colour: string } | null>(null), go = useNavigate()
  const all = [...data.direct, ...data.search]
  if (!all.length) return <p className="muted">尚无已评测模型。</p>
  const ys = [...all.map(d => d.result.elo!), ...tree.opponents.map(o => o.elo)], y0 = Math.floor(Math.min(...ys) / 200) * 200, y1 = Math.ceil(Math.max(...ys) / 200) * 200
  const x = (i: number) => LEFT + ((i + 0.5) / data.count) * (W - LEFT - RIGHT), y = (v: number) => TOP + (1 - (v - y0) / (y1 - y0)) * (H - TOP - BOTTOM)
  let last = -99 // a label needs some room
  const labels = data.days.filter(d => { const fits = x(d.x) - last > 44; if (fits) last = x(d.x); return fits })
  return (
    <figure className="curves scatter progress-chart">
      <ul className="legend">{SERIES.map(([id, name, colour]) => <li key={id} className={colour}><i />{name}</li>)}<li>折线：历史最优</li><li>虚线：固定对手</li></ul>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={`Elo 进展：${data.count} 个已评测模型，按训练时间排列`} onPointerLeave={() => setAt(null)}>
        {Array.from({ length: (y1 - y0) / 400 + 1 }, (_, i) => y0 + i * 400).filter(v => v <= y1).map(v => <g key={v}><line className="grid" x1={LEFT} x2={W - RIGHT} y1={y(v)} y2={y(v)} /><text x={LEFT - 8} y={y(v) + 4} textAnchor="end">{v}</text></g>)}
        {data.days.map(d => <line key={d.day} className="daily" x1={x(d.x - 0.5)} x2={x(d.x - 0.5)} y1={TOP} y2={H - BOTTOM} />)}
        {labels.map(d => <text key={d.day} x={x(d.x - 0.5) + 2} y={H - 10}>{Number(d.day.slice(5, 7))}-{d.day.slice(8)}</text>)}
        {tree.opponents.map(o => <g key={o.name}><line className="fixed" x1={LEFT} x2={W - RIGHT} y1={y(o.elo)} y2={y(o.elo)} /><text x={W - RIGHT + 8} y={y(o.elo) + (o.name === 'Minimax D1' ? 13 : 3)}>{o.name} {Math.round(o.elo)}</text></g>)}
        {SERIES.map(([id, , colour]) => {
          const records = data[id].filter(d => d.record), top = records.at(-1)
          if (!top) return null
          const path = records.map((d, i) => `${i ? `H${x(d.x)}V` : `M${x(d.x)} `}${y(d.result.elo!)}`).join('') + `H${W - RIGHT}`
          return <g key={id}><path className={`record ${colour}`} d={path} /><text className="top" x={W - RIGHT + 8} y={y(top.result.elo!) + 4}>{top.card.model!.name} {Math.round(top.result.elo!)}</text></g>
        })}
        {SERIES.flatMap(([id, , colour]) => data[id].map(d => <circle key={`${id}${d.card.id}`} className={`${colour}${d.record ? '' : ' minor'}`} cx={x(d.x)} cy={y(d.result.elo!)} r={at?.dot === d ? 7 : d.record ? 5 : 4} role="link" tabIndex={-1}
          aria-label={`${d.card.title}，${how(d.result)}，Elo ${Math.round(d.result.elo!)}`} onPointerEnter={() => setAt({ dot: d, colour })} onClick={() => go(modelPath(d.card.model!.sha256))} />))}
        {at && at.dot.result.error !== null && <line className="span" x1={x(at.dot.x)} x2={x(at.dot.x)} y1={y(at.dot.result.elo! - at.dot.result.error)} y2={y(at.dot.result.elo! + at.dot.result.error)} />}
      </svg>
      <figcaption className="line">{at ? <><b>{at.dot.card.title}</b><span className="code">{at.dot.card.model!.name}</span><span>{how(at.dot.result)}</span><span>Elo {Math.round(at.dot.result.elo!)}{at.dot.result.error !== null && ` ±${Math.round(at.dot.result.error)}`}</span><small>{time(at.dot.card.when)}</small></>
        : <span className="muted">横轴：模型按训练时间等距排列，刻度为训练日期；纵轴：Elo。悬停查看详情，点击打开模型。</span>}</figcaption>
    </figure>
  )
}
