import { useMemo, useState } from 'react'
import { useNavigate, useSearchParams } from 'react-router-dom'
import type { Tree, TreeCard, TreeResult } from '../api'
import { how, time } from '../text'
import { dayOf } from './layout'
import { modelPath } from './parts'
import { t } from '../lang'

const W = 1400, H = 380, LEFT = 50, RIGHT = 150, TOP = 22, BOTTOM = 30
const SURE = 60 // a rating with a wider interval does not count as a record
const BUDGET = 1000 // milliseconds for one move
/** x: 0 to 1 over the width of the chart. */
interface Dot { card: TreeCard; result: TreeResult; x: number; record: boolean }

/** The ways of searching that enough models were rated with, each with a fixed budget, so that its line shows better models and not more search. */
export function budgets(cards: TreeCard[]): [string, string][] {
  const found = new Map<string, { r: TreeResult; n: number }>()
  for (const r of cards.flatMap(c => (c.model ? c.results : []))) if (r.search && r.elo !== null) { const key = `${r.search}-${r.simulations}`; found.set(key, { r, n: (found.get(key)?.n ?? 0) + 1 }) }
  const ways = [...found].sort(([, a], [, b]) => b.r.search!.localeCompare(a.r.search!) || a.r.simulations! - b.r.simulations!).map(([key, { r, n }]): [string, string] => [key, t(`${how(r)}（${n} 个模型）`, `${how(r)} (${n} models)`)])
  return cards.some(c => c.results.some(r => r.search && r.ms)) ? [...ways, ['ms', t('搜索，单步耗时 ≤ 1 秒', 'search, ≤ 1 s per move')]] : ways
}
const within = (budget: string) => (r: TreeResult) => !!r.search && (budget === 'ms' ? r.ms !== null && r.ms <= BUDGET : `${r.search}-${r.simulations}` === budget)

/** The results of all models with and without search, and the record so far. The models stand in the order of training, or at the time they were trained. */
export function progress(cards: TreeCard[], budget: string, byTime = false) {
  const rated = cards.filter(c => c.model && c.results.some(r => r.elo !== null)).sort((a, b) => a.when - b.when)
  const first = rated[0]?.when ?? 0, span = (rated.at(-1)?.when ?? 1) - first || 1, at = (when: number) => 0.01 + (0.98 * (when - first)) / span
  const place = (card: TreeCard, i: number) => (byTime ? at(card.when) : (i + 0.5) / rated.length)
  const series = (wanted: (r: TreeResult) => boolean) => {
    let best = -Infinity
    return rated.flatMap((card, i): Dot[] => {
      const result = card.results.filter(r => r.elo !== null && wanted(r)).reduce<TreeResult | null>((a, b) => (a && a.elo! >= b.elo! ? a : b), null)
      if (!result) return []
      const record = result.elo! > best && result.error !== null && result.error <= SURE
      if (record) best = result.elo!
      return [{ card, result, x: place(card, i), record }]
    })
  }
  const days = rated.map((c, i) => ({ x: i / rated.length, day: dayOf(c.when) })).filter((d, i, all) => !i || all[i - 1].day !== d.day).map(d => ({ x: d.x, label: `${Number(d.day.slice(5, 7))}-${d.day.slice(8)}` }))
  const months = []
  for (let d = new Date(first * 1000), m = new Date(d.getFullYear(), d.getMonth() + 1); +m / 1000 < first + span; m = new Date(m.getFullYear(), m.getMonth() + 1)) months.push({ x: at(+m / 1000), label: t(`${m.getMonth() + 1} 月`, m.toLocaleDateString('en-US', { month: 'short' })) })
  return { count: rated.length, ticks: byTime ? months : days, direct: series(r => !r.search), search: series(within(budget)) }
}

/** keep: the cards that the filters of the page leave; the others are dimmed. */
export function EloProgress({ tree, keep = null }: { tree: Tree; keep?: Set<string> | null }) {
  const [params, setParams] = useSearchParams(), ways = useMemo(() => budgets(tree.cards), [tree])
  const usual = ways.some(([id]) => id === 'puct-100') ? 'puct-100' : ways[0]?.[0] ?? '', budget = ways.some(([id]) => id === params.get('budget')) ? params.get('budget')! : usual, byTime = params.get('order') === 'time'
  const set = (key: string, v: string | null) => setParams(p => { if (v) p.set(key, v); else p.delete(key); return p }, { replace: true })
  const data = useMemo(() => progress(tree.cards, budget, byTime), [tree, budget, byTime]), [at, setAt] = useState<{ dot: Dot; colour: string } | null>(null), go = useNavigate()
  const series = [['direct', t('无搜索', 'No search'), 's1'], ['search', ways.find(([id]) => id === budget)?.[1] ?? t('搜索', 'Search'), 's2']] as const
  const all = [...data.direct, ...data.search]
  if (!all.length) return <p className="muted">{t('尚无已评测模型。', 'No evaluated models yet.')}</p>
  const ys = [...all.map(d => d.result.elo!), ...tree.opponents.map(o => o.elo)], y0 = Math.floor(Math.min(...ys) / 200) * 200, y1 = Math.ceil(Math.max(...ys) / 200) * 200
  const x = (v: number) => LEFT + v * (W - LEFT - RIGHT), y = (v: number) => TOP + (1 - (v - y0) / (y1 - y0)) * (H - TOP - BOTTOM)
  let last = -99 // a label needs some room
  const labels = data.ticks.filter(d => { const fits = x(d.x) - last > 44; if (fits) last = x(d.x); return fits })
  const interval = (d: Dot, name: string) => d.result.error !== null && <line key={`${name}${d.card.id}`} className={name} x1={x(d.x)} x2={x(d.x)} y1={y(d.result.elo! - d.result.error)} y2={y(d.result.elo! + d.result.error)} />
  return (
    <figure className="curves scatter progress-chart">
      <div className="bar"><span className="switch" role="group" aria-label={t('横轴', 'Horizontal axis')}>{([['', t('训练顺序', 'Training order')], ['time', t('训练时间', 'Training time')]] as const).map(([id, name]) => <button key={id} aria-pressed={byTime === (id === 'time')} onClick={() => set('order', id)}>{name}</button>)}</span>
        {ways.length > 0 && <label>{t('搜索预算', 'Search budget')} <select value={budget} onChange={e => set('budget', e.target.value === usual ? null : e.target.value)}>{ways.map(([id, name]) => <option key={id} value={id}>{name}</option>)}</select></label>}
        <ul className="legend">{series.map(([id, name, colour]) => <li key={id} className={colour}><i />{name}</li>)}<li>{t('折线：历史最优', 'Line: best so far')}</li><li>{t('竖线：95% 置信区间', 'Vertical bars: 95% confidence interval')}</li><li>{t('虚线：固定对手', 'Dashed: fixed opponents')}</li></ul></div>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={t(`Elo 进展：${data.count} 个已评测模型，按训练${byTime ? '时间' : '顺序'}排列`, `Elo progress: ${data.count} evaluated models, in order of training ${byTime ? 'time' : 'sequence'}`)} onPointerLeave={() => setAt(null)}>
        {Array.from({ length: (y1 - y0) / 400 + 1 }, (_, i) => y0 + i * 400).filter(v => v <= y1).map(v => <g key={v}><line className="grid" x1={LEFT} x2={W - RIGHT} y1={y(v)} y2={y(v)} /><text x={LEFT - 8} y={y(v) + 4} textAnchor="end">{v}</text></g>)}
        {data.ticks.map(d => <line key={d.x} className="daily" x1={x(d.x)} x2={x(d.x)} y1={TOP} y2={H - BOTTOM} />)}
        {labels.map(d => <text key={d.x} x={x(d.x) + 2} y={H - 10}>{d.label}</text>)}
        {tree.opponents.map(o => <g key={o.name}><line className="fixed" x1={LEFT} x2={W - RIGHT} y1={y(o.elo)} y2={y(o.elo)} /><text x={W - RIGHT + 8} y={y(o.elo) + (o.name === 'Minimax D1' ? 13 : 3)}>{o.name} {Math.round(o.elo)}</text></g>)}
        {series.map(([id, , colour]) => {
          const records = data[id].filter(d => d.record), top = records.at(-1)
          if (!top) return null
          const path = records.map((d, i) => `${i ? `H${x(d.x)}V` : `M${x(d.x)} `}${y(d.result.elo!)}`).join('') + `H${W - RIGHT}`
          return <g key={id} className={colour}><path className={`record ${colour}`} d={path} />{records.map(d => interval(d, 'error-bar'))}<text className="top" x={W - RIGHT + 8} y={y(top.result.elo!) + 4}>{top.card.model!.name.length > 14 ? top.card.title : top.card.model!.name} {Math.round(top.result.elo!)}</text></g>
        })}
        {series.flatMap(([id, , colour]) => data[id].map(d => <circle key={`${id}${d.card.id}`} className={`${colour}${d.record ? '' : ' minor'}${keep && !keep.has(d.card.id) ? ' dim' : ''}`} cx={x(d.x)} cy={y(d.result.elo!)} r={at?.dot === d ? 7 : d.record ? 5 : 4} role="link" tabIndex={-1}
          aria-label={`${d.card.title}，${how(d.result)}，Elo ${Math.round(d.result.elo!)}`} onPointerEnter={() => setAt({ dot: d, colour })} onClick={() => go(modelPath(d.card.model!.sha256))} />))}
        {at && interval(at.dot, 'span')}
      </svg>
      <figcaption className="line">{at ? <><b>{at.dot.card.title}</b><span className="code">{at.dot.card.model!.name}</span><span>{how(at.dot.result)}</span><span>Elo {Math.round(at.dot.result.elo!)}{at.dot.result.error !== null && ` ±${Math.round(at.dot.result.error)}`}</span><small>{time(at.dot.card.when)}</small></>
        : <span className="muted">{t(`${byTime ? '横轴：模型的训练时间，等比例' : '横轴：模型按训练顺序等距排列，刻度为训练日期，间距不代表时间长短'}；纵轴：Elo。搜索序列仅含所选预算下的评测结果。悬停查看详情，点击打开模型。`,
          `${byTime ? 'Horizontal: when the model was trained, to scale' : 'Horizontal: models evenly spaced in training order, ticks at training dates, spacing does not show elapsed time'}; vertical: Elo. The search series holds only results at the chosen budget. Hover for details, click to open the model.`)}</span>}</figcaption>
    </figure>
  )
}
