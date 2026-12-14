import { useState } from 'react'
import { useNavigate } from 'react-router-dom'
import type { Point, Points } from '../api'
import { count, how, many, millions, seconds } from '../text'
import { modelPath } from './parts'
import { t } from '../lang'

/** What the points can be drawn against. All of them span several powers of ten, so the axis is logarithmic. */
export const AXES = {
  parameters: { title: t('参数量', 'Parameters'), short: millions, of: (p: Point) => p.parameters },
  simulations: { title: t('每步模拟次数', 'Simulations per move'), short: (v: number) => (v < 50 ? t('无搜索', 'no search') : String(Math.round(v))), of: (p: Point) => (p.search ? p.simulations : 25) },
  ms: { title: t('单步推理耗时', 'Time per move'), short: (v: number) => (v >= 1000 ? `${Number((v / 1000).toPrecision(2))} ${t('秒', 's')}` : `${Number(v.toPrecision(2))} ${t('毫秒', 'ms')}`), of: (p: Point) => p.ms },
  positions: { title: t('训练局面数', 'Training positions'), short: millions, of: (p: Point) => p.positions },
  seconds: { title: t('训练耗时', 'Training time'), short: seconds, of: (p: Point) => p.seconds },
} as const
export type Axis = keyof typeof AXES
const WAYS = [['', t('无搜索', 'No search'), 's1'], ['puct', 'PUCT', 's2'], ['gumbel', 'Gumbel', 's3']] as const
const W = 1000, H = 520, LEFT = 52, RIGHT = 130, TOP = 14, BOTTOM = 34

function ticks(axis: Axis, low: number, high: number) {
  if (axis === 'simulations') return [25, 50, 100, 200, 400, 800].filter(v => v >= low && v <= high)
  const all = []
  for (let e = Math.floor(Math.log10(low)); e <= Math.ceil(Math.log10(high)); e++) for (const k of [1, 2, 5]) all.push(k * 10 ** e)
  const inside = all.filter(v => v >= low && v <= high)
  return inside.length > 9 ? inside.filter(v => /^1/.test(String(Number(v.toPrecision(1))).replace(/^0\.0*/, ''))) : inside
}

/** Strength against anything that could explain it. The colour is the way of playing; a line of work can be picked out. */
export function Scatter({ data, axis, route, routes, onAxis, onRoute }: { data: Points; axis: Axis; route: string; routes: { id: string; title: string }[]; onAxis(a: Axis): void; onRoute(r: string): void }) {
  const [off, setOff] = useState<string[]>([]), [at, setAt] = useState<Point | null>(null), go = useNavigate()
  const a = AXES[axis], known = data.points.filter(p => a.of(p)), shown = known.filter(p => !off.includes(p.search ?? ''))
  const xs = known.map(a.of) as number[], fixed = axis === 'ms' ? data.opponents.filter(o => o.ms) : []
  const [x0, x1] = [Math.min(...xs, ...fixed.map(o => o.ms!)) / 1.25, Math.max(...xs, ...fixed.map(o => o.ms!)) * 1.25], ys = data.points.map(p => p.elo)
  const [y0, y1] = [Math.floor(Math.min(...ys) / 100) * 100, Math.ceil(Math.max(...ys) / 100) * 100]
  const x = (v: number) => LEFT + (Math.log(v / x0) / Math.log(x1 / x0)) * (W - LEFT - RIGHT), y = (v: number) => TOP + (1 - (v - y0) / (y1 - y0)) * (H - TOP - BOTTOM)
  // The same model with more and more search is one line.
  const searches = new Map<string, Point[]>()
  if (axis === 'simulations' || axis === 'ms') for (const p of shown) if (p.search) { const key = `${p.model.id}|${p.search}`; searches.set(key, [...(searches.get(key) ?? []), p]) }
  const paths = [...searches].map(([key, ps]) => {
    const start = shown.find(p => p.model.id === ps[0].model.id && !p.search)
    return { key, way: ps[0].search!, route: ps[0].route, points: [...(start ? [start] : []), ...ps].sort((p, q) => a.of(p)! - a.of(q)!) }
  }).filter(l => l.points.length > 1)
  const faded = (r: string) => (route && r !== route ? ' dim' : '')
  return (
    <div>
      <div className="bar"><label>{t('横轴', 'Horizontal axis')} <select value={axis} onChange={e => onAxis(e.target.value as Axis)}>{Object.entries(AXES).map(([k, v]) => <option key={k} value={k}>{v.title}</option>)}</select></label>
        <label>{t('高亮路线', 'Highlight line')} <select value={route} onChange={e => onRoute(e.target.value)}><option value="">{t('全部', 'All')}</option>{routes.map(r => <option key={r.id} value={r.id}>{r.title}</option>)}</select></label>
        {WAYS.map(([id, name, colour]) => <button key={id} className={`way ${colour}`} aria-pressed={!off.includes(id)} onClick={() => setOff(off.includes(id) ? off.filter(o => o !== id) : [...off, id])}><i />{name}</button>)}</div>
      <figure className="curves scatter">
        <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label={t(`${shown.length} 个数据点：Elo 与${a.title}`, `${shown.length} points: Elo against ${a.title.toLowerCase()}`)} onPointerLeave={() => setAt(null)}>
          {Array.from({ length: (y1 - y0) / 200 + 1 }, (_, i) => y0 + i * 200).filter(v => v <= y1).map(v => <g key={v}><line className="grid" x1={LEFT} x2={W - RIGHT} y1={y(v)} y2={y(v)} /><text x={LEFT - 6} y={y(v) + 4} textAnchor="end">{v}</text></g>)}
          {ticks(axis, x0, x1).map(v => <text key={v} x={x(v)} y={H - 12} textAnchor="middle">{a.short(v)}</text>)}
          {data.opponents.filter(o => o.elo >= y0).map(o => <g key={o.name}><line className="fixed" x1={LEFT} x2={W - RIGHT} y1={y(o.elo)} y2={y(o.elo)} />
            <text x={W - RIGHT + 6} y={y(o.elo) + (o.name === 'Minimax D1' ? 12 : 1)}>{o.name} {Math.round(o.elo)}</text>{axis === 'ms' && o.ms && <path className="cross" d={`M${x(o.ms) - 5} ${y(o.elo) - 5}l10 10m0 -10l-10 10`} />}</g>)}
          {paths.map(l => <polyline key={l.key} className={`${WAYS.find(w => w[0] === l.way)![2]} thin${faded(l.route)}${at && at.model.id !== l.points[0].model.id ? ' dim' : ''}`} points={l.points.map(p => `${x(a.of(p)!)},${y(p.elo)}`).join(' ')} />)}
          {shown.map(p => <circle key={`${p.model.id}${p.search}${p.simulations}`} className={`${WAYS.find(w => w[0] === (p.search ?? ''))![2]}${faded(p.route)}`} cx={x(a.of(p)!)} cy={y(p.elo)} r={at === p ? 7 : 5}
            role="link" tabIndex={-1} aria-label={t(`${p.model.name}，${how(p)}，Elo ${Math.round(p.elo)}`, `${p.model.name}, ${how(p)}, Elo ${Math.round(p.elo)}`)} onPointerEnter={() => setAt(p)} onClick={() => go(modelPath(p.model.id))} />)}
          {at && <line className="span" x1={x(a.of(at)!)} x2={x(a.of(at)!)} y1={y(at.elo - (at.error ?? 0))} y2={y(at.elo + (at.error ?? 0))} />}
        </svg>
        <figcaption className="line">{at ? <><b>{at.model.name}</b><span>{how(at)}</span><span>Elo {Math.round(at.elo)}{at.error !== null && ` ±${Math.round(at.error)}`}</span><span>{a.title} {a.short(a.of(at)!)}</span>
          <small>{[at.network, at.parameters && many(at.parameters, t('参数', 'parameters')), at.positions && many(at.positions, t('训练局面', 'training positions'))].filter(Boolean).join(' · ')}</small></> : <span className="muted">{t(`横轴：${a.title}（对数刻度）；纵轴：Elo。悬停查看详情，点击打开模型。`, `Horizontal: ${a.title.toLowerCase()} (logarithmic); vertical: Elo. Hover for details, click to open the model.`)}</span>}</figcaption>
      </figure>
      <p className="muted">{t(`${shown.length} 个数据点，覆盖 ${new Set(shown.map(p => p.model.id)).size} 个已评测模型。`, `${shown.length} points from ${new Set(shown.map(p => p.model.id)).size} evaluated models. `)}{known.length < data.points.length && t(`另有 ${count(data.points.length - known.length)} 个数据点缺少“${a.title}”记录，未绘制。`, `${count(data.points.length - known.length)} more points have no record of “${a.title.toLowerCase()}” and are not drawn. `)}
        {axis === 'ms' && data.setup && t('单步推理耗时在 Dev（i7-6820HQ，CPU 单线程）统一测量，同结构网络仅测一个样本；绝对值不代表训练服务器或 GPU 性能，相对关系可供比较。', 'Time per move was measured the same way for all on Dev (i7-6820HQ, one CPU thread), one sample per network structure; the absolute values do not stand for the training server or a GPU, but they can be compared with each other. ')}{axis === 'seconds' && t('训练耗时不含数据生成；并行训练的多个模型按平均值计。', 'Training time without generating the data; models trained in parallel count with the average. ')}{axis === 'positions' && t('仅统计直接用于训练该模型的局面，不含其来源模型的训练数据。', 'Only the positions used directly to train the model, not the training data of the models it came from. ')}{t(' 不同批次评测的 Elo 可能存在数十分的系统偏差。', 'Elo from different evaluation batches may be off by some tens of points.')}</p>
    </div>
  )
}
