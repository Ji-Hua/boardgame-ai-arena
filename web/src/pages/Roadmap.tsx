import { Link, useLoaderData, useSearchParams, type LoaderFunctionArgs } from 'react-router-dom'
import { get, type RoadModel, type RoadNode, type Roadmap } from '../api'
import { t } from '../lang'
import { SmallChart } from '../ui/charts'
import { modelPath, Page } from '../ui/parts'

export const loader = ({ request: { signal } }: LoaderFunctionArgs) => get<Roadmap>('roadmap', signal)

const VERDICT: Record<RoadNode['verdict'], string> = t({ dead: '不通', works: '有效', stub: '未整理' }, { dead: 'did not work', works: 'worked', stub: 'not written up' })
const BOX = { width: 230, height: 92, across: 290, down: 116 }

/** The tree: a column for each step down, a row for each branch. */
function place(nodes: RoadNode[]) {
  const at = new Map<string, { x: number; y: number }>()
  let row = 0
  const walk = (n: RoadNode, depth: number) => {
    const children = nodes.filter(c => c.parent === n.id)
    if (!children.length) at.set(n.id, { x: depth * BOX.across, y: row++ * BOX.down })
    else { children.forEach(c => walk(c, depth + 1)); const ys = children.map(c => at.get(c.id)!.y); at.set(n.id, { x: depth * BOX.across, y: (Math.min(...ys) + Math.max(...ys)) / 2 }) }
  }
  nodes.filter(n => !n.parent).forEach(n => walk(n, 0))
  return at
}

function Steps({ nodes, chosen, onChoose }: { nodes: RoadNode[]; chosen: string | null; onChoose(id: string): void }) {
  const at = place(nodes), width = Math.max(...[...at.values()].map(p => p.x)) + BOX.width + 2, height = Math.max(...[...at.values()].map(p => p.y)) + BOX.height + 2
  return (
    <div className="roadmap" style={{ width, height }}>
      <svg width={width} height={height} aria-hidden="true">{nodes.filter(n => n.parent).map(n => { const a = at.get(n.parent!)!, b = at.get(n.id)!, x1 = a.x + BOX.width, y1 = a.y + BOX.height / 2, x2 = b.x, y2 = b.y + BOX.height / 2
        return <path key={n.id} className={`road ${n.verdict}`} d={`M${x1} ${y1}C${x1 + 30} ${y1} ${x2 - 30} ${y2} ${x2} ${y2}`} /> })}</svg>
      {nodes.map(n => { const p = at.get(n.id)!; return (
        <button key={n.id} className={`step ${n.verdict}`} style={{ left: p.x, top: p.y, width: BOX.width, height: BOX.height }} aria-pressed={chosen === n.id} onClick={() => onChoose(n.id)}>
          <span className="top"><b>{n.title}</b><em>{VERDICT[n.verdict]}</em></span><small>{n.conclusion}</small>
        </button>) })}
    </div>
  )
}

function Model({ m }: { m: RoadModel }) {
  return (
    <section className="road-model">
      <h3><Link to={modelPath(m.model.id)}>{m.model.name}</Link>{m.against && <small>{t(`对照：${m.against.name}`, `compared with ${m.against.name}`)}</small>}</h3>
      <dl className="facts">{m.facts.map(f => <div key={f.label}><dt>{f.label}</dt><dd>{f.value}</dd></div>)}</dl>
      <div className="small-charts">{m.charts.map(c => <SmallChart key={c.title} c={c} />)}</div>
    </section>
  )
}

/** The roadmap: every step with its conclusion; a chosen step shows the evidence for it and the models that stand for it. */
export function Component() {
  const { nodes } = useLoaderData() as Roadmap
  const [params, setParams] = useSearchParams(), chosen = nodes.find(n => n.id === params.get('step')) ?? null
  const model = chosen?.models.find(m => m.model.name === params.get('model')) ?? null
  const choose = (step: string | null, m: string | null = null) => setParams(() => { const p = new URLSearchParams(); if (step) p.set('step', step); if (m) p.set('model', m); return p }, { replace: true })
  return (
    <Page title={t('进化路线图', 'Roadmap')}>
      <div className="roadmap-scroll"><Steps nodes={nodes} chosen={chosen?.id ?? null} onChoose={id => choose(chosen?.id === id ? null : id)} /></div>
      {chosen && <section className="road-step" aria-label={chosen.title}>
        <h2>{chosen.title} <span className={`verdict-word ${chosen.verdict}`}>{VERDICT[chosen.verdict]}</span></h2>
        <p className="conclusion">{chosen.conclusion}</p>
        {chosen.charts.length > 0 && <div className="small-charts">{chosen.charts.map(c => <SmallChart key={c.title} c={c} />)}</div>}
        {chosen.models.length > 0 && <div className="bar"><span className="muted">{t('模型', 'Models')}</span>{chosen.models.map(m => <button key={m.model.id} aria-pressed={model === m} onClick={() => choose(chosen.id, model === m ? null : m.model.name)}>{m.model.name}</button>)}</div>}
        {model && <Model m={model} />}
      </section>}
    </Page>
  )
}
