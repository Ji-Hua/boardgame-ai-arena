import { useDeferredValue } from 'react'
import { useLoaderData, useSearchParams, type LoaderFunctionArgs } from 'react-router-dom'
import { get, type ModelLine, type Points, type RankedPlayer, type Ranking, type Tree as TreeData } from '../api'
import { how } from '../text'
import { ModelName, Page, RateBar } from '../ui/parts'
import { AXES, Scatter, type Axis } from '../ui/Scatter'
import { MODES, Tree, type Mode } from '../ui/Tree'
import { Leaders } from './Home'

const VIEWS = [['', '列表'], ['tree', '进化树'], ['points', '散点图']] as const
const viewOf = (url: string) => new URL(url).searchParams.get('view') ?? ''

export async function loader({ request: { signal, url } }: LoaderFunctionArgs) {
  const view = viewOf(url)
  return {
    view,
    ranking: view ? null : await get<Ranking>('models', signal),
    tree: view === 'tree' || view === 'points' ? await get<TreeData>('tree', signal) : null,
    points: view === 'points' ? await get<Points>('points', signal) : null,
  }
}
/** The address also holds filters and choices; only another view, or a saved change, needs new data. */
export const shouldRevalidate = ({ currentUrl, nextUrl }: { currentUrl: URL; nextUrl: URL }) => viewOf(currentUrl.href) !== viewOf(nextUrl.href) || currentUrl.href === nextUrl.href

export function Component() {
  const { view, ranking, tree, points } = useLoaderData() as Awaited<ReturnType<typeof loader>>
  const [params, setParams] = useSearchParams()
  const set = (key: string, value: string | null) => setParams(p => { if (value) p.set(key, value); else p.delete(key); return p }, { replace: true })
  const mode = MODES.some(m => m[0] === params.get('elo')) ? params.get('elo') as Mode : 'direct', axis = (params.get('x') ?? '') in AXES ? params.get('x') as Axis : 'parameters'
  return (
    <Page title="模型" aside={<div className="bar switch" role="group" aria-label="怎样显示">{VIEWS.map(([id, name]) => <button key={id} aria-pressed={view === id} onClick={() => setParams(id ? { view: id } : {})}>{name}</button>)}</div>}>
      {ranking && <List ranking={ranking} />}
      {view === 'tree' && tree && <>
        <div className="bar"><span className="muted">卡片上显示哪种下法的 Elo</span>{MODES.map(([id, name]) => <button key={id} aria-pressed={mode === id} onClick={() => set('elo', id === 'direct' ? null : id)}>{name}</button>)}
          <label><input type="checkbox" checked={params.has('kept')} onChange={e => set('kept', e.target.checked ? '1' : null)} /> 不显示淘汰的</label></div>
        <Tree key={params.has('kept') ? 'kept' : 'all'} tree={tree} mode={mode} chosen={params.get('model')} onChoose={id => set('model', id)} hideDropped={params.has('kept')} /></>}
      {points && tree && <Scatter data={points} axis={axis} route={params.get('route') ?? ''} routes={tree.routes} onAxis={a => set('x', a === 'parameters' ? null : a)} onRoute={r => set('route', r)} />}
    </Page>
  )
}

const group = (p: RankedPlayer, stick: 'd2' | 'd3') => (p.leading ? '并列第一，误差内分不出高下' : !p[stick] ? `没和 ${stick.toUpperCase()} 下过` : p.enough ? '更弱' : '局数太少，还不能判断')
const matches = (m: ModelLine, text: string) => `${m.name} ${m.sha256.slice(0, 16)} ${m.experiment?.name ?? ''} ${m.architecture ?? ''}`.toLowerCase().includes(text)

function List({ ranking }: { ranking: Ranking }) {
  const [params, setParams] = useSearchParams()
  const mode = params.get('mode') === 'search' ? 'search' : params.get('mode') === 'untested' ? 'untested' : 'direct'
  const text = useDeferredValue((params.get('q') ?? '').trim().toLowerCase())
  const set = (key: string, value: string) => setParams(p => { if (value) p.set(key, value); else p.delete(key); return p }, { replace: true })
  const stick = mode === 'search' ? 'd3' : 'd2'
  const order = ['并列第一，误差内分不出高下', '更弱', '局数太少，还不能判断', `没和 ${stick.toUpperCase()} 下过`]
  const players = mode === 'untested' ? [] : ranking[mode].filter(p => matches(p.model, text))
  const untested = ranking.untested.filter(m => matches(m, text))
  return (
    <>
      <div className="cards"><Leaders title="不搜索最强" players={ranking.direct} stick="d2" /><Leaders title="带搜索最强" players={ranking.search} stick="d3" /></div>
      <div className="bar">
        {([['direct', `不搜索 ${ranking.direct.length}`], ['search', `带搜索 ${ranking.search.length}`], ['untested', `没测过 ${ranking.untested.length}`]] as const).map(([key, label]) =>
          <button key={key} aria-pressed={mode === key} onClick={() => set('mode', key === 'direct' ? '' : key)}>{label}</button>)}
        <input type="search" value={params.get('q') ?? ''} onChange={e => set('q', e.target.value)} placeholder="名称、编号或实验" aria-label="筛选模型" />
      </div>
      {mode !== 'untested' && <>
        <div className="row head"><span>模型</span><span>对 Minimax D2 的胜率</span><span>对 Minimax D3 的胜率</span></div>
        {order.map(title => { const found = players.filter(p => group(p, stick) === title); return found.length > 0 && (
          <section key={title}><h3 className="group">{title}</h3>
            {found.map(p => <div key={p.player} className="row"><ModelName model={p.model} note={p.search || Object.keys(p.settings).length ? ` · ${how(p)}` : ''} />
              <RateBar value={p.d2} leading={p.leading} opponent="D2" from={0} /><RateBar value={p.d3} leading={p.leading} opponent="D3" from={0} /></div>)}
          </section>) })}
        <p className="muted">圆点是胜率，横线是 95% 误差范围，竖虚线是 50%。完全相同的对局只算一次。</p>
      </>}
      {mode === 'untested' && untested.map(m => <div key={m.sha256} className="row"><ModelName model={m} /><span>{m.experiment?.name}</span><span /></div>)}
      {(mode === 'untested' ? untested : players).length === 0 && <p>没有匹配的模型。换个名称或编号试试。</p>}
    </>
  )
}
