import { useDeferredValue } from 'react'
import { Link, useLoaderData, useSearchParams, type LoaderFunctionArgs } from 'react-router-dom'
import { get, type Comparison, type ModelLine, type Points, type RankedPlayer, type Ranking, type Tree as TreeData } from '../api'
import { t } from '../lang'
import { how } from '../text'
import { Compare } from '../ui/Compare'
import { comparePath, experimentPath, ModelName, MOST, Page, RateBar } from '../ui/parts'
import { AXES, Scatter, type Axis, type Way } from '../ui/Scatter'
import { MODES, Tree, type Mode } from '../ui/Tree'
import { Leaders } from '../ui/leaders'
import { placeOf } from './Model'
import { colourOf } from '../ui/branches'
import { treePath } from '../ui/front'

const VIEWS = [['', t('列表', 'List')], ['tree', t('进化树', 'Model tree')], ['points', t('散点图', 'Scatter plot')], ['compare', t('模型对比', 'Comparison')]] as const
const viewOf = (url: string) => new URL(url).searchParams.get('view') ?? ''

export async function loader({ request: { signal, url } }: LoaderFunctionArgs) {
  const view = viewOf(url), asked = chosenOf(url)
  return {
    view,
    ranking: view && view !== 'compare' ? null : await get<Ranking>('models', signal),
    comparison: view === 'compare' && asked ? await get<Comparison>(`compare?${asked}`, signal) : null,
    tree: view !== 'compare' ? await get<TreeData>('tree', signal) : null,
    points: view === 'points' ? await get<Points>('points', signal) : null,
  }
}
/** The models to compare and their baseline, as the service wants them. */
function chosenOf(url: string) {
  const p = new URL(url).searchParams, models = p.getAll('m').slice(0, MOST), base = p.get('base')
  return models.length ? [...models.map(m => `model=${encodeURIComponent(m)}`), ...(base ? [`base=${encodeURIComponent(base)}`] : [])].join('&') : ''
}
/** The address also holds filters and choices; only another view, other models in the comparison, or a saved change, needs new data. */
export const shouldRevalidate = ({ currentUrl, nextUrl }: { currentUrl: URL; nextUrl: URL }) => viewOf(currentUrl.href) !== viewOf(nextUrl.href) || (viewOf(nextUrl.href) === 'compare' && chosenOf(currentUrl.href) !== chosenOf(nextUrl.href)) || currentUrl.href === nextUrl.href

export function Component() {
  const { view, ranking, comparison, tree, points } = useLoaderData() as Awaited<ReturnType<typeof loader>>
  const [params, setParams] = useSearchParams()
  const set = (key: string, value: string | null) => setParams(p => { if (value) p.set(key, value); else p.delete(key); return p }, { replace: true })
  const mode = MODES.some(m => m[0] === params.get('elo')) ? params.get('elo') as Mode : 'direct', axis = (params.get('x') ?? '') in AXES ? params.get('x') as Axis : 'order'
  const way: Way = params.get('elo') === 'all' ? 'all' : mode
  const experiments = [...new Map((tree?.branches ?? []).flatMap(b => b.experiments).map(e => [e.id, e])).values()].reverse() // the newest first
  return (
    <Page title={t('模型', 'Models')} aside={<div className="bar switch" role="group" aria-label={t('视图', 'View')}>{VIEWS.map(([id, name]) => <button key={id} aria-pressed={view === id} onClick={() => setParams(p => { const next = new URLSearchParams(id ? { view: id } : {}); for (const key of ['m', 'base', 'model', 'experiment', 'elo', 'route']) p.getAll(key).forEach(v => next.append(key, v)); return next })}>{name}</button>)}</div>}>
      {ranking && view === 'compare' && <Compare c={comparison} ranking={ranking} onChange={(models, base) => setParams(new URL(comparePath(models, base ?? undefined), location.origin).searchParams)} />}
      {ranking && !view && tree && <List ranking={ranking} tree={tree} />}
      {view === 'tree' && tree && <>
        <div className="bar"><span className="muted">{t('Elo 评测模式', 'Elo of')}</span>{MODES.map(([id, name]) => <button key={id} aria-pressed={mode === id} onClick={() => set('elo', id === 'direct' ? null : id)}>{name}</button>)}
          <label><input type="checkbox" checked={params.has('kept')} onChange={e => set('kept', e.target.checked ? '1' : null)} /> {t('隐藏已淘汰模型', 'Hide dropped models')}</label>
          <label>{t('实验', 'Experiment')} <select value={params.get('experiment') ?? ''} onChange={e => set('experiment', e.target.value)}><option value="">{t('全部', 'All')}</option>{experiments.map(e => <option key={e.id} value={e.id}>{e.name}</option>)}</select></label>
          {params.get('experiment') && <Link to={experimentPath(params.get('experiment')!)}>{t('打开实验', 'Open the experiment')}</Link>}</div>
        <Tree key={params.has('kept') ? 'kept' : 'all'} tree={tree} mode={mode} chosen={params.get('model')} experiment={params.get('experiment')} onChoose={id => set('model', id)} hideDropped={params.has('kept')} /></>}
      {points && tree && <Scatter data={points} tree={tree} axis={axis} way={way} route={params.get('route') ?? ''} chosen={params.get('model')} experiment={params.get('experiment')}
        onAxis={a => set('x', a === 'order' ? null : a)} onWay={w => set('elo', w === 'direct' ? null : w)} onRoute={r => set('route', r)} onChoose={id => set('model', id)} />}
    </Page>
  )
}

const BEST = t('最优组：与首位的差异证据不足', 'Leading group: no clear difference from the first')
const BEHIND = t('显著落后', 'Clearly behind'), FEW = t('样本不足', 'Too few games')
const missing = (stick: 'd2' | 'd3') => t(`缺少对 ${stick.toUpperCase()} 评测`, `Not evaluated against ${stick.toUpperCase()}`)
const group = (p: RankedPlayer, stick: 'd2' | 'd3') => (p.leading ? BEST : !p[stick] ? missing(stick) : p.enough ? BEHIND : FEW)
const matches = (m: ModelLine, text: string) => `${m.name} ${m.sha256.slice(0, 16)} ${m.experiment?.name ?? ''} ${m.architecture ?? ''}`.toLowerCase().includes(text)

function List({ ranking, tree }: { ranking: Ranking; tree: TreeData }) {
  const [params, setParams] = useSearchParams()
  const mode = params.get('mode') === 'search' ? 'search' : params.get('mode') === 'untested' ? 'untested' : 'direct'
  const text = useDeferredValue((params.get('q') ?? '').trim().toLowerCase())
  const set = (key: string, value: string) => setParams(p => { if (value) p.set(key, value); else p.delete(key); return p }, { replace: true })
  const stick = mode === 'search' ? 'd3' : 'd2'
  const order = [BEST, BEHIND, FEW, missing(stick)]
  const players = mode === 'untested' ? [] : ranking[mode].filter(p => matches(p.model, text))
  const untested = ranking.untested.filter(m => matches(m, text))
  const picked = params.getAll('m'), isPicked = (m: ModelLine) => picked.some(x => m.sha256.startsWith(x))
  const pick = (m: ModelLine) => setParams(p => { const next = isPicked(m) ? picked.filter(x => !m.sha256.startsWith(x)) : [...picked, m.sha256.slice(0, 16)]; p.delete('m'); next.forEach(x => p.append('m', x)); return p }, { replace: true })
  const Pick = ({ m }: { m: ModelLine }) => <input type="checkbox" aria-label={t(`对比 ${m.name}`, `Compare ${m.name}`)} title={t('加入模型对比', 'Add to comparison')} checked={isPicked(m)} disabled={!isPicked(m) && picked.length >= MOST} onChange={() => pick(m)} />
  return (
    <>
      <div className="cards"><Leaders title={t('无搜索最优模型', 'Best model without search')} players={ranking.direct} stick="d2" /><Leaders title={t('搜索最优模型', 'Best model with search')} players={ranking.search} stick="d3" /></div>
      <div className="bar">
        {([['direct', t(`无搜索 ${ranking.direct.length}`, `No search ${ranking.direct.length}`)], ['search', t(`搜索 ${ranking.search.length}`, `Search ${ranking.search.length}`)], ['untested', t(`未评测 ${ranking.untested.length}`, `Not evaluated ${ranking.untested.length}`)]] as const).map(([key, label]) =>
          <button key={key} aria-pressed={mode === key} onClick={() => set('mode', key === 'direct' ? '' : key)}>{label}</button>)}
        <input type="search" value={params.get('q') ?? ''} onChange={e => set('q', e.target.value)} placeholder={t('名称、SHA-256 或实验', 'Name, SHA-256 or experiment')} aria-label={t('筛选模型', 'Filter models')} />
        {picked.length > 0 && <><Link className="go" to={comparePath(picked)}>{t(`对比所选 ${picked.length} 个模型`, `Compare the ${picked.length} selected models`)}</Link><button onClick={() => setParams(p => { p.delete('m'); p.delete('base'); return p }, { replace: true })}>{t('清除选择', 'Clear selection')}</button></>}
      </div>
      {mode !== 'untested' && <>
        <div className="row head"><span>{t('模型', 'Model')}</span><span>{t('对 Minimax D2 胜率', 'Win rate vs Minimax D2')}</span><span>{t('对 Minimax D3 胜率', 'Win rate vs Minimax D3')}</span></div>
        {order.map(title => { const found = players.filter(p => group(p, stick) === title); return found.length > 0 && (
          <section key={title}><h3 className="group">{title}</h3>
            {found.map(p => <div key={p.player} className="row"><span className="pickable"><Pick m={p.model} /><span><ModelName model={p.model} note={p.search || Object.keys(p.settings).length ? ` · ${how(p)}` : ''} /><Where tree={tree} sha={p.model.sha256} /></span></span>
              <RateBar value={p.d2} leading={p.leading} opponent="D2" from={0} counts /><RateBar value={p.d3} leading={p.leading} opponent="D3" from={0} counts /></div>)}
          </section>) })}
        <p className="muted">{t(`圆点为胜率，横线为 95% 置信区间（仅含对局抽样误差），竖虚线为 50%。完全相同的对局仅计一次。开发开局集用于模型选择，反复使用；验收开局集仅用于最终确认。两者有 ${ranking.overlap} 个相同局面，验收结果并非完全独立。`, `The dot is the win rate, the line its 95% interval (sampling error of the games only), the dashed vertical line 50%. Identical games count once. The development openings are for choosing between models and are used again and again; the acceptance openings only for the final check. ${ranking.overlap} positions are in both, so the acceptance results are not fully independent.`)}</p>
      </>}
      {mode === 'untested' && untested.map(m => <div key={m.sha256} className="row"><span className="pickable"><Pick m={m} /><span><ModelName model={m} /><Where tree={tree} sha={m.sha256} /></span></span><span>{m.experiment?.name}</span><span /></div>)}
      {(mode === 'untested' ? untested : players).length === 0 && <p>{t('无匹配模型，请调整筛选条件。', 'No matching models; please change the filters.')}</p>}
    </>
  )
}

/** A model's place in the tree, in one line under its name. */
function Where({ tree, sha }: { tree: TreeData; sha: string }) {
  const { card, branch, route } = placeOf(tree, sha)
  return card ? <small className="where"><i className={colourOf(tree, card.route)} title={route?.title} /><Link to={treePath(card.id)}>{card.title}</Link>{branch && branch.title !== card.title && <span className="muted"> · {branch.title}</span>}</small> : null
}
