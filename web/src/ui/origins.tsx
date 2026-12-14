import { Fragment, useEffect, useState, type ReactNode } from 'react'
import { Link } from 'react-router-dom'
import { get, type DataRecipe, type Dataset, type Machine, type Network, type NetworkUse, type Progress, type RunLine, type Search, type Strength, type Test, type TrainedModel, type Training, type Who } from '../api'
import { count, how, millions, percent, seconds, STATUS, time } from '../text'
import { mainStrengths, modelPath, RateText, runPath, RunStatus, Verdict } from './parts'

// What the recorded words mean. A word that is missing here is shown as it was recorded.
const METHOD: Record<string, string> = { dqn: 'DQN 强化学习', ppo: 'PPO 强化学习', imitation: '模仿老师', dagger: 'DAgger：自己下，老师逐步纠正', value: '单独训练价值头', distillation: '蒸馏老师的搜索结果', 'self-play': 'AlphaZero 式自对弈' }
const TRAINS: Record<string, string> = { policy: '策略', value: '价值', both: '策略和价值', q: 'Q 值' }
const TARGET: Record<string, string> = { move: '老师选的着法', visits: '搜索访问次数的分布', gumbel: 'Gumbel 搜索改进后的策略', 'search value': '搜索得出的价值', outcome: '这盘棋的输赢', td: '下一步的 Q 值（TD）' }
const LOSS: Record<string, string> = { 'cross-entropy': '交叉熵', 'mean squared error': '均方误差', 'cross-entropy and squared error': '策略用交叉熵，价值用均方误差', 'clipped policy gradient': '截断的策略梯度（PPO）', 'clipped policy gradient and 0.3 × cross-entropy': '截断的策略梯度（PPO）+ 0.3 × 示范的交叉熵', 'double DQN': 'Double DQN 的 TD 误差', DQN: 'DQN 的 TD 误差' }
const REWARD: Record<string, string> = { 'win or loss': '只看输赢', 'win or loss, and the change of both shortest paths': '输赢，加上双方最短路的变化', 'win or loss, and a path potential': '输赢，加上最短路的势能' }
const SCHEDULE: Record<string, string> = { constant: '不变', 'warm-up, then cosine': '先预热，再按余弦下降' }
const KEPT: Record<string, string> = { 'last epoch': '最后一轮', 'lowest held-out error': '测试误差最低的一轮', 'lowest held-out loss': '测试损失最低的一轮', 'highest held-out agreement': '测试一致率最高的一轮', 'highest held-out agreement over four reflections': '四个镜像平均后测试一致率最高的一轮' }
const OTHER: Record<string, string> = { 'positions where the search changed the move are drawn more often': '搜索改变了着法的局面抽得更多', 'openings used for evaluation; most positions that were already decided': '去掉评测用的开局，以及多数已分胜负的局面', 'recorded evaluation games': '评测留下的棋局', 'the learner': '正在训练的模型', itself: '自己', 'its own earlier versions': '自己的旧版本', mixed: '几种对手混合', Random: '随机走子' }
const CHANGE: Record<string, string> = { lr: '学习率', target: '学习目标', input: '输入', select: '保留哪一轮', target_temperature: '目标温度' }
const METRIC: Record<string, [string, 'share' | 'number']> = { top1: ['和老师选同一步', 'share'], reflected: ['镜像平均后选同一步', 'share'], top5: ['老师的着法排在前 5', 'share'], walls: ['老师放墙时选同一步', 'share'], optimal: ['选到同样好的着法', 'share'], kl: ['KL（和老师的差距，越小越好）', 'number'], mse: ['价值误差（越小越好）', 'number'], sign: ['猜对谁赢', 'share'], greedy: ['对 Greedy 的胜率', 'share'] }
const SET: Record<string, string> = { 'held-out games': '没有用来训练的棋局', 'new Minimax D2 games': '新下的 Minimax D2 棋局', 'games against Greedy': '和 Greedy 对战' }
const UNIT: Record<string, string> = { games: '局', epochs: '轮', updates: '次更新', positions: '个局面' }
const LAYER: Record<string, string> = { conv: '卷积', blocks: '残差块', block: '残差块', conv2: '两层卷积', pool: '全局池化', squeeze: '压缩', dense: '全连接', moves: '策略头', kind: '先选走子或放墙', value: '价值头' }
const say = (words: Record<string, string>, w: string) => words[w] ?? w
const list = (items: ReactNode[], between = '，') => items.filter(x => x || x === 0).map((x, i) => <Fragment key={i}>{i > 0 && between}{x}</Fragment>)
/** The first few of many, and a button for the rest. */
function useFirst<T>(items: T[], most: number): [T[], ReactNode] {
  const [all, setAll] = useState(false)
  return items.length <= most + 2 ? [items, null] : [all ? items : items.slice(0, most), <button onClick={() => setAll(!all)}>{all ? `只看前 ${most} 行` : `显示全部 ${items.length} 行`}</button>]
}
const unique = <T,>(items: T[], key: (t: T) => string) => [...new Map(items.map(i => [key(i), i])).values()]

export const searchName = (s: Search) => `${s.algorithm === 'puct' ? 'PUCT' : 'Gumbel'} ${s.simulations} 次`
const searchDetail = (s: Search) => [s.c_puct && `探索系数 ${s.c_puct}`, s.considered && `根节点先看 ${s.considered} 个着法`, s.max_depth && `最深 ${s.max_depth} 步`, s.root_noise ? `根节点噪声 ${s.root_noise}` : s.root_noise === 0 && '根节点无噪声', s.mirror && '和镜像局面取平均'].filter(Boolean).join('，')

export function WhoName({ who, plain = false }: { who: Who; plain?: boolean }) {
  return <>{who.model ? <Link to={modelPath(who.model.id)}>{who.model.name}</Link> : say(OTHER, who.name ?? 'the learner')}
    {who.searches!.length > 0 && <span title={who.searches!.map(searchDetail).join('；')}> + {who.searches!.map(searchName).join('和 ')}搜索</span>}
    {!plain && who.value && <>（价值来自 <Link to={modelPath(who.value.id)}>{who.value.name}</Link>）</>}{who.share && who.share < 0.999 && `（${percent(who.share).replace('.0', '')}%）`}</>
}
const people = (who: Who[] | undefined, plain = false) => list((who ?? []).map(w => <WhoName who={w} plain={plain} />), '、')

// ---- 1 the data

/** Who made the games, in one phrase. */
function Played({ r }: { r: DataRecipe }) {
  if (r.kind === 'while learning') return <>边下边学，对手是 {people(r.opponents, true)}{r.schedule && '，对手逐步变强'}</>
  const self = !r.opponents?.length || r.opponents.every(o => o.name === 'itself')
  return <>{people(r.players, true)}{self ? '，自己对自己下' : <> 对 {people(r.opponents, true)}</>}</>
}
const size = (d: Dataset) => [d.games && `${count(d.games)} 局`, d.positions && `${millions(d.positions)}个局面`].filter(Boolean).join('、')
const setsOf = (trainings: Training[]) => unique(trainings.flatMap(t => t.data), d => d.id)

/** Many data sets in one phrase: how many models played, and against whom. */
function Mixed({ sets }: { sets: Dataset[] }) {
  const models = new Set(sets.flatMap(d => (d.recipe.players ?? []).map(p => p.model?.id ?? p.name))).size
  const against = unique(sets.flatMap(d => (d.recipe.opponents?.length ? d.recipe.opponents : [{ name: 'itself' } as Who])), o => o.model?.id ?? o.name ?? '')
  return <>{models > 1 ? `${models} 个模型下的棋` : people(sets[0].recipe.players, true)}，对手是 {list(against.map(o => (o.model ? o.model.name : say(OTHER, o.name ?? 'itself'))), '、')}</>
}

export function DataShort({ trainings }: { trainings: Training[] }) {
  const sets = setsOf(trainings)
  if (!sets.length) return <span className="muted">旧记录没有说明</span>
  const ways = unique(sets, d => JSON.stringify([d.recipe.kind, d.recipe.players, d.recipe.opponents]))
  const total = { games: sets.reduce((n, d) => n + (d.games ?? 0), 0), positions: sets.reduce((n, d) => n + (d.positions ?? 0), 0) }
  return <>{ways.length === 1 ? <Played r={ways[0].recipe} /> : ways.length === 2 ? list(ways.map(w => <Played r={w.recipe} />), '；') : <Mixed sets={sets} />}
    {sets.length > 1 && `，共 ${sets.length} 批`}{total.games > 0 && `，${sets.length > 1 ? '合计 ' : ''}${count(total.games)} 局`}{total.positions > 0 && `、${millions(total.positions)}个局面`}</>
}

export function DataDetail({ trainings }: { trainings: Training[] }) {
  const sets = setsOf(trainings), [shown, more] = useFirst(sets, 5)
  if (!sets.length) return <p className="muted">旧记录没有说明这次训练用了什么数据。</p>
  const weights = (d: Dataset) => [...new Set(trainings.flatMap(t => t.data.filter(x => x.id === d.id).map(x => x.weight)))].filter(w => w !== 1)
  return (
    <><div className="over"><table className="text"><thead><tr><th>数据</th><th>谁下的</th><th>谁来标注，标了什么</th><th>开局和走法</th><th>数量</th><th>下棋用时</th></tr></thead>
      <tbody>{shown.map(d => { const r = d.recipe; return (
        <tr key={d.id}><td>{d.run ? <Link to={runPath(d.run.id)}>{d.name}</Link> : d.name}{weights(d).length > 0 && <small> 抽取权重 {weights(d).join('、')}</small>}<br /><small>{time(d.created)}</small></td>
          <td><Played r={r} />{r.players?.some(p => p.value) && <small><br />价值来自 {list(r.players.filter(p => p.value).map(p => p.value!.name), '、')}</small>}</td>
          <td>{r.teachers?.length ? <>{people(r.teachers)}<br /></> : null}<small>{(r.labels ?? []).map(l => say(TARGET, l)).join('、')}</small>{r.teachers?.some(t => t.searches!.length) && <small><br />{[...new Set(r.teachers.flatMap(t => t.searches!.map(searchDetail)))].join('；')}</small>}</td>
          <td><small>{list([r.random_start && `开头最多 ${r.random_start} 步随机`, r.start_from && `${r.start_share && r.start_share < 1 ? `${percent(r.start_share).replace('.0', '')}% 的棋` : ''}从${say(OTHER, r.start_from)}接着下`, r.sampled_moves && `前 ${r.sampled_moves} 步按搜索次数抽样`,
            r.random_moves !== null && r.random_moves !== undefined && `随机走子 ${percent(r.random_moves).replace('.0', '')}%${r.random_moves_end !== null && r.random_moves_end !== undefined ? `，逐步降到 ${percent(r.random_moves_end).replace('.0', '')}%` : ''}`, r.max_moves && `一局最多 ${r.max_moves} 步`, r.excluded && say(OTHER, r.excluded)], '；')}</small></td>
          <td className="figure">{size(d) || '没有记录'}</td><td className="figure">{d.seconds ? seconds(d.seconds) : '—'}{d.seconds && d.games ? <small><br />每秒 {Number((d.games / d.seconds).toPrecision(2))} 局</small> : null}</td></tr>) })}</tbody></table></div>{more}</>
  )
}

// ---- 2 the model and its search

/** Every search in use: while the data was made, and while the models were rated. */
function searches(trainings: Training[], strengths: Strength[]) {
  const data = unique(trainings.flatMap(t => [...t.data.flatMap(d => [...(d.recipe.teachers ?? []), ...(d.recipe.players ?? [])]), ...(t.recipe.teacher ? [t.recipe.teacher] : [])]).flatMap(w => w.searches ?? []), s => JSON.stringify(s))
  const rated = unique(strengths.filter(s => s.search), s => how(s)).sort((a, b) => a.search!.localeCompare(b.search!) * -1 || a.simulations! - b.simulations!)
  return { data, rated }
}
const brief = (s: { search: string | null; simulations: number | null }[]) => [['puct', 'PUCT'], ['gumbel', 'Gumbel']].map(([id, name]) => { const n = [...new Set(s.filter(x => x.search === id).map(x => x.simulations))]; return n.length ? `${name} ${n.join('/')} 次` : '' }).filter(Boolean).join('、')

export function ModelShort({ networks, trainings, strengths }: { networks: Network[]; trainings: Training[]; strengths: Strength[] }) {
  const { data, rated } = searches(trainings, strengths)
  const names = [...new Set(networks.map(n => n.title))], sizes = (title: string) => { const all = networks.filter(n => n.title === title).map(n => n.parameters), [a, b] = [millions(Math.min(...all)), millions(Math.max(...all))]; return a === b ? a : `${a}到 ${b}` }
  return <>{names.length ? names.map(t => `${t}（${sizes(t)}参数）`).join('、') : <span className="muted">没有保存模型</span>}
    {data.length > 0 && <>；产生数据时用 {brief(data.map(s => ({ search: s.algorithm, simulations: s.simulations })))}搜索</>}{strengths.length > 0 && <>；评测时{rated.length ? <>用 {brief(rated)}搜索{strengths.some(s => !s.search) && '，也测不搜索'}</> : '不搜索'}</>}</>
}

/** The layers from the board to the answers, with the number of parameters in each. */
export function NetworkView({ n }: { n: Network | NetworkUse }) {
  const heads = n.layers.filter(l => ['moves', 'kind', 'value'].includes(l.kind)), body = n.layers.filter(l => !heads.includes(l))
  return (
    <figure className="network"><figcaption>{n.title}<small> {count(n.parameters)} 个参数{'models' in n && n.models.length > 0 && <> · 用它的模型：{list(n.models.slice(0, 6).map(m => <Link to={modelPath(m.id)}>{m.name}</Link>), '、')}{n.models.length > 6 && ` 等 ${n.models.length} 个`}</>}</small></figcaption>
      <ol><li className="end"><b>棋盘</b><span>{n.planes ? `${n.planes} 个 9×9 平面${n.planes === 11 ? '（含距离）' : ''}` : `${n.inputs} 个数`}</span></li>
        {body.map((l, i) => <li key={i}><b>{say(LAYER, l.kind)}</b><span>{l.text}</span><small>{millions(l.parameters)}参数</small></li>)}
        <li className="heads">{heads.map((l, i) => <div key={i}><b>{say(LAYER, l.kind)}</b><span>{l.text}</span><small>{millions(l.parameters)}参数</small></div>)}</li></ol>
      {n.timings.length > 0 && <p className="muted">走一步要：{n.timings.map(t => `${t.search ? `${t.search === 'puct' ? 'PUCT' : 'Gumbel'} ${t.simulations} 次 ` : '不搜索 '}${seconds(t.ms / 1000)}`).join(' · ')}。<small>Dev 上一个 CPU 线程。</small></p>}
    </figure>
  )
}

export function ModelDetail({ networks, trainings, strengths }: { networks: NetworkUse[]; trainings: Training[]; strengths: Strength[] }) {
  const { data, rated } = searches(trainings, strengths)
  return <>
    {networks.slice(0, 3).map(n => <NetworkView key={n.key} n={n} />)}
    {networks.length > 3 && <details><summary>另外 {networks.length - 3} 种网络</summary>{networks.slice(3).map(n => <NetworkView key={n.key} n={n} />)}</details>}
    {!networks.length && <p className="muted">没有保存下来的模型，所以看不到网络结构。</p>}
    <h3>搜索（MCTS）</h3>
    <dl><dt>产生数据时</dt><dd>{data.length ? data.map((s, i) => <div key={i}>{searchName(s)}<small> {searchDetail(s)}</small></div>) : '没有用搜索'}</dd>
      <dt>评测时</dt><dd>{strengths.length ? [...(strengths.some(s => !s.search) ? ['不搜索'] : []), ...rated.map(how)].join('；') : '还没有评测'}</dd></dl>
  </>
}

// ---- 3 the training

interface Fact { label: string; key: string; value: ReactNode }
const number = (x: number) => (x < 0.001 ? x.toExponential().replace('e-', '×10⁻').replace(/(?<=⁻)\d+/, d => [...d].map(c => '⁰¹²³⁴⁵⁶⁷⁸⁹'[Number(c)]).join('')) : String(x))

/** A training as a list of facts, so that several trainings can be compared fact by fact. */
function facts({ recipe: r, data }: Training): Fact[] {
  const out: Fact[] = [], add = (label: string, key: unknown, value: ReactNode) => { if (key !== null && key !== undefined && key !== '' && !(Array.isArray(key) && !key.length)) out.push({ label, key: JSON.stringify(key), value }) }
  add('方法', [r.method, r.trains], `${say(METHOD, r.method)}，训练${say(TRAINS, r.trains)}`)
  add('从哪里开始', [r.start, r.parent?.id], r.start === 'random' ? '随机初始化' : <>{r.start === 'convolutions' ? '只继承卷积层：' : '继承权重：'}{r.parent ? <Link to={modelPath(r.parent.id)}>{r.parent.name}</Link> : '没有记录是哪个'}</>)
  add('老师', r.teacher, r.teacher && <WhoName who={r.teacher} />)
  add('学什么', r.targets, (r.targets ?? []).map(t => say(TARGET, t)).join('、'))
  add('损失函数', r.loss && [r.loss, r.value_weight], r.loss && `${say(LOSS, r.loss)}${r.value_weight ? `，价值权重 ${r.value_weight}` : ''}`)
  add('奖励', r.reward && [r.reward, r.discount], r.reward && `${say(REWARD, r.reward)}${r.discount ? `，折扣 ${r.discount}` : ''}`)
  add('优化器', r.optimizer && [r.optimizer, r.weight_decay], r.optimizer && `${r.optimizer}${r.weight_decay ? `，权重衰减 ${number(r.weight_decay)}` : ''}`)
  add('学习率', [...(r.lr ?? []), r.schedule ?? ''].filter(Boolean), `${(r.lr ?? []).map(number).join('、')}${r.schedule ? `，${say(SCHEDULE, r.schedule)}` : ''}`)
  add('每批局面', r.batch, r.batch && count(r.batch))
  add('训练多久', [r.epochs, r.updates].filter(Boolean), [r.epochs && `${r.epochs} 轮`, r.updates && `${count(r.updates)} 次更新`].filter(Boolean).join('，'))
  add('镜像', r.reflections, '每个局面加上镜像')
  add('权重平均', r.average, `滑动平均 ${r.average}`)
  add('抽取局面', r.focus, r.focus && say(OTHER, r.focus))
  add('保留哪个', r.kept, r.kept && say(KEPT, r.kept))
  add('随机种子', r.seed, r.seed)
  add('数据', data.map(d => [d.id, d.weight]), data.map(d => `${d.name}${d.weight !== 1 ? ` ×${d.weight}` : ''}`).join('、'))
  return out
}

export function MethodShort({ trainings }: { trainings: Training[] }) {
  const way = (t: Training) => JSON.stringify([t.recipe.method, t.recipe.start, t.recipe.teacher?.model?.id ?? t.recipe.teacher?.name]), ways = unique(trainings, way)
  if (!ways.length) return <span className="muted">旧记录没有说明</span>
  const one = (t: Training) => { const r = t.recipe, teachers = r.teacher ? [r.teacher] : r.method !== 'distillation' ? [] : unique(setsOf(trainings.filter(x => way(x) === way(t))).flatMap(d => d.recipe.teachers ?? []), w => w.model?.id ?? w.name ?? ''); return <>{say(METHOD, r.method)}{teachers.length > 0 && <>，老师是 <WhoName who={teachers[0]} plain />{teachers.length > 1 && ` 等 ${teachers.length} 个`}</>}{r.start === 'random' ? '，从零开始' : r.parent && <>，从 <Link to={modelPath(r.parent.id)}>{r.parent.name}</Link> 的{r.start === 'convolutions' ? '卷积层' : '权重'}开始</>}</> }
  if (ways.length <= 2) return list(ways.map(one), '；')
  const methods = [...new Set(trainings.map(t => t.recipe.method))]
  return <>{methods.map(m => `${say(METHOD, m)} ${trainings.filter(t => t.recipe.method === m).length} 次`).join('、')}，起点或老师各不相同</>
}

export function MethodDetail({ trainings }: { trainings: { run: RunLine; training: Training }[] }) {
  const [shown, more] = useFirst(trainings, 6)
  if (!trainings.length) return <p className="muted">旧记录没有说明训练方法。</p>
  const all = trainings.map(t => new Map(facts(t.training).map(f => [f.label, f]))), labels = [...new Set(all.flatMap(f => [...f.keys()]))]
  const same = labels.filter(l => new Set(all.map(f => f.get(l)?.key)).size === 1), differ = labels.filter(l => !same.includes(l))
  const variants = trainings.flatMap(t => (t.training.recipe.variants ?? []).map(v => ({ ...v, run: t.run })))
  return <>
    {trainings.length > 1 && <p className="muted">{differ.length ? `${trainings.length} 次训练相同的地方：` : `${trainings.length} 次训练的设置完全一样：`}</p>}
    <dl>{same.map(l => <Fragment key={l}><dt>{l}</dt><dd>{all[0].get(l)!.value}</dd></Fragment>)}</dl>
    {differ.length > 0 && <><p className="muted">不同的地方：</p><div className="over"><table className="text"><thead><tr><th>训练</th>{differ.map(l => <th key={l}>{l}</th>)}</tr></thead>
      <tbody>{shown.map((t, i) => <tr key={t.run.id}><td><Link to={runPath(t.run.id)}>{t.run.name}</Link></td>{differ.map(l => <td key={l}>{all[i].get(l)?.value ?? <span className="muted">—</span>}</td>)}</tr>)}</tbody></table></div>{more}</>}
    {variants.length > 1 && <details><summary>同时试了 {variants.length} 种设置</summary><table><thead><tr><th>训练</th><th>名字</th><th>改了什么</th></tr></thead>
      <tbody>{variants.map((v, i) => <tr key={i}><td>{v.run.name}</td><td className="code">{v.name}</td><td>{Object.entries(v.changes).map(([k, x]) => `${say(CHANGE, k)} ${typeof x === 'number' ? number(x) : typeof x === 'object' ? JSON.stringify(x) : x}`).join('，')}</td></tr>)}</tbody></table></details>}
  </>
}

// ---- 4 how the training went

const sum = (xs: (number | null | undefined)[]) => xs.reduce<number>((n, x) => n + (x ?? 0), 0)

export function CostShort({ trainings }: { trainings: Training[] }) {
  const learning = sum(trainings.map(t => t.cost.seconds)), playing = sum(setsOf(trainings).map(d => d.seconds)), speed = trainings.map(t => t.cost.positions_per_second).filter((x): x is number => !!x)
  const parts = [learning > 0 && `学习共 ${seconds(learning)}`, speed.length > 0 && `每秒学 ${millions(Math.round(Math.min(...speed)))}${Math.max(...speed) > 1.3 * Math.min(...speed) ? `到 ${millions(Math.round(Math.max(...speed)))}` : ''}个局面`, playing > 0 && `下棋共 ${seconds(playing)}`].filter(Boolean)
  return parts.length ? <>{parts.join('，')}</> : <span className="muted">没有记录速度</span>
}

export function CostDetail({ trainings }: { trainings: { run: RunLine; training: Training }[] }) {
  const rows = trainings.filter(t => Object.values(t.training.cost).some(v => v !== null)), [shown, more] = useFirst(rows, 6)
  if (!rows.length) return <p className="muted">没有记录训练用时。</p>
  const columns: [string, (t: Training) => ReactNode][] = [
    ['学习用时', t => t.cost.seconds && seconds(t.cost.seconds)], ['每轮', t => t.cost.seconds_per_epoch && seconds(t.cost.seconds_per_epoch)], ['每秒局面', t => t.cost.positions_per_second && count(Math.round(t.cost.positions_per_second))],
    ['GPU 学习', t => t.cost.gpu_seconds && seconds(t.cost.gpu_seconds)], ['GPU 搜索', t => t.cost.gpu_search_seconds && seconds(t.cost.gpu_search_seconds)], ['同时训练的模型', t => t.cost.students],
  ]
  const used = columns.filter(([, of]) => rows.some(r => of(r.training)))
  return <><div className="over"><table><thead><tr>{rows.length > 1 && <th>训练</th>}{used.map(([name]) => <th key={name}>{name}</th>)}</tr></thead>
    <tbody>{shown.map(r => <tr key={r.run.id}>{rows.length > 1 && <td><Link to={runPath(r.run.id)}>{r.run.name}</Link></td>}{used.map(([name, of]) => <td key={name} className="figure">{of(r.training) || '—'}</td>)}</tr>)}</tbody></table></div>{more}</>
}

// ---- 5 the results

const direct = (m: TrainedModel) => m.strengths.find(s => !s.search && !Object.keys(s.settings).length)
export function ResultShort({ models, tests }: { models: TrainedModel[]; tests: Test[] }) {
  const rated = models.flatMap(m => m.strengths.filter(s => s.elo !== null).map(s => ({ m, s }))), top = (xs: typeof rated) => xs.reduce<(typeof rated)[0] | null>((a, b) => (a && a.s.elo! >= b.s.elo! ? a : b), null)
  const plain = top(rated.filter(x => !x.s.search)), search = top(rated.filter(x => x.s.search)), greedy = tests.filter(t => t.metric === 'greedy').sort((a, b) => b.value - a.value)[0]
  if (!plain && !search) return greedy ? <>对 Greedy 最多赢 {percent(greedy.value)}%，没有和 Minimax 对战的记录</> : <span className="muted">{models.length ? '模型还没有对战评测' : '没有留下模型'}</span>
  return <>{plain && <>不搜索最好的是 <Link to={modelPath(plain.m.sha256)}>{plain.m.name}</Link>，Elo {Math.round(plain.s.elo!)}，对 D2 <RateText value={plain.s.d2} /></>}{plain && search && '；'}
    {search && <>{how(search.s)}最高 Elo {Math.round(search.s.elo!)}{search.m.sha256 !== plain?.m.sha256 && <>（<Link to={modelPath(search.m.sha256)}>{search.m.name}</Link>）</>}</>}</>
}

export function ResultDetail({ models, tests }: { models: TrainedModel[]; tests: Test[] }) {
  const before = unique(models.flatMap(m => (m.change ? [m.change.baseline] : [])), b => b.id)
  const rated = models.filter(m => m.strengths.length).sort((a, b) => (direct(b)?.elo ?? 0) - (direct(a)?.elo ?? 0)), rest = models.filter(m => !m.strengths.length), [shown, more] = useFirst(rated, 10)
  return <>
    <h3>对战</h3>
    {rated.length > 0 ? <>{before.length > 0 && <p className="muted">“比之前”是胜率相差的百分点，{before.length === 1 ? <>和 <Link to={modelPath(before[0].id)}>{before[0].name}</Link> 相比。</> : '和它开始训练时的那个模型相比。'}</p>}<div className="over"><table><thead><tr><th>模型</th><th>下法</th><th>Elo</th><th>对 Minimax D2</th><th>对 Minimax D3</th><th>比之前</th></tr></thead>
      <tbody>{shown.map(m => (models.length > 1 ? mainStrengths(m.strengths) : m.strengths).map((s, i) => { const d = difference(m, s); return (
        <tr key={s.player}><td>{i === 0 && <Link to={modelPath(m.sha256)}>{m.name}</Link>}</td><td>{how(s)}</td><td className="figure">{s.elo === null ? '—' : Math.round(s.elo)}</td><td><RateText value={s.d2} /></td><td><RateText value={s.d3} /></td><td>{d ? <Verdict d={d} /> : <span className="muted">—</span>}</td></tr>) }))}</tbody></table></div>{more}</>
      : <p className="muted">{models.length ? '这些模型还没有和 Minimax 对战过。' : '没有留下模型，所以没有对战成绩。'}</p>}
    {rated.length > 0 && rest.length > 0 && <details><summary>另有 {rest.length} 个模型没有对战评测</summary><p>{list(rest.map(m => <Link to={modelPath(m.sha256)}>{m.name}</Link>), '、')}</p></details>}
    <TestTable tests={tests} />
  </>
}
const difference = (m: TrainedModel, s: Strength) => {
  const same = Object.keys(s.settings).length ? [] : (m.change?.differences ?? []).filter(d => d.search === s.search && d.simulations === s.simulations)
  return same.find(d => d.opponent === (s.search ? 'D3' : 'D2')) ?? same[0]
}

/** What the models score on positions they never learned from. In brackets: the model they started from. */
export function TestTable({ tests }: { tests: Test[] }) {
  const columns = Object.keys(METRIC).flatMap(metric => unique(tests.filter(t => t.metric === metric), t => t.dataset).map(t => ({ metric, dataset: t.dataset }))), models = unique(tests.map(t => t.model), m => m.id), [shown, more] = useFirst(models, 10)
  if (!tests.length) return <><h3>测试集</h3><p className="muted">没有测试集成绩。</p></>
  const write = (metric: string, v: number) => (METRIC[metric][1] === 'share' ? `${percent(v)}%` : String(Number(v.toPrecision(3)))), sets = [...new Set(columns.map(c => c.dataset))]
  return <><h3>测试集</h3><p className="muted">{sets.length === 1 && `在${say(SET, sets[0])}上测得。`}{tests.some(t => t.before !== null) && '括号里是出发时的模型。'}不同训练的测试棋局不一定相同，跨训练比较请看对战。</p>
    <div className="over"><table><thead><tr><th>模型</th>{columns.map(c => <th key={c.metric + c.dataset}>{METRIC[c.metric][0]}{sets.length > 1 && <small><br />{say(SET, c.dataset)}</small>}</th>)}</tr></thead>
      <tbody>{shown.map(m => <tr key={m.id}><td><Link to={modelPath(m.id)}>{m.name}</Link></td>{columns.map(c => { const t = tests.find(x => x.model.id === m.id && x.metric === c.metric && x.dataset === c.dataset); return <td key={c.metric + c.dataset} className="figure">{t ? <>{write(c.metric, t.value)}{t.before !== null && <small> ({write(c.metric, t.before)})</small>}</> : '—'}</td> })}</tr>)}</tbody></table></div>{more}</>
}

// ---- 6 what is happening now

/** How far a run is, and when it should be done at the speed it has now. */
export function ProgressLine({ p }: { p: Progress | null }) {
  if (!p) return <span className="muted">还没有进度</span>
  const unit = say(UNIT, p.unit), left = p.total && p.per_second ? (p.total - p.done) / p.per_second : null, old = Date.now() / 1000 - p.updated
  return <span className="progress">{p.total ? <><progress max={p.total} value={p.done} aria-label="进度" /> {count(p.done)} / {count(p.total)} {unit}（{Math.floor((100 * p.done) / p.total)}%）</> : `${count(p.done)} ${unit}`}
    {left !== null && left > 0 && `，大约还要 ${seconds(left)}`}<small> {old < 90 ? '刚刚更新' : `${seconds(old)}前更新`}</small></span>
}

export function Running({ runs }: { runs: RunLine[] }) {
  const [machine, setMachine] = useState<Machine | null>(null)
  const busy = runs.length > 0
  useEffect(() => {
    if (!busy) return
    const load = () => { if (document.visibilityState === 'visible') get<Machine>('machine').then(setMachine, () => setMachine(null)) }
    load(); const timer = setInterval(load, 15_000)
    return () => clearInterval(timer)
  }, [busy])
  if (!busy) return <p className="muted">现在没有在运行。</p>
  const parts = machine ? ([['GPU', machine.gpu], ['显存', machine.gpu_memory], ['CPU', machine.cpu], ['内存', machine.memory]] as const).filter(x => x[1] !== null) : []
  return <><ul className="runs">{runs.map(r => <li key={r.id} className="run"><div className="line"><RunStatus run={r} /><Link to={runPath(r.id)}>{r.name}</Link>{r.started && <small>{time(r.started)} 开始</small>}</div><ProgressLine p={r.progress} /></li>)}</ul>
    {parts.length > 0 && <p>训练机现在：{parts.map(([name, v]) => `${name} ${Math.round(v!)}%`).join(' · ')}</p>}</>
}
export const StatusShort = ({ runs, all }: { runs: RunLine[]; all: RunLine[] }) => {
  if (runs.length === 1) return <><RunStatus run={runs[0]} /> <ProgressLine p={runs[0].progress} /></>
  if (runs.length) return <>{runs.length} 个正在进行，{all.length - runs.length} 个已经结束</>
  const by = Object.entries(STATUS).map(([id, name]) => [name, all.filter(r => r.status === id).length] as const).filter(x => x[1])
  return <>没有在运行{all.length > 1 ? `：${by.map(([name, n]) => `${n} 个${name}`).join('、')}` : by[0] && `：${by[0][0]}`}</>
}

// ---- the frame: six questions, a line for each, then the details

export interface Question { id: string; title: string; short: ReactNode; detail: ReactNode }

export function Questions({ items, first }: { items: Question[]; first: string | null }) {
  const order = first ? [...items.filter(i => i.id === first), ...items.filter(i => i.id !== first)] : items
  return <>
    <ol className="answers">{order.map(q => <li key={q.id}><a href={`#${q.id}`}>{q.title}</a><span>{q.short}</span></li>)}</ol>
    {order.map(q => <section key={q.id} id={q.id} className="question"><h2>{q.title}</h2>{q.detail}</section>)}
  </>
}
