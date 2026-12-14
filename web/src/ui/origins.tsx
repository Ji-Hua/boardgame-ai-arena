import { Fragment, useEffect, useState, type ReactNode } from 'react'
import { Link } from 'react-router-dom'
import { get, type DataRecipe, type Dataset, type Machine, type Network, type NetworkUse, type Progress, type RunLine, type Search, type Strength, type Test, type TrainedModel, type Training, type Who } from '../api'
import { count, how, many, millions, percent, seconds, STATUS, time } from '../text'
import { mainStrengths, modelPath, RateText, runPath, RunStatus, Verdict, type Section } from './parts'

// The terms for the recorded words. A word that is missing here is shown as it was recorded.
const METHOD: Record<string, string> = { dqn: 'DQN 强化学习', ppo: 'PPO 强化学习', imitation: '行为克隆', dagger: 'DAgger', value: '价值头回归', distillation: '搜索策略蒸馏', 'self-play': 'AlphaZero 自博弈' }
const TRAINS: Record<string, string> = { policy: '策略头', value: '价值头', both: '策略头 + 价值头', q: 'Q 网络' }
const TARGET: Record<string, string> = { move: '教师动作（硬标签）', visits: '访问次数分布', gumbel: 'Gumbel 改进策略', 'search value': '搜索根节点价值', outcome: '终局胜负', td: 'TD 目标' }
const LOSS: Record<string, string> = { 'cross-entropy': '交叉熵', 'mean squared error': 'MSE', 'cross-entropy and squared error': '策略交叉熵 + 价值 MSE', 'clipped policy gradient': 'PPO 截断策略梯度', 'clipped policy gradient and 0.3 × cross-entropy': 'PPO 截断策略梯度 + 0.3 × 示范交叉熵', 'double DQN': 'Double DQN TD 误差', DQN: 'DQN TD 误差' }
const REWARD: Record<string, string> = { 'win or loss': '终局胜负', 'win or loss, and the change of both shortest paths': '终局胜负 + 双方最短路变化塑形', 'win or loss, and a path potential': '终局胜负 + 最短路势函数塑形' }
const SCHEDULE: Record<string, string> = { constant: '恒定', 'warm-up, then cosine': '预热 + 余弦退火' }
const KEPT: Record<string, string> = { 'last epoch': '末轮权重', 'lowest held-out error': '验证误差最低', 'lowest held-out loss': '验证损失最低', 'highest held-out agreement': '验证一致率最高', 'highest held-out agreement over four reflections': '镜像集成验证一致率最高' }
const OTHER: Record<string, string> = { 'positions where the search changed the move are drawn more often': '对搜索修正动作的局面过采样', 'openings used for evaluation; most positions that were already decided': '剔除评测开局与多数胜负已定局面', 'recorded evaluation games': '评测对局中盘', 'the learner': '训练中的模型', itself: '自博弈', 'its own earlier versions': '历史版本', mixed: '混合对手池', Random: '随机策略' }
const CHANGE: Record<string, string> = { lr: '学习率', target: '监督目标', input: '输入', select: '模型选择', target_temperature: '目标温度' }
const METRIC: Record<string, [string, 'share' | 'number']> = { top1: ['Top-1 一致率 ↑', 'share'], reflected: ['Top-1 一致率（镜像集成）↑', 'share'], top5: ['Top-5 命中率 ↑', 'share'], walls: ['Top-1 一致率（放墙）↑', 'share'], optimal: ['等价最优动作率 ↑', 'share'], kl: ['KL 散度 ↓', 'number'], mse: ['价值 MSE ↓', 'number'], sign: ['胜负预测准确率 ↑', 'share'], greedy: ['对 Greedy 胜率 ↑', 'share'] }
const SET: Record<string, string> = { 'held-out games': '留出对局', 'new Minimax D2 games': '独立生成的 Minimax D2 对局', 'games against Greedy': '对 Greedy 对弈' }
const UNIT: Record<string, string> = { games: '局', epochs: '轮', updates: '步', positions: '局面' }
const LAYER: Record<string, string> = { conv: '卷积层', blocks: '残差块', block: '残差块', conv2: '双层卷积', pool: '全局池化', squeeze: '降维卷积', dense: '全连接层', moves: '策略头', kind: '动作类型头', value: '价值头' }
const say = (words: Record<string, string>, w: string) => words[w] ?? w
const list = (items: ReactNode[], between = '，') => items.filter(x => x || x === 0).map((x, i) => <Fragment key={i}>{i > 0 && between}{x}</Fragment>)
const share = (x: number) => `${percent(x).replace('.0', '')}%`
/** The first few of many, and a button for the rest. */
function useFirst<T>(items: T[], most: number): [T[], ReactNode] {
  const [all, setAll] = useState(false)
  return items.length <= most + 2 ? [items, null] : [all ? items : items.slice(0, most), <button className="more" onClick={() => setAll(!all)}>{all ? '收起' : `展开全部 ${items.length} 项`}</button>]
}
const unique = <T,>(items: T[], key: (t: T) => string) => [...new Map(items.map(i => [key(i), i])).values()]

export const searchName = (s: Search) => `${s.algorithm === 'puct' ? 'PUCT' : 'Gumbel'} ${s.simulations}`
const searchDetail = (s: Search) => [s.c_puct && `c_puct ${s.c_puct}`, s.considered && `根节点候选 ${s.considered}`, s.max_depth && `最大深度 ${s.max_depth}`, s.root_noise !== null && s.root_noise !== undefined && `根节点噪声 ${s.root_noise}`, s.mirror && '镜像集成'].filter(Boolean).join(' · ')

export function WhoName({ who, plain = false }: { who: Who; plain?: boolean }) {
  return <>{who.model ? <Link to={modelPath(who.model.id)}>{who.model.name}</Link> : say(OTHER, who.name ?? 'the learner')}
    {who.searches!.length > 0 && <span title={who.searches!.map(searchDetail).join('；')}> + {who.searches!.map(searchName).join(' / ')}</span>}
    {!plain && who.value && <>（价值网络 <Link to={modelPath(who.value.id)}>{who.value.name}</Link>）</>}{who.share && who.share < 0.999 && `（${share(who.share)}）`}</>
}
const people = (who: Who[] | undefined, plain = false) => list((who ?? []).map(w => <WhoName who={w} plain={plain} />), '、')
type Tile = Pick<Section, 'value' | 'note'>
const none = (note: string): Tile => ({ value: <span className="muted">无记录</span>, note })

// ---- 1 the data

/** Who made the games, in one phrase. */
function Played({ r }: { r: DataRecipe }) {
  if (r.kind === 'while learning') return <>在线采样，对手：{people(r.opponents, true)}{r.schedule && '（课程调度）'}</>
  const self = !r.opponents?.length || r.opponents.every(o => o.name === 'itself')
  return <>{people(r.players, true)}{self ? '，自博弈' : <> 对 {people(r.opponents, true)}</>}</>
}
const setsOf = (trainings: Training[]) => unique(trainings.flatMap(t => t.data), d => d.id)
const total = (sets: Dataset[], of: 'games' | 'positions' | 'seconds') => sets.reduce((n, d) => n + (d[of] ?? 0), 0)

export function dataTile(trainings: Training[]): Tile {
  const sets = setsOf(trainings)
  if (!sets.length) return none('旧系统未记录训练数据')
  const ways = unique(sets, d => JSON.stringify([d.recipe.kind, d.recipe.players, d.recipe.opponents])), games = total(sets, 'games'), positions = total(sets, 'positions')
  const against = unique(sets.flatMap(d => (d.recipe.opponents?.length ? d.recipe.opponents : [{ name: 'itself' } as Who])), o => o.model?.id ?? o.name ?? '')
  return {
    value: positions ? many(positions, '局面') : games ? `${count(games)} 局` : `${sets.length} 个数据集`,
    note: list([sets.length > 1 && `${sets.length} 个数据集`, positions > 0 && games > 0 && `${count(games)} 局`, ways.length === 1 ? <Played r={ways[0].recipe} /> : <>对手：{list(against.map(o => o.model?.name ?? say(OTHER, o.name ?? 'itself')), '、')}</>], ' · '),
  }
}

export function DataDetail({ trainings }: { trainings: Training[] }) {
  const sets = setsOf(trainings), [shown, more] = useFirst(sets, 5)
  if (!sets.length) return <p className="muted">旧系统未记录该训练使用的数据。</p>
  const weights = (d: Dataset) => [...new Set(trainings.flatMap(t => t.data.filter(x => x.id === d.id).map(x => x.weight)))].filter(w => w !== 1)
  const sampling = (r: DataRecipe) => [
    r.random_start && `随机开局 ≤ ${r.random_start} 步`, r.start_from && `起始局面：${say(OTHER, r.start_from)}${r.start_share && r.start_share < 1 ? `（${share(r.start_share)}）` : ''}`, r.sampled_moves && `前 ${r.sampled_moves} 步按访问次数采样`,
    r.random_moves !== null && r.random_moves !== undefined && (r.random_moves_end !== null && r.random_moves_end !== undefined ? `ε ${r.random_moves} → ${r.random_moves_end}` : `随机动作率 ${share(r.random_moves)}`), r.max_moves && `最大步数 ${r.max_moves}`, r.excluded && say(OTHER, r.excluded)].filter(Boolean)
  return (
    <><table className="text"><thead><tr><th>数据集</th><th>对局策略</th><th>标注来源</th><th>监督目标</th><th>采样配置</th><th>规模</th><th>生成耗时</th></tr></thead>
      <tbody>{shown.map(d => { const r = d.recipe; return (
        <tr key={d.id}><td>{d.run ? <Link to={runPath(d.run.id)}>{d.name}</Link> : <b>{d.name}</b>}<small>{time(d.created)}{weights(d).length > 0 && ` · 采样权重 ×${weights(d).join('、×')}`}</small></td>
          <td><Played r={r} />{r.players?.some(p => p.value) && <small>价值网络：{list(r.players.filter(p => p.value).map(p => p.value!.name), '、')}</small>}</td>
          <td>{r.teachers?.length ? people(r.teachers) : '对局结果'}{r.teachers?.some(t => t.searches!.length) && <small>{[...new Set(r.teachers.flatMap(t => t.searches!.map(searchDetail)))].join('；')}</small>}</td>
          <td>{(r.labels ?? []).map(l => <div key={l} className="whole">{say(TARGET, l)}</div>)}</td><td>{sampling(r).map((x, i) => <div key={i}>{x}</div>)}</td>
          <td className="figure">{d.games ? `${count(d.games)} 局` : '—'}{d.positions ? <small>{many(d.positions, '局面')}</small> : null}</td><td className="figure">{d.seconds ? seconds(d.seconds) : '—'}{d.seconds && d.games ? <small>{Number((d.games / d.seconds).toPrecision(2))} 局/秒</small> : null}</td></tr>) })}</tbody></table>{more}</>
  )
}

// ---- 2 the model and its search

/** Every search in use: while the data was made, and while the models were rated. */
function searches(trainings: Training[], strengths: Strength[]) {
  const data = unique(trainings.flatMap(t => [...t.data.flatMap(d => [...(d.recipe.teachers ?? []), ...(d.recipe.players ?? [])]), ...(t.recipe.teacher ? [t.recipe.teacher] : [])]).flatMap(w => w.searches ?? []), s => JSON.stringify(s))
  const rated = unique(strengths.filter(s => s.search), s => how(s)).sort((a, b) => a.search!.localeCompare(b.search!) * -1 || a.simulations! - b.simulations!)
  return { data, rated }
}
const brief = (s: { search: string | null; simulations: number | null }[]) => [['puct', 'PUCT'], ['gumbel', 'Gumbel']].map(([id, name]) => { const n = [...new Set(s.filter(x => x.search === id).map(x => x.simulations!))].sort((a, b) => a - b); return n.length ? `${name} ${n.join('/')}` : '' }).filter(Boolean).join('、')

export function modelTile(networks: Network[], trainings: Training[], strengths: Strength[]): Tile {
  const { data, rated } = searches(trainings, strengths), names = [...new Set(networks.map(n => n.title))]
  const sizes = networks.map(n => n.parameters), [low, high] = [millions(Math.min(...sizes)), millions(Math.max(...sizes))]
  return {
    value: names.length ? <>{names[0]}{names.length > 1 && <small> 等 {names.length} 种架构</small>}</> : <span className="muted">未保存模型</span>,
    note: list([names.length > 0 && `参数量 ${low === high ? low : `${low} – ${high}`}`, data.length > 0 && `数据搜索 ${brief(data.map(s => ({ search: s.algorithm, simulations: s.simulations })))}`, strengths.length > 0 && `评测 ${[strengths.some(s => !s.search) && '无搜索', brief(rated)].filter(Boolean).join('、')}`], ' · '),
  }
}

/** The layers from the board to the answers, with the number of parameters in each. */
export function NetworkView({ n }: { n: Network | NetworkUse }) {
  const heads = n.layers.filter(l => ['moves', 'kind', 'value'].includes(l.kind)), body = n.layers.filter(l => !heads.includes(l))
  return (
    <figure className="network"><figcaption>{n.title}<small>{count(n.parameters)} 参数</small></figcaption>
      <ol><li className="end"><b>输入</b><span>{n.planes ? `${n.planes} × 9 × 9` : `${n.inputs} 维向量`}</span><small>{n.planes === 11 ? '棋盘 + 距离平面' : n.planes ? '棋盘平面' : '棋盘特征'}</small></li>
        {body.map((l, i) => <li key={i}><b>{say(LAYER, l.kind)}</b><span>{l.text}</span><small>{many(l.parameters, '参数')}</small></li>)}
        <li className="heads">{heads.map((l, i) => <div key={i}><b>{say(LAYER, l.kind)}</b><span>{l.text}</span><small>{many(l.parameters, '参数')}</small></div>)}</li></ol>
      {n.timings.length > 0 && <p><small>单步推理耗时（Dev · CPU 单线程）：{n.timings.map(t => `${t.search ? `${t.search === 'puct' ? 'PUCT' : 'Gumbel'} ${t.simulations}` : '无搜索'} ${seconds(t.ms / 1000)}`).join(' · ')}</small></p>}
      {'models' in n && n.models.length > 0 && <p><small>对应模型：{list(n.models.slice(0, 6).map(m => <Link to={modelPath(m.id)}>{m.name}</Link>), '、')}{n.models.length > 6 && ` 等 ${n.models.length} 个`}</small></p>}
    </figure>
  )
}

export function ModelDetail({ networks, trainings, strengths }: { networks: NetworkUse[]; trainings: Training[]; strengths: Strength[] }) {
  const { data, rated } = searches(trainings, strengths)
  return <>
    <h3>网络结构</h3>
    {networks.slice(0, 2).map(n => <NetworkView key={n.key} n={n} />)}
    {networks.length > 2 && <details><summary>其余 {networks.length - 2} 种架构</summary>{networks.slice(2).map(n => <NetworkView key={n.key} n={n} />)}</details>}
    {!networks.length && <p className="muted">该训练未保存模型，无法还原网络结构。</p>}
    <h3>MCTS 搜索配置</h3>
    {data.length + rated.length > 0 || strengths.length > 0 ? <table><thead><tr><th>阶段</th><th>算法</th><th>参数</th></tr></thead><tbody>
      {data.map((s, i) => <tr key={i}><td>{i === 0 && '数据生成'}</td><td>{searchName(s)}</td><td><small>{searchDetail(s) || '—'}</small></td></tr>)}
      {strengths.length > 0 && <tr><td>对弈评测</td><td colSpan={2}>{[...(strengths.some(s => !s.search) ? ['无搜索'] : []), ...rated.map(how)].join('、')}</td></tr>}</tbody></table> : <p className="muted">未使用搜索。</p>}
  </>
}

// ---- 3 the training

interface Fact { label: string; key: string; value: ReactNode }
const number = (x: number) => (x < 0.001 ? x.toExponential().replace('e-', '×10⁻').replace(/(?<=⁻)\d+/, d => [...d].map(c => '⁰¹²³⁴⁵⁶⁷⁸⁹'[Number(c)]).join('')) : String(x))

/** A training as a list of facts, so that several trainings can be compared fact by fact. */
export function facts({ recipe: r, data }: Training): Fact[] {
  const out: Fact[] = [], add = (label: string, key: unknown, value: ReactNode) => { if (key !== null && key !== undefined && key !== '' && !(Array.isArray(key) && !key.length)) out.push({ label, key: JSON.stringify(key), value }) }
  add('训练范式', r.method, say(METHOD, r.method))
  add('训练模块', r.trains, say(TRAINS, r.trains))
  add('初始化', [r.start, r.parent?.id], r.start === 'random' ? '随机初始化' : <>{r.start === 'convolutions' ? '仅迁移卷积层：' : '继承权重：'}{r.parent ? <Link to={modelPath(r.parent.id)}>{r.parent.name}</Link> : '未记录'}</>)
  add('教师', r.teacher, r.teacher && <WhoName who={r.teacher} />)
  add('监督目标', r.targets, (r.targets ?? []).map(t => say(TARGET, t)).join('、'))
  add('损失函数', r.loss && [r.loss, r.value_weight], r.loss && `${say(LOSS, r.loss)}${r.value_weight ? `（λ = ${r.value_weight}）` : ''}`)
  add('奖励函数', r.reward && [r.reward, r.discount], r.reward && `${say(REWARD, r.reward)}${r.discount ? `，γ = ${r.discount}` : ''}`)
  add('优化器', r.optimizer && [r.optimizer, r.weight_decay], r.optimizer && `${r.optimizer}${r.weight_decay ? `，权重衰减 ${number(r.weight_decay)}` : ''}`)
  add('学习率', r.lr, (r.lr ?? []).map(number).join(' / '))
  add('学习率调度', r.schedule, r.schedule && say(SCHEDULE, r.schedule))
  add('批大小', r.batch, r.batch && count(r.batch))
  add('训练步数', [r.epochs, r.updates].filter(Boolean), [r.epochs && `${r.epochs} 轮`, r.updates && `${count(r.updates)} 步`].filter(Boolean).join(' / '))
  add('数据增强', r.reflections, '水平镜像')
  add('权重 EMA', r.average, r.average)
  add('采样策略', r.focus, r.focus && say(OTHER, r.focus))
  add('模型选择', r.kept, r.kept && say(KEPT, r.kept))
  add('随机种子', r.seed, r.seed)
  add('训练数据集', data.map(d => [d.id, d.weight]), data.map(d => `${d.name}${d.weight !== 1 ? ` ×${d.weight}` : ''}`).join('、'))
  return out
}

export function methodTile(trainings: Training[]): Tile {
  if (!trainings.length) return none('旧系统未记录训练配置')
  const methods = [...new Set(trainings.map(t => t.recipe.method))], times = (m: string) => trainings.filter(t => t.recipe.method === m).length
  // Whom the models copy: only a training that learns from somebody's moves or searches has a teacher.
  const teachers = unique(trainings.flatMap(t => (t.recipe.teacher ? [t.recipe.teacher] : t.recipe.method === 'distillation' ? setsOf([t]).flatMap(d => d.recipe.teachers ?? []) : [])), w => w.model?.id ?? w.name ?? '')
  const parents = unique(trainings.flatMap(t => (t.recipe.parent ? [t.recipe.parent] : [])), p => p.id), random = trainings.some(t => t.recipe.start === 'random')
  return {
    value: <>{say(METHOD, methods[0])}{methods.length > 1 && <small> 等 {methods.length} 种范式</small>}</>,
    note: list([methods.length > 1 && methods.map(m => `${say(METHOD, m)} ×${times(m)}`).join('、'), teachers.length > 0 && <>教师 <WhoName who={{ ...teachers[0], share: null }} plain />{teachers.length > 1 && ` 等 ${teachers.length} 个`}</>,
      list([random && '随机初始化', parents.length > 0 && <>继承 <Link to={modelPath(parents[0].id)}>{parents[0].name}</Link>{parents.length > 1 && ` 等 ${parents.length} 个模型`}</>], ' / ')], ' · '),
  }
}

export function MethodDetail({ trainings }: { trainings: { run: RunLine; training: Training }[] }) {
  const [shown, more] = useFirst(trainings, 6)
  if (!trainings.length) return <p className="muted">旧系统未记录训练配置。</p>
  const all = trainings.map(t => new Map(facts(t.training).map(f => [f.label, f]))), labels = [...new Set(all.flatMap(f => [...f.keys()]))]
  const same = labels.filter(l => new Set(all.map(f => f.get(l)?.key)).size === 1), differ = labels.filter(l => !same.includes(l))
  // The setting that most of the trainings have is written softly, so that the exceptions stand out.
  const usual = new Map(differ.map(l => { const keys = all.map(f => f.get(l)?.key), most = keys.reduce((a, b) => (keys.filter(k => k === b).length > keys.filter(k => k === a).length ? b : a)); return [l, keys.filter(k => k === most).length * 2 > keys.length ? most : null] }))
  const variants = trainings.flatMap(t => (t.training.recipe.variants ?? []).map(v => ({ ...v, run: t.run })))
  return <>
    {trainings.length > 1 && <h3>公共配置<small>{trainings.length} 次训练一致</small></h3>}
    <dl className="facts">{same.map(l => <div key={l}><dt>{l}</dt><dd>{all[0].get(l)!.value}</dd></div>)}</dl>
    {differ.length > 0 && <><h3>差异配置{[...usual.values()].some(u => u !== null) && <small>灰色为多数训练采用的取值</small>}</h3><table className="text"><thead><tr><th>训练</th>{differ.map(l => <th key={l}>{l}</th>)}</tr></thead>
      <tbody>{shown.map((t, i) => <tr key={t.run.id}><td><Link to={runPath(t.run.id)}>{t.run.name}</Link></td>{differ.map(l => <td key={l} className={all[i].get(l)?.key === usual.get(l) ? 'muted' : ''}>{all[i].get(l)?.value ?? '—'}</td>)}</tr>)}</tbody></table>{more}</>}
    {variants.length > 1 && <details><summary>并行变体 {variants.length} 组</summary><table><thead><tr><th>训练</th><th>变体</th><th>变更参数</th></tr></thead>
      <tbody>{variants.map((v, i) => <tr key={i}><td>{v.run.name}</td><td className="code">{v.name}</td><td>{Object.entries(v.changes).map(([k, x]) => `${say(CHANGE, k)} = ${typeof x === 'number' ? number(x) : typeof x === 'object' ? JSON.stringify(x) : x}`).join('，')}</td></tr>)}</tbody></table></details>}
  </>
}

// ---- 4 how the training went

const sum = (xs: (number | null | undefined)[]) => xs.reduce<number>((n, x) => n + (x ?? 0), 0)

/** trend: what the main loss did, if its curve is known. */
export function costTile(trainings: Training[], trend?: string): Tile {
  const learning = sum(trainings.map(t => t.cost.seconds)), playing = total(setsOf(trainings), 'seconds'), speed = trainings.map(t => t.cost.positions_per_second).filter((x): x is number => !!x)
  const [low, high] = [Math.min(...speed), Math.max(...speed)].map(x => count(Math.round(x)))
  if (!learning && !playing && !speed.length) return { value: <span className="muted">无耗时记录</span>, note: trend }
  return { value: learning ? <>{seconds(learning)}<small> 训练耗时</small></> : <>{seconds(playing)}<small> 数据生成</small></>, note: list([speed.length > 0 && `吞吐量 ${low === high ? low : `${low}–${high}`} 局面/秒`, trend, learning > 0 && playing > 0 && `数据生成 ${seconds(playing)}`], ' · ') }
}

export function CostDetail({ trainings }: { trainings: { run: RunLine; training: Training }[] }) {
  const rows = trainings.filter(t => Object.values(t.training.cost).some(v => v !== null)), [shown, more] = useFirst(rows, 6)
  if (!rows.length) return <p className="muted">未记录训练耗时与吞吐量。</p>
  const columns: [string, (t: Training) => ReactNode][] = [
    ['训练耗时', t => t.cost.seconds && seconds(t.cost.seconds)], ['单轮耗时', t => t.cost.seconds_per_epoch && seconds(t.cost.seconds_per_epoch)], ['吞吐量（局面/秒）', t => t.cost.positions_per_second && count(Math.round(t.cost.positions_per_second))],
    ['GPU 训练', t => t.cost.gpu_seconds && seconds(t.cost.gpu_seconds)], ['GPU 搜索', t => t.cost.gpu_search_seconds && seconds(t.cost.gpu_search_seconds)], ['并行模型数', t => t.cost.students],
  ]
  const used = columns.filter(([, of]) => rows.some(r => of(r.training)))
  return <><table><thead><tr>{rows.length > 1 && <th>训练</th>}{used.map(([name]) => <th key={name}>{name}</th>)}</tr></thead>
    <tbody>{shown.map(r => <tr key={r.run.id}>{rows.length > 1 && <td><Link to={runPath(r.run.id)}>{r.run.name}</Link></td>}{used.map(([name, of]) => <td key={name} className="figure">{of(r.training) || '—'}</td>)}</tr>)}</tbody></table>{more}</>
}

// ---- 5 the results

const direct = (m: TrainedModel) => m.strengths.find(s => !s.search && !Object.keys(s.settings).length)
export function resultTile(models: TrainedModel[], tests: Test[], named = true): Tile {
  const rated = models.flatMap(m => m.strengths.filter(s => s.elo !== null).map(s => ({ m, s }))), top = (xs: typeof rated) => xs.reduce<(typeof rated)[0] | null>((a, b) => (a && a.s.elo! >= b.s.elo! ? a : b), null)
  const plain = top(rated.filter(x => !x.s.search)), search = top(rated.filter(x => x.s.search)), greedy = tests.filter(t => t.metric === 'greedy').sort((a, b) => b.value - a.value)[0]
  const first = plain ?? search
  if (!first) return greedy ? { value: <>{percent(greedy.value)}%<small> 对 Greedy 胜率</small></>, note: '无 Minimax 对弈评测' } : { value: <span className="muted">未评测</span>, note: models.length ? `${models.length} 个模型待评测` : '未保存模型' }
  return {
    value: <>Elo {Math.round(first.s.elo!)}<small> {how(first.s)}</small></>,
    note: list([named && <Link to={modelPath(first.m.sha256)}>{first.m.name}</Link>, first.s.d2 && <>对 D2 <RateText value={first.s.d2} /></>, plain && search && <>{how(search.s)} Elo {Math.round(search.s.elo!)}{search.m.sha256 !== plain.m.sha256 && <>（<Link to={modelPath(search.m.sha256)}>{search.m.name}</Link>）</>}</>], ' · '),
  }
}

export function ResultDetail({ models, tests }: { models: TrainedModel[]; tests: Test[] }) {
  const before = unique(models.flatMap(m => (m.change ? [m.change.baseline] : [])), b => b.id)
  const rated = models.filter(m => m.strengths.length).sort((a, b) => (direct(b)?.elo ?? 0) - (direct(a)?.elo ?? 0)), rest = models.filter(m => !m.strengths.length), [shown, more] = useFirst(rated, 10)
  return <>
    <h3>对弈评测<small>{before.length > 0 && <>基线：{before.length === 1 ? <Link to={modelPath(before[0].id)}>{before[0].name}</Link> : '各模型的初始化来源'}；差值单位为胜率百分点</>}</small></h3>
    {rated.length > 0 ? <><table><thead><tr><th>模型</th><th>推理方式</th><th>Elo</th><th>对 Minimax D2 胜率</th><th>对 Minimax D3 胜率</th><th>相对基线（百分点）</th></tr></thead>
      <tbody>{shown.map(m => (models.length > 1 ? mainStrengths(m.strengths) : m.strengths).map((s, i) => { const d = difference(m, s); return (
        <tr key={s.player} className={i ? 'same' : ''}><td>{i === 0 && <Link to={modelPath(m.sha256)}>{m.name}</Link>}</td><td>{how(s)}</td><td className="figure">{s.elo === null ? '—' : Math.round(s.elo)}</td><td><RateText value={s.d2} /></td><td><RateText value={s.d3} /></td><td>{d ? <Verdict d={d} /> : <span className="muted">—</span>}</td></tr>) }))}</tbody></table>{more}</>
      : <p className="muted">{models.length ? '暂无 Minimax 对弈评测。' : '未保存模型，无对弈评测。'}</p>}
    {rated.length > 0 && rest.length > 0 && <details><summary>未评测模型 {rest.length} 个</summary><p>{list(rest.map(m => <Link to={modelPath(m.sha256)}>{m.name}</Link>), '、')}</p></details>}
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
  if (!tests.length) return <><h3>测试集指标</h3><p className="muted">无测试集记录。</p></>
  const write = (metric: string, v: number) => (METRIC[metric][1] === 'share' ? `${percent(v)}%` : v.toPrecision(3)), sets = [...new Set(columns.map(c => c.dataset))]
  return <><h3>测试集指标<small>{[sets.length === 1 && say(SET, sets[0]), tests.some(t => t.before !== null) && '括号内为初始化模型', '各训练的测试集不完全相同，跨训练比较以对弈评测为准'].filter(Boolean).join('；')}</small></h3>
    <table><thead><tr><th>模型</th>{columns.map(c => <th key={c.metric + c.dataset}>{METRIC[c.metric][0]}{sets.length > 1 && <small>{say(SET, c.dataset)}</small>}</th>)}</tr></thead>
      <tbody>{shown.map(m => <tr key={m.id}><td><Link to={modelPath(m.id)}>{m.name}</Link></td>{columns.map(c => { const t = tests.find(x => x.model.id === m.id && x.metric === c.metric && x.dataset === c.dataset); return <td key={c.metric + c.dataset} className="figure">{t ? <>{write(c.metric, t.value)}{t.before !== null && <span className="muted"> ({write(c.metric, t.before)})</span>}</> : '—'}</td> })}</tr>)}</tbody></table>{more}</>
}

// ---- 6 what is happening now

/** How far a run is, and when it should be done at the speed it has now. */
export function ProgressLine({ p }: { p: Progress | null }) {
  if (!p) return <span className="muted">暂无进度数据</span>
  const unit = say(UNIT, p.unit), left = p.total && p.per_second ? (p.total - p.done) / p.per_second : null, old = Date.now() / 1000 - p.updated
  return <span className="progress">{p.total ? <><progress max={p.total} value={p.done} aria-label="进度" /> {count(p.done)} / {count(p.total)} {unit}（{Math.floor((100 * p.done) / p.total)}%）</> : `${count(p.done)} ${unit}`}
    {left !== null && left > 0 && ` · 预计剩余 ${seconds(left)}`}<small>{old < 90 ? '刚刚更新' : `${seconds(old)}前更新`}</small></span>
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
  if (!busy) return <p className="muted">当前无运行中任务。</p>
  const parts = machine ? ([['GPU 利用率', machine.gpu], ['显存', machine.gpu_memory], ['CPU', machine.cpu], ['内存', machine.memory]] as const).filter(x => x[1] !== null) : []
  return <><ul className="runs">{runs.map(r => <li key={r.id} className="run"><div className="line"><RunStatus run={r} /><Link to={runPath(r.id)}>{r.name}</Link>{r.started && <small>启动于 {time(r.started)}</small>}</div><ProgressLine p={r.progress} /></li>)}</ul>
    {parts.length > 0 && <p>训练服务器负载：{parts.map(([name, v]) => `${name} ${Math.round(v!)}%`).join(' · ')}</p>}</>
}
export function statusTile(active: RunLine[], all: RunLine[]): Tile {
  const by = Object.entries(STATUS).map(([id, name]) => [name, all.filter(r => r.status === id).length] as const).filter(x => x[1]), counts = by.map(([name, n]) => `${n} ${name}`).join(' · ')
  if (active.length === 1) return { value: <RunStatus run={active[0]} />, note: <><ProgressLine p={active[0].progress} />{all.length > 1 && <div>{counts}</div>}</> }
  if (active.length) return { value: `${active.length} 个任务运行中`, note: counts }
  return all.length === 1 ? { value: by[0]?.[0] ?? '—', note: all[0].finished ? `结束于 ${time(all[0].finished)}` : undefined } : { value: '无运行中任务', note: counts }
}
