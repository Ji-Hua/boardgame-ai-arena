import { Fragment, useEffect, useState, type ReactNode } from 'react'
import { Link } from 'react-router-dom'
import { get, type DataRecipe, type Dataset, type Machine, type Network, type NetworkUse, type Progress, type RunLine, type Search, type Strength, type Test, type TrainedModel, type Training, type Who } from '../api'
import { t } from '../lang'
import { count, how, many, millions, percent, seconds, STATUS, time } from '../text'
import { mainStrengths, modelPath, RateText, runPath, RunStatus, Verdict, type Section } from './parts'

// The terms for the recorded words. A word that is missing here is shown as it was recorded.
const METHOD: Record<string, string> = t({ dqn: 'DQN 强化学习', ppo: 'PPO 强化学习', imitation: '行为克隆', dagger: 'DAgger', value: '价值头回归', distillation: '搜索策略蒸馏', 'self-play': 'AlphaZero 自博弈' }, { dqn: 'DQN reinforcement learning', ppo: 'PPO reinforcement learning', imitation: 'behavior cloning', dagger: 'DAgger', value: 'value-head regression', distillation: 'search policy distillation', 'self-play': 'AlphaZero self-play' })
const TRAINS: Record<string, string> = t({ policy: '策略头', value: '价值头', both: '策略头 + 价值头', q: 'Q 网络' }, { policy: 'policy head', value: 'value head', both: 'policy head + value head', q: 'Q network' })
const TARGET: Record<string, string> = t({ move: '教师动作（硬标签）', visits: '访问次数分布', gumbel: 'Gumbel 改进策略', 'search value': '搜索根节点价值', outcome: '终局胜负', td: 'TD 目标' }, { move: 'teacher move (hard label)', visits: 'visit-count distribution', gumbel: 'Gumbel improved policy', 'search value': 'search root value', outcome: 'game outcome', td: 'TD target' })
const LOSS: Record<string, string> = t({ 'cross-entropy': '交叉熵', 'mean squared error': 'MSE', 'cross-entropy and squared error': '策略交叉熵 + 价值 MSE', 'clipped policy gradient': 'PPO 截断策略梯度', 'clipped policy gradient and 0.3 × cross-entropy': 'PPO 截断策略梯度 + 0.3 × 示范交叉熵', 'double DQN': 'Double DQN TD 误差', DQN: 'DQN TD 误差' }, { 'cross-entropy': 'cross-entropy', 'mean squared error': 'MSE', 'cross-entropy and squared error': 'policy cross-entropy + value MSE', 'clipped policy gradient': 'PPO clipped policy gradient', 'clipped policy gradient and 0.3 × cross-entropy': 'PPO clipped policy gradient + 0.3 × demonstration cross-entropy', 'double DQN': 'Double DQN TD error', DQN: 'DQN TD error' })
const REWARD: Record<string, string> = t({ 'win or loss': '终局胜负', 'win or loss, and the change of both shortest paths': '终局胜负 + 双方最短路变化塑形', 'win or loss, and a path potential': '终局胜负 + 最短路势函数塑形' }, { 'win or loss': 'game outcome', 'win or loss, and the change of both shortest paths': 'game outcome + shaping by the change of both shortest paths', 'win or loss, and a path potential': 'game outcome + shortest-path potential shaping' })
const SCHEDULE: Record<string, string> = t({ constant: '恒定', 'warm-up, then cosine': '预热 + 余弦退火' }, { constant: 'constant', 'warm-up, then cosine': 'warm-up + cosine annealing' })
const KEPT: Record<string, string> = t({ 'last epoch': '末轮权重', 'lowest held-out error': '验证误差最低', 'lowest held-out loss': '验证损失最低', 'highest held-out agreement': '验证一致率最高', 'highest held-out agreement over four reflections': '镜像集成验证一致率最高' }, { 'last epoch': 'weights of the last epoch', 'lowest held-out error': 'lowest validation error', 'lowest held-out loss': 'lowest validation loss', 'highest held-out agreement': 'highest validation agreement', 'highest held-out agreement over four reflections': 'highest validation agreement with mirror ensemble' })
const OTHER: Record<string, string> = t({ 'positions where the search changed the move are drawn more often': '对搜索修正动作的局面过采样', 'openings used for evaluation; most positions that were already decided': '剔除评测开局与多数胜负已定局面', 'recorded evaluation games': '评测对局中盘', 'the learner': '训练中的模型', itself: '自博弈', 'its own earlier versions': '历史版本', mixed: '混合对手池', Random: '随机策略' }, { 'positions where the search changed the move are drawn more often': 'oversampling positions where the search corrected the move', 'openings used for evaluation; most positions that were already decided': 'evaluation openings and most already-decided positions excluded', 'recorded evaluation games': 'middlegames of evaluation games', 'the learner': 'the model being trained', itself: 'self-play', 'its own earlier versions': 'earlier versions', mixed: 'mixed opponent pool', Random: 'random policy' })
const CHANGE: Record<string, string> = t({ lr: '学习率', target: '监督目标', input: '输入', select: '模型选择', target_temperature: '目标温度' }, { lr: 'learning rate', target: 'supervised target', input: 'input', select: 'model selection', target_temperature: 'target temperature' })
const METRIC: Record<string, [string, 'share' | 'number']> = t({ top1: ['Top-1 一致率 ↑', 'share'], reflected: ['Top-1 一致率（镜像集成）↑', 'share'], top5: ['Top-5 命中率 ↑', 'share'], walls: ['Top-1 一致率（放墙）↑', 'share'], optimal: ['等价最优动作率 ↑', 'share'], kl: ['KL 散度 ↓', 'number'], mse: ['价值 MSE ↓', 'number'], sign: ['胜负预测准确率 ↑', 'share'], greedy: ['对 Greedy 胜率 ↑', 'share'] }, { top1: ['top-1 agreement ↑', 'share'], reflected: ['top-1 agreement (mirror ensemble) ↑', 'share'], top5: ['top-5 accuracy ↑', 'share'], walls: ['top-1 agreement (walls) ↑', 'share'], optimal: ['equally optimal move rate ↑', 'share'], kl: ['KL divergence ↓', 'number'], mse: ['value MSE ↓', 'number'], sign: ['outcome prediction accuracy ↑', 'share'], greedy: ['win rate vs Greedy ↑', 'share'] })
const SET: Record<string, string> = t({ 'held-out games': '留出对局', 'new Minimax D2 games': '独立生成的 Minimax D2 对局', 'games against Greedy': '对 Greedy 对弈' }, { 'held-out games': 'held-out games', 'new Minimax D2 games': 'independently generated Minimax D2 games', 'games against Greedy': 'games against Greedy' })
const UNIT: Record<string, string> = t({ games: '局', epochs: '轮', updates: '步', positions: '局面' }, { games: 'games', epochs: 'epochs', updates: 'updates', positions: 'positions' })
const LAYER: Record<string, string> = t({ conv: '卷积层', blocks: '残差块', block: '残差块', conv2: '双层卷积', pool: '全局池化', squeeze: '降维卷积', dense: '全连接层', moves: '策略头', kind: '动作类型头', value: '价值头' }, { conv: 'convolution', blocks: 'residual blocks', block: 'residual block', conv2: 'double convolution', pool: 'global pooling', squeeze: 'reducing convolution', dense: 'fully connected', moves: 'policy head', kind: 'move-type head', value: 'value head' })
const say = (words: Record<string, string>, w: string) => words[w] ?? w
const list = (items: ReactNode[], between = t('，', ', ')) => items.filter(x => x || x === 0).map((x, i) => <Fragment key={i}>{i > 0 && between}{x}</Fragment>)
const share = (x: number) => `${percent(x).replace('.0', '')}%`
/** The first few of many, and a button for the rest. */
function useFirst<T>(items: T[], most: number): [T[], ReactNode] {
  const [all, setAll] = useState(false)
  return items.length <= most + 2 ? [items, null] : [all ? items : items.slice(0, most), <button className="more" onClick={() => setAll(!all)}>{all ? t('收起', 'Show fewer') : t(`展开全部 ${items.length} 项`, `Show all ${items.length}`)}</button>]
}
const unique = <T,>(items: T[], key: (t: T) => string) => [...new Map(items.map(i => [key(i), i])).values()]

export const searchName = (s: Search) => `${s.algorithm === 'puct' ? 'PUCT' : 'Gumbel'} ${s.simulations}`
const searchDetail = (s: Search) => [s.c_puct && `c_puct ${s.c_puct}`, s.considered && t(`根节点候选 ${s.considered}`, `root candidates ${s.considered}`), s.max_depth && t(`最大深度 ${s.max_depth}`, `max depth ${s.max_depth}`), s.root_noise !== null && s.root_noise !== undefined && t(`根节点噪声 ${s.root_noise}`, `root noise ${s.root_noise}`), s.mirror && t('镜像集成', 'mirror ensemble')].filter(Boolean).join(' · ')

export function WhoName({ who, plain = false }: { who: Who; plain?: boolean }) {
  return <>{who.model ? <Link to={modelPath(who.model.id)}>{who.model.name}</Link> : say(OTHER, who.name ?? 'the learner')}
    {who.searches!.length > 0 && <span title={who.searches!.map(searchDetail).join(t('；', '; '))}> + {who.searches!.map(searchName).join(' / ')}</span>}
    {!plain && who.value && <>{t('（价值网络 ', ' (value network ')}<Link to={modelPath(who.value.id)}>{who.value.name}</Link>{t('）', ')')}</>}{who.share && who.share < 0.999 && t(`（${share(who.share)}）`, ` (${share(who.share)})`)}</>
}
const people = (who: Who[] | undefined, plain = false) => list((who ?? []).map(w => <WhoName who={w} plain={plain} />), t('、', ', '))
type Tile = Pick<Section, 'value' | 'note'>
const none = (note: string): Tile => ({ value: <span className="muted">{t('无记录', 'Not recorded')}</span>, note })

// ---- 1 the data

/** Who made the games, in one phrase. */
function Played({ r }: { r: DataRecipe }) {
  if (r.kind === 'while learning') return <>{t('在线采样，对手：', 'Sampled while learning; opponents: ')}{people(r.opponents, true)}{r.schedule && t('（课程调度）', ' (curriculum)')}</>
  const self = !r.opponents?.length || r.opponents.every(o => o.name === 'itself')
  return <>{people(r.players, true)}{self ? t('，自博弈', ', self-play') : <> {t('对', 'vs')} {people(r.opponents, true)}</>}</>
}
const setsOf = (trainings: Training[]) => unique(trainings.flatMap(t => t.data), d => d.id)
const total = (sets: Dataset[], of: 'games' | 'positions' | 'seconds') => sets.reduce((n, d) => n + (d[of] ?? 0), 0)

export function dataTile(trainings: Training[]): Tile {
  const sets = setsOf(trainings)
  if (!sets.length) return none(t('旧系统未记录训练数据', 'The old system did not record the training data'))
  const ways = unique(sets, d => JSON.stringify([d.recipe.kind, d.recipe.players, d.recipe.opponents])), games = total(sets, 'games'), positions = total(sets, 'positions')
  const against = unique(sets.flatMap(d => (d.recipe.opponents?.length ? d.recipe.opponents : [{ name: 'itself' } as Who])), o => o.model?.id ?? o.name ?? '')
  return {
    value: positions ? many(positions, t('局面', 'positions')) : games ? t(`${count(games)} 局`, `${count(games)} games`) : t(`${sets.length} 个数据集`, `${sets.length} data sets`),
    note: list([sets.length > 1 && t(`${sets.length} 个数据集`, `${sets.length} data sets`), positions > 0 && games > 0 && t(`${count(games)} 局`, `${count(games)} games`), ways.length === 1 ? <Played r={ways[0].recipe} /> : <>{t('对手：', 'Opponents: ')}{list(against.map(o => o.model?.name ?? say(OTHER, o.name ?? 'itself')), t('、', ', '))}</>], ' · '),
  }
}

export function DataDetail({ trainings }: { trainings: Training[] }) {
  const sets = setsOf(trainings), [shown, more] = useFirst(sets, 5)
  if (!sets.length) return <p className="muted">{t('旧系统未记录该训练使用的数据。', 'The old system did not record the data this training used.')}</p>
  const weights = (d: Dataset) => [...new Set(trainings.flatMap(x => x.data.filter(y => y.id === d.id).map(y => y.weight)))].filter(w => w !== 1)
  const sampling = (r: DataRecipe) => [
    r.random_start && t(`随机开局 ≤ ${r.random_start} 步`, `random opening ≤ ${r.random_start} moves`), r.start_from && t(`起始局面：${say(OTHER, r.start_from)}${r.start_share && r.start_share < 1 ? `（${share(r.start_share)}）` : ''}`, `starting positions: ${say(OTHER, r.start_from)}${r.start_share && r.start_share < 1 ? ` (${share(r.start_share)})` : ''}`),
    r.sampled_moves && t(`前 ${r.sampled_moves} 步按访问次数采样`, `first ${r.sampled_moves} moves sampled by visit counts`),
    r.random_moves !== null && r.random_moves !== undefined && (r.random_moves_end !== null && r.random_moves_end !== undefined ? `ε ${r.random_moves} → ${r.random_moves_end}` : t(`随机动作率 ${share(r.random_moves)}`, `random move rate ${share(r.random_moves)}`)), r.max_moves && t(`最大步数 ${r.max_moves}`, `max moves ${r.max_moves}`), r.excluded && say(OTHER, r.excluded)].filter(Boolean)
  return (
    <><table className="text"><thead><tr><th>{t('数据集', 'Data set')}</th><th>{t('对局策略', 'Players')}</th><th>{t('标注来源', 'Labelled by')}</th><th>{t('监督目标', 'Supervised targets')}</th><th>{t('采样配置', 'Sampling')}</th><th>{t('规模', 'Size')}</th><th>{t('生成耗时', 'Generation time')}</th></tr></thead>
      <tbody>{shown.map(d => { const r = d.recipe; return (
        <tr key={d.id}><td>{d.run ? <Link to={runPath(d.run.id)}>{d.name}</Link> : <b>{d.name}</b>}<small>{time(d.created)}{weights(d).length > 0 && t(` · 采样权重 ×${weights(d).join('、×')}`, ` · sampling weight ×${weights(d).join(', ×')}`)}</small></td>
          <td><Played r={r} />{r.players?.some(p => p.value) && <small>{t('价值网络：', 'Value network: ')}{list(r.players.filter(p => p.value).map(p => p.value!.name), t('、', ', '))}</small>}</td>
          <td>{r.teachers?.length ? people(r.teachers) : t('对局结果', 'game outcomes')}{r.teachers?.some(w => w.searches!.length) && <small>{[...new Set(r.teachers.flatMap(w => w.searches!.map(searchDetail)))].join(t('；', '; '))}</small>}</td>
          <td>{(r.labels ?? []).map(l => <div key={l} className="whole">{say(TARGET, l)}</div>)}</td><td>{sampling(r).map((x, i) => <div key={i}>{x}</div>)}</td>
          <td className="figure">{d.games ? t(`${count(d.games)} 局`, `${count(d.games)} games`) : '—'}{d.positions ? <small>{many(d.positions, t('局面', 'positions'))}</small> : null}</td><td className="figure">{d.seconds ? seconds(d.seconds) : '—'}{d.seconds && d.games ? <small>{Number((d.games / d.seconds).toPrecision(2))} {t('局/秒', 'games/s')}</small> : null}</td></tr>) })}</tbody></table>{more}</>
  )
}

// ---- 2 the model and its search

/** Every search in use: while the data was made, and while the models were rated. */
function searches(trainings: Training[], strengths: Strength[]) {
  const data = unique(trainings.flatMap(t => [...t.data.flatMap(d => [...(d.recipe.teachers ?? []), ...(d.recipe.players ?? [])]), ...(t.recipe.teacher ? [t.recipe.teacher] : [])]).flatMap(w => w.searches ?? []), s => JSON.stringify(s))
  const rated = unique(strengths.filter(s => s.search), s => how(s)).sort((a, b) => a.search!.localeCompare(b.search!) * -1 || a.simulations! - b.simulations!)
  return { data, rated }
}
const brief = (s: { search: string | null; simulations: number | null }[]) => [['puct', 'PUCT'], ['gumbel', 'Gumbel']].map(([id, name]) => { const n = [...new Set(s.filter(x => x.search === id).map(x => x.simulations!))].sort((a, b) => a - b); return n.length ? `${name} ${n.join('/')}` : '' }).filter(Boolean).join(t('、', ', '))

export function modelTile(networks: Network[], trainings: Training[], strengths: Strength[]): Tile {
  const { data, rated } = searches(trainings, strengths), names = [...new Set(networks.map(n => n.title))]
  const sizes = networks.map(n => n.parameters), [low, high] = [millions(Math.min(...sizes)), millions(Math.max(...sizes))]
  return {
    value: names.length ? <>{names[0]}{names.length > 1 && <small>{t(` 等 ${names.length} 种架构`, ` and others (${names.length} architectures)`)}</small>}</> : <span className="muted">{t('未保存模型', 'No model kept')}</span>,
    note: list([names.length > 0 && t(`参数量 ${low === high ? low : `${low} – ${high}`}`, `${low === high ? low : `${low} – ${high}`} parameters`), data.length > 0 && t(`数据搜索 ${brief(data.map(s => ({ search: s.algorithm, simulations: s.simulations })))}`, `data search ${brief(data.map(s => ({ search: s.algorithm, simulations: s.simulations })))}`),
      strengths.length > 0 && `${t('评测', 'evaluated')} ${[strengths.some(s => !s.search) && t('无搜索', 'no search'), brief(rated)].filter(Boolean).join(t('、', ', '))}`], ' · '),
  }
}

/** The layers from the board to the answers, with the number of parameters in each. */
export function NetworkView({ n }: { n: Network | NetworkUse }) {
  const heads = n.layers.filter(l => ['moves', 'kind', 'value'].includes(l.kind)), body = n.layers.filter(l => !heads.includes(l))
  return (
    <figure className="network"><figcaption>{n.title}<small>{count(n.parameters)} {t('参数', 'parameters')}</small></figcaption>
      <ol><li className="end"><b>{t('输入', 'Input')}</b><span>{n.planes ? `${n.planes} × 9 × 9` : t(`${n.inputs} 维向量`, `vector of ${n.inputs}`)}</span><small>{n.planes === 11 ? t('棋盘 + 距离平面', 'board + distance planes') : n.planes ? t('棋盘平面', 'board planes') : t('棋盘特征', 'board features')}</small></li>
        {body.map((l, i) => <li key={i}><b>{say(LAYER, l.kind)}</b><span>{l.text}</span><small>{many(l.parameters, t('参数', 'parameters'))}</small></li>)}
        <li className="heads">{heads.map((l, i) => <div key={i}><b>{say(LAYER, l.kind)}</b><span>{l.text}</span><small>{many(l.parameters, t('参数', 'parameters'))}</small></div>)}</li></ol>
      {n.timings.length > 0 && <p><small>{t('单步推理耗时（Dev · CPU 单线程）：', 'Time per move (Dev · one CPU thread): ')}{n.timings.map(x => `${x.search ? `${x.search === 'puct' ? 'PUCT' : 'Gumbel'} ${x.simulations}` : t('无搜索', 'no search')} ${seconds(x.ms / 1000)}`).join(' · ')}</small></p>}
      {'models' in n && n.models.length > 0 && <p><small>{t('对应模型：', 'Models: ')}{list(n.models.slice(0, 6).map(m => <Link to={modelPath(m.id)}>{m.name}</Link>), t('、', ', '))}{n.models.length > 6 && t(` 等 ${n.models.length} 个`, ` and others (${n.models.length} in all)`)}</small></p>}
    </figure>
  )
}

export function ModelDetail({ networks, trainings, strengths }: { networks: NetworkUse[]; trainings: Training[]; strengths: Strength[] }) {
  const { data, rated } = searches(trainings, strengths)
  return <>
    <h3>{t('网络结构', 'Network architecture')}</h3>
    {networks.slice(0, 2).map(n => <NetworkView key={n.key} n={n} />)}
    {networks.length > 2 && <details><summary>{t(`其余 ${networks.length - 2} 种架构`, `${networks.length - 2} more architectures`)}</summary>{networks.slice(2).map(n => <NetworkView key={n.key} n={n} />)}</details>}
    {!networks.length && <p className="muted">{t('该训练未保存模型，无法还原网络结构。', 'This training kept no model, so its network architecture cannot be reconstructed.')}</p>}
    <h3>{t('MCTS 搜索配置', 'MCTS search settings')}</h3>
    {data.length + rated.length > 0 || strengths.length > 0 ? <table><thead><tr><th>{t('阶段', 'Stage')}</th><th>{t('算法', 'Algorithm')}</th><th>{t('参数', 'Settings')}</th></tr></thead><tbody>
      {data.map((s, i) => <tr key={i}><td>{i === 0 && t('数据生成', 'Data generation')}</td><td>{searchName(s)}</td><td><small>{searchDetail(s) || '—'}</small></td></tr>)}
      {strengths.length > 0 && <tr><td>{t('对弈评测', 'Evaluation games')}</td><td colSpan={2}>{[...(strengths.some(s => !s.search) ? [t('无搜索', 'no search')] : []), ...rated.map(how)].join(t('、', ', '))}</td></tr>}</tbody></table> : <p className="muted">{t('未使用搜索。', 'No search was used.')}</p>}
  </>
}

// ---- 3 the training

interface Fact { label: string; key: string; value: ReactNode }
const number = (x: number) => (x < 0.001 ? x.toExponential().replace('e-', '×10⁻').replace(/(?<=⁻)\d+/, d => [...d].map(c => '⁰¹²³⁴⁵⁶⁷⁸⁹'[Number(c)]).join('')) : String(x))

/** A training as a list of facts, so that several trainings can be compared fact by fact. */
export function facts({ recipe: r, data }: Training): Fact[] {
  const out: Fact[] = [], add = (label: string, key: unknown, value: ReactNode) => { if (key !== null && key !== undefined && key !== '' && !(Array.isArray(key) && !key.length)) out.push({ label, key: JSON.stringify(key), value }) }
  add(t('训练范式', 'Training method'), r.method, say(METHOD, r.method))
  add(t('训练模块', 'Trained part'), r.trains, say(TRAINS, r.trains))
  add(t('初始化', 'Initialization'), [r.start, r.parent?.id], r.start === 'random' ? t('随机初始化', 'random initialization') : <>{r.start === 'convolutions' ? t('仅迁移卷积层：', 'convolutions only, from: ') : t('继承权重：', 'weights inherited from: ')}{r.parent ? <Link to={modelPath(r.parent.id)}>{r.parent.name}</Link> : t('未记录', 'not recorded')}</>)
  add(t('教师', 'Teacher'), r.teacher, r.teacher && <WhoName who={r.teacher} />)
  add(t('监督目标', 'Supervised targets'), r.targets, (r.targets ?? []).map(x => say(TARGET, x)).join(t('、', ', ')))
  add(t('损失函数', 'Loss function'), r.loss && [r.loss, r.value_weight], r.loss && `${say(LOSS, r.loss)}${r.value_weight ? t(`（λ = ${r.value_weight}）`, ` (λ = ${r.value_weight})`) : ''}`)
  add(t('奖励函数', 'Reward function'), r.reward && [r.reward, r.discount], r.reward && `${say(REWARD, r.reward)}${r.discount ? t(`，γ = ${r.discount}`, `, γ = ${r.discount}`) : ''}`)
  add(t('优化器', 'Optimizer'), r.optimizer && [r.optimizer, r.weight_decay], r.optimizer && `${r.optimizer}${r.weight_decay ? t(`，权重衰减 ${number(r.weight_decay)}`, `, weight decay ${number(r.weight_decay)}`) : ''}`)
  add(t('学习率', 'Learning rate'), r.lr, (r.lr ?? []).map(number).join(' / '))
  add(t('学习率调度', 'Learning-rate schedule'), r.schedule, r.schedule && say(SCHEDULE, r.schedule))
  add(t('批大小', 'Batch size'), r.batch, r.batch && count(r.batch))
  add(t('训练步数', 'Training length'), [r.epochs, r.updates].filter(Boolean), [r.epochs && t(`${r.epochs} 轮`, `${r.epochs} epochs`), r.updates && t(`${count(r.updates)} 步`, `${count(r.updates)} updates`)].filter(Boolean).join(' / '))
  add(t('数据增强', 'Data augmentation'), r.reflections, t('水平镜像', 'horizontal mirror'))
  add(t('权重 EMA', 'Weight EMA'), r.average, r.average)
  add(t('采样策略', 'Sampling strategy'), r.focus, r.focus && say(OTHER, r.focus))
  add(t('模型选择', 'Model selection'), r.kept, r.kept && say(KEPT, r.kept))
  add(t('随机种子', 'Random seed'), r.seed, r.seed)
  add(t('训练数据集', 'Training data sets'), data.map(d => [d.id, d.weight]), data.map(d => `${d.name}${d.weight !== 1 ? ` ×${d.weight}` : ''}`).join(t('、', ', ')))
  return out
}

export function methodTile(trainings: Training[]): Tile {
  if (!trainings.length) return none(t('旧系统未记录训练配置', 'The old system did not record the training configuration'))
  const methods = [...new Set(trainings.map(x => x.recipe.method))], times = (m: string) => trainings.filter(x => x.recipe.method === m).length
  // Whom the models copy: only a training that learns from somebody's moves or searches has a teacher.
  const teachers = unique(trainings.flatMap(t => (t.recipe.teacher ? [t.recipe.teacher] : t.recipe.method === 'distillation' ? setsOf([t]).flatMap(d => d.recipe.teachers ?? []) : [])), w => w.model?.id ?? w.name ?? '')
  const parents = unique(trainings.flatMap(t => (t.recipe.parent ? [t.recipe.parent] : [])), p => p.id), random = trainings.some(t => t.recipe.start === 'random')
  return {
    value: <>{say(METHOD, methods[0])}{methods.length > 1 && <small>{t(` 等 ${methods.length} 种范式`, ` and others (${methods.length} methods)`)}</small>}</>,
    note: list([methods.length > 1 && methods.map(m => `${say(METHOD, m)} ×${times(m)}`).join(t('、', ', ')), teachers.length > 0 && <>{t('教师', 'teacher')} <WhoName who={{ ...teachers[0], share: null }} plain />{teachers.length > 1 && t(` 等 ${teachers.length} 个`, ` and others (${teachers.length} in all)`)}</>,
      list([random && t('随机初始化', 'random initialization'), parents.length > 0 && <>{t('继承', 'inherits')} <Link to={modelPath(parents[0].id)}>{parents[0].name}</Link>{parents.length > 1 && t(` 等 ${parents.length} 个模型`, ` and others (${parents.length} models)`)}</>], ' / ')], ' · '),
  }
}

export function MethodDetail({ trainings }: { trainings: { run: RunLine; training: Training }[] }) {
  const [shown, more] = useFirst(trainings, 6)
  if (!trainings.length) return <p className="muted">{t('旧系统未记录训练配置。', 'The old system did not record the training configuration.')}</p>
  const all = trainings.map(x => new Map(facts(x.training).map(f => [f.label, f]))), labels = [...new Set(all.flatMap(f => [...f.keys()]))]
  const same = labels.filter(l => new Set(all.map(f => f.get(l)?.key)).size === 1), differ = labels.filter(l => !same.includes(l))
  // The setting that most of the trainings have is written softly, so that the exceptions stand out.
  const usual = new Map(differ.map(l => { const keys = all.map(f => f.get(l)?.key), most = keys.reduce((a, b) => (keys.filter(k => k === b).length > keys.filter(k => k === a).length ? b : a)); return [l, keys.filter(k => k === most).length * 2 > keys.length ? most : null] }))
  const variants = trainings.flatMap(x => (x.training.recipe.variants ?? []).map(v => ({ ...v, run: x.run })))
  return <>
    {trainings.length > 1 && <h3>{t('公共配置', 'Shared settings')}<small>{t(`${trainings.length} 次训练一致`, `the same in all ${trainings.length} trainings`)}</small></h3>}
    <dl className="facts">{same.map(l => <div key={l}><dt>{l}</dt><dd>{all[0].get(l)!.value}</dd></div>)}</dl>
    {differ.length > 0 && <><h3>{t('差异配置', 'Different settings')}{[...usual.values()].some(u => u !== null) && <small>{t('灰色为多数训练采用的取值', 'grey: the value most trainings use')}</small>}</h3><table className="text"><thead><tr><th>{t('训练', 'Training')}</th>{differ.map(l => <th key={l}>{l}</th>)}</tr></thead>
      <tbody>{shown.map((x, i) => <tr key={x.run.id}><td><Link to={runPath(x.run.id)}>{x.run.name}</Link></td>{differ.map(l => <td key={l} className={all[i].get(l)?.key === usual.get(l) ? 'muted' : ''}>{all[i].get(l)?.value ?? '—'}</td>)}</tr>)}</tbody></table>{more}</>}
    {variants.length > 1 && <details><summary>{t(`并行变体 ${variants.length} 组`, `${variants.length} parallel variants`)}</summary><table><thead><tr><th>{t('训练', 'Training')}</th><th>{t('变体', 'Variant')}</th><th>{t('变更参数', 'Changed settings')}</th></tr></thead>
      <tbody>{variants.map((v, i) => <tr key={i}><td>{v.run.name}</td><td className="code">{v.name}</td><td>{Object.entries(v.changes).map(([k, x]) => `${say(CHANGE, k)} = ${typeof x === 'number' ? number(x) : typeof x === 'object' ? JSON.stringify(x) : x}`).join(t('，', ', '))}</td></tr>)}</tbody></table></details>}
  </>
}

// ---- 4 how the training went

const sum = (xs: (number | null | undefined)[]) => xs.reduce<number>((n, x) => n + (x ?? 0), 0)

/** trend: what the main loss did, if its curve is known. */
export function costTile(trainings: Training[], trend?: string): Tile {
  const learning = sum(trainings.map(x => x.cost.seconds)), playing = total(setsOf(trainings), 'seconds'), speed = trainings.map(x => x.cost.positions_per_second).filter((x): x is number => !!x)
  const [low, high] = [Math.min(...speed), Math.max(...speed)].map(x => count(Math.round(x)))
  if (!learning && !playing && !speed.length) return { value: <span className="muted">{t('无耗时记录', 'No time recorded')}</span>, note: trend }
  return { value: learning ? <>{seconds(learning)}<small>{t(' 训练耗时', ' training')}</small></> : <>{seconds(playing)}<small>{t(' 数据生成', ' data generation')}</small></>,
    note: list([speed.length > 0 && t(`吞吐量 ${low === high ? low : `${low}–${high}`} 局面/秒`, `throughput ${low === high ? low : `${low}–${high}`} positions/s`), trend, learning > 0 && playing > 0 && t(`数据生成 ${seconds(playing)}`, `data generation ${seconds(playing)}`)], ' · ') }
}

export function CostDetail({ trainings }: { trainings: { run: RunLine; training: Training }[] }) {
  const rows = trainings.filter(x => Object.values(x.training.cost).some(v => v !== null)), [shown, more] = useFirst(rows, 6)
  if (!rows.length) return <p className="muted">{t('未记录训练耗时与吞吐量。', 'Training time and throughput were not recorded.')}</p>
  const columns: [string, (t: Training) => ReactNode][] = [
    [t('训练耗时', 'Training time'), x => x.cost.seconds && seconds(x.cost.seconds)], [t('单轮耗时', 'Time per epoch'), x => x.cost.seconds_per_epoch && seconds(x.cost.seconds_per_epoch)], [t('吞吐量（局面/秒）', 'Throughput (positions/s)'), x => x.cost.positions_per_second && count(Math.round(x.cost.positions_per_second))],
    [t('GPU 训练', 'GPU training'), x => x.cost.gpu_seconds && seconds(x.cost.gpu_seconds)], [t('GPU 搜索', 'GPU search'), x => x.cost.gpu_search_seconds && seconds(x.cost.gpu_search_seconds)], [t('并行模型数', 'Models in parallel'), x => x.cost.students],
  ]
  const used = columns.filter(([, of]) => rows.some(r => of(r.training)))
  return <><table><thead><tr>{rows.length > 1 && <th>{t('训练', 'Training')}</th>}{used.map(([name]) => <th key={name}>{name}</th>)}</tr></thead>
    <tbody>{shown.map(r => <tr key={r.run.id}>{rows.length > 1 && <td><Link to={runPath(r.run.id)}>{r.run.name}</Link></td>}{used.map(([name, of]) => <td key={name} className="figure">{of(r.training) || '—'}</td>)}</tr>)}</tbody></table>{more}</>
}

// ---- 5 the results

const direct = (m: TrainedModel) => m.strengths.find(s => !s.search && !Object.keys(s.settings).length)
export function resultTile(models: TrainedModel[], tests: Test[], named = true): Tile {
  const rated = models.flatMap(m => m.strengths.filter(s => s.elo !== null).map(s => ({ m, s }))), top = (xs: typeof rated) => xs.reduce<(typeof rated)[0] | null>((a, b) => (a && a.s.elo! >= b.s.elo! ? a : b), null)
  const plain = top(rated.filter(x => !x.s.search)), search = top(rated.filter(x => x.s.search)), greedy = tests.filter(x => x.metric === 'greedy').sort((a, b) => b.value - a.value)[0]
  const first = plain ?? search
  if (!first) return greedy ? { value: <>{percent(greedy.value)}%<small>{t(' 对 Greedy 胜率', ' win rate vs Greedy')}</small></>, note: t('无 Minimax 对弈评测', 'No games against Minimax') }
    : { value: <span className="muted">{t('未评测', 'Not evaluated')}</span>, note: models.length ? t(`${models.length} 个模型待评测`, `${models.length} models to be evaluated`) : t('未保存模型', 'No model kept') }
  return {
    value: <>Elo {Math.round(first.s.elo!)}<small> {how(first.s)}</small></>,
    note: list([named && <Link to={modelPath(first.m.sha256)}>{first.m.name}</Link>, first.s.d2 && <>{t('对 D2', 'vs D2')} <RateText value={first.s.d2} /></>, plain && search && <>{how(search.s)} Elo {Math.round(search.s.elo!)}{search.m.sha256 !== plain.m.sha256 && <>{t('（', ' (')}<Link to={modelPath(search.m.sha256)}>{search.m.name}</Link>{t('）', ')')}</>}</>], ' · '),
  }
}

export function ResultDetail({ models, tests }: { models: TrainedModel[]; tests: Test[] }) {
  const before = unique(models.flatMap(m => (m.change ? [m.change.baseline] : [])), b => b.id)
  const rated = models.filter(m => m.strengths.length).sort((a, b) => (direct(b)?.elo ?? 0) - (direct(a)?.elo ?? 0)), rest = models.filter(m => !m.strengths.length), [shown, more] = useFirst(rated, 10)
  return <>
    <h3>{t('对弈评测', 'Evaluation games')}<small>{before.length > 0 && <>{t('基线：', 'Baseline: ')}{before.length === 1 ? <Link to={modelPath(before[0].id)}>{before[0].name}</Link> : t('各模型的初始化来源', 'the model each started from')}{t('；差值单位为胜率百分点', '; differences in points of win rate')}</>}</small></h3>
    {rated.length > 0 ? <><table><thead><tr><th>{t('模型', 'Model')}</th><th>{t('推理方式', 'Way of playing')}</th><th>Elo</th><th>{t('对 Minimax D2 胜率', 'Win rate vs Minimax D2')}</th><th>{t('对 Minimax D3 胜率', 'Win rate vs Minimax D3')}</th><th>{t('相对基线（百分点）', 'vs baseline (points)')}</th></tr></thead>
      <tbody>{shown.map(m => (models.length > 1 ? mainStrengths(m.strengths) : m.strengths).map((s, i) => { const d = difference(m, s); return (
        <tr key={s.player} className={i ? 'same' : ''}><td>{i === 0 && <Link to={modelPath(m.sha256)}>{m.name}</Link>}</td><td>{how(s)}</td><td className="figure">{s.elo === null ? '—' : Math.round(s.elo)}</td><td><RateText value={s.d2} /></td><td><RateText value={s.d3} /></td><td>{d ? <Verdict d={d} /> : <span className="muted">—</span>}</td></tr>) }))}</tbody></table>{more}</>
      : <p className="muted">{models.length ? t('暂无 Minimax 对弈评测。', 'No games against Minimax yet.') : t('未保存模型，无对弈评测。', 'No model kept, so no evaluation games.')}</p>}
    {rated.length > 0 && rest.length > 0 && <details><summary>{t(`未评测模型 ${rest.length} 个`, `${rest.length} models not evaluated`)}</summary><p>{list(rest.map(m => <Link to={modelPath(m.sha256)}>{m.name}</Link>), t('、', ', '))}</p></details>}
    <TestTable tests={tests} />
  </>
}
const difference = (m: TrainedModel, s: Strength) => {
  const same = Object.keys(s.settings).length ? [] : (m.change?.differences ?? []).filter(d => d.search === s.search && d.simulations === s.simulations)
  return same.find(d => d.opponent === (s.search ? 'D3' : 'D2')) ?? same[0]
}

/** What the models score on positions they never learned from. In brackets: the model they started from. */
export function TestTable({ tests }: { tests: Test[] }) {
  const columns = Object.keys(METRIC).flatMap(metric => unique(tests.filter(x => x.metric === metric), x => x.dataset).map(x => ({ metric, dataset: x.dataset }))), models = unique(tests.map(x => x.model), m => m.id), [shown, more] = useFirst(models, 10)
  if (!tests.length) return <><h3>{t('测试集指标', 'Test-set metrics')}</h3><p className="muted">{t('无测试集记录。', 'No test-set records.')}</p></>
  const write = (metric: string, v: number) => (METRIC[metric][1] === 'share' ? `${percent(v)}%` : v.toPrecision(3)), sets = [...new Set(columns.map(c => c.dataset))]
  return <><h3>{t('测试集指标', 'Test-set metrics')}<small>{[sets.length === 1 && say(SET, sets[0]), tests.some(x => x.before !== null) && t('括号内为初始化模型', 'in brackets: the initial model'), t('各训练的测试集不完全相同，跨训练比较以对弈评测为准', 'the test sets of the trainings are not all the same; compare across trainings by the evaluation games')].filter(Boolean).join(t('；', '; '))}</small></h3>
    <table><thead><tr><th>{t('模型', 'Model')}</th>{columns.map(c => <th key={c.metric + c.dataset}>{METRIC[c.metric][0]}{sets.length > 1 && <small>{say(SET, c.dataset)}</small>}</th>)}</tr></thead>
      <tbody>{shown.map(m => <tr key={m.id}><td><Link to={modelPath(m.id)}>{m.name}</Link></td>{columns.map(c => { const found = tests.find(x => x.model.id === m.id && x.metric === c.metric && x.dataset === c.dataset); return <td key={c.metric + c.dataset} className="figure">{found ? <>{write(c.metric, found.value)}{found.before !== null && <span className="muted"> ({write(c.metric, found.before)})</span>}</> : '—'}</td> })}</tr>)}</tbody></table>{more}</>
}

// ---- 6 what is happening now

/** How far a run is, and when it should be done at the speed it has now. */
export function ProgressLine({ p }: { p: Progress | null }) {
  if (!p) return <span className="muted">{t('暂无进度数据', 'No progress data yet')}</span>
  const unit = say(UNIT, p.unit), left = p.total && p.per_second ? (p.total - p.done) / p.per_second : null, old = Date.now() / 1000 - p.updated
  return <span className="progress">{p.total ? <><progress max={p.total} value={p.done} aria-label={t('进度', 'Progress')} /> {count(p.done)} / {count(p.total)} {unit}{t('（', ' (')}{Math.floor((100 * p.done) / p.total)}%{t('）', ')')}</> : `${count(p.done)} ${unit}`}
    {left !== null && left > 0 && t(` · 预计剩余 ${seconds(left)}`, ` · about ${seconds(left)} left`)}<small>{old < 90 ? t('刚刚更新', 'updated just now') : t(`${seconds(old)}前更新`, `updated ${seconds(old)} ago`)}</small></span>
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
  if (!busy) return <p className="muted">{t('当前无运行中任务。', 'No runs are going on now.')}</p>
  const parts = machine ? ([[t('GPU 利用率', 'GPU use'), machine.gpu], [t('显存', 'GPU memory'), machine.gpu_memory], ['CPU', machine.cpu], [t('内存', 'memory'), machine.memory]] as const).filter(x => x[1] !== null) : []
  return <><ul className="runs">{runs.map(r => <li key={r.id} className="run"><div className="line"><RunStatus run={r} /><Link to={runPath(r.id)}>{r.name}</Link>{r.started && <small>{t('启动于 ', 'started ')}{time(r.started)}</small>}</div><ProgressLine p={r.progress} /></li>)}</ul>
    {parts.length > 0 && <p>{t('训练服务器负载：', 'Load of the training machine: ')}{parts.map(([name, v]) => `${name} ${Math.round(v!)}%`).join(' · ')}</p>}</>
}
export function statusTile(active: RunLine[], all: RunLine[]): Tile {
  const by = Object.entries(STATUS).map(([id, name]) => [name, all.filter(r => r.status === id).length] as const).filter(x => x[1]), counts = by.map(([name, n]) => `${n} ${name}`).join(' · ')
  if (active.length === 1) return { value: <RunStatus run={active[0]} />, note: <><ProgressLine p={active[0].progress} />{all.length > 1 && <div>{counts}</div>}</> }
  if (active.length) return { value: t(`${active.length} 个任务运行中`, `${active.length} runs going on`), note: counts }
  return all.length === 1 ? { value: by[0]?.[0] ?? '—', note: all[0].finished ? t(`结束于 ${time(all[0].finished)}`, `ended ${time(all[0].finished)}`) : undefined } : { value: t('无运行中任务', 'Nothing running'), note: counts }
}
