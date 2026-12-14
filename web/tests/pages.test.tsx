import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { createMemoryRouter, RouterProvider } from 'react-router-dom'
import { afterEach, expect, test, vi } from 'vitest'
import type { Branch, Comparison, ExperimentDetail, Rate, Series, ExperimentLine, ModelLine, NetworkUse, Points, RankedPlayer, Roadmap, RunDetail, RunLine, Training, Tree, TreeCard, TreeResult } from '../src/api'
import { routes } from '../src/routes'
import { budgets, progress } from '../src/ui/EloProgress'

let players = 0
const model = (name: string): ModelLine => ({ sha256: name.padEnd(64, '0'), name, architecture: 'res15', parameters: 5_700_000, trained: 1, experiment: { id: 'e', name: 'Big' } })
const player = (name: string, d2: number | null, extra: Partial<RankedPlayer> = {}): RankedPlayer =>
  ({ player: ++players, name, search: null, simulations: null, settings: {}, d2: d2 === null ? null : { rate: d2, error: 0.02, games: 1088, played: 1400, openings: 544 }, d3: null, elo: null, sets: [], model: model(name), leading: false, enough: true, ...extra })
const line = (id: string, extra: Partial<RunLine> = {}): RunLine =>
  ({ id, name: id, kind: 'training', status: 'succeeded', error: null, question: null, created: 1, started: 1, finished: 2, experiment: { id: 'e', name: 'Big' }, progress: null, ...extra })
const run = (id: string, config: object): RunDetail => ({ ...line(id), source_commit: null, config: JSON.stringify(config), path: null, models: [], evaluation: null, curves: [], training: null, networks: [], tests: [] })
const games: Training['data'][0] = { id: 'g', name: 'N1', run: null, games: 4096, positions: 180_000, seconds: 3600, created: 1, weight: 1,
  recipe: { kind: 'self-play', players: [{ name: null, model: { id: 't', name: 'teacher' }, searches: [{ algorithm: 'puct', simulations: 400, c_puct: 1.5 }] }], opponents: [], teachers: [], labels: ['visits'] } }
const training = (lr: number): Training => ({ data: [games], cost: { seconds: 1200, positions_per_second: 10_000 },
  recipe: { method: 'distillation', start: 'random', trains: 'both', targets: ['visits', 'outcome'], loss: 'cross-entropy', optimizer: 'AdamW', lr: [lr], batch: 512, epochs: 20, variants: [] } })
const network: NetworkUse = { key: 'n', title: 'ResNet 15×128', family: 'residual', planes: 11, inputs: null, parameters: 5_700_114, models: [{ id: 'w6', name: 'w6' }], timings: [],
  layers: [{ kind: 'conv', text: '3×3, 11→128', parameters: 12_928 }, { kind: 'moves', text: '256→209', parameters: 53_713 }] }
const experiment: ExperimentDetail = {
  id: 'e', title: 'Big', question: 'Does size help?', conclusion: null, texts: { title: 'Big', question: 'Does size help?' }, runs: 2, active: 0, failed: 1, incomplete: 0, models: 1, latest: 1, best: null, baseline: null, other: [], networks: [network],
  tests: [{ model: { id: 'w6', name: 'w6' }, dataset: 'held-out games', metric: 'top1', value: 0.846, before: 0.701, positions: 900 }],
  training: [{ ...line('new', { status: 'failed', error: 'ValueError: no parent' }), models: [], training: null }, { ...line('old'), training: training(0.001), models: [{ ...model('w6'), strengths: [player('w6', 0.74, { elo: 2059 })],
    change: { baseline: { id: 'b', name: 'base' }, differences: [{ opponent: 'D2', search: null, simulations: null, difference: 0.237, error: 0.037, openings: 544, paired: true, verdict: 'better' }] } }] }],
}

/** Opens an address of the website with the given answers of the service. */
function open(address: string, answers: Record<string, unknown>) {
  const calls: [string, RequestInit | undefined][] = []
  vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => {
    calls.push([url, init])
    const body = { tree: family, ...answers }[url.replace('/api/', '')]
    return new Response(JSON.stringify(body ?? { detail: 'not found' }), { status: body === undefined ? 404 : 200 })
  })
  const router = createMemoryRouter(routes, { initialEntries: [address] })
  render(<RouterProvider router={router} />)
  return { calls, router }
}
afterEach(() => { cleanup(); vi.unstubAllGlobals() })

test('the ranking separates what cannot be told apart from what is weaker, and the filter is part of the address', async () => {
  const ranking = { direct: [player('w6b', 0.743, { leading: true }), player('w6a', 0.734, { leading: true }), player('tiny', 0.5), player('fresh', 0.9, { enough: false })], search: [], untested: [] }
  const { router, calls } = open('/models', { models: ranking })
  await screen.findByText('最优组：与首位的差异证据不足')
  expect([...document.querySelectorAll('h3')].map(h => h.textContent)).toEqual(['最优组：与首位的差异证据不足', '显著落后', '样本不足'])
  expect(screen.getAllByLabelText('对 D2 胜率 74.3% ±2.0，去重后 1,088 局（原始 1,400 局），544 个开局')).toHaveLength(1)
  await userEvent.type(screen.getByRole('searchbox'), 'tiny')
  await waitFor(() => expect(document.querySelectorAll('.row:not(.head)')).toHaveLength(1))
  expect(router.state.location.search).toBe('?q=tiny')
  expect(calls.map(c => c[0])).toEqual(['/api/models', '/api/tree']) // filtering asks for nothing new
})

test('an experiment says whether each training helped, and why one failed', async () => {
  open('/experiments/e', { 'experiments/e': experiment })
  expect((await screen.findByText(/显著提升/)).textContent).toContain('+23.7')
  expect(screen.getByText('ValueError: no parent')).toBeTruthy()
})

const tiles = () => [...document.querySelectorAll('.tiles li')].map(l => ['a', 'strong', 'p'].map(x => l.querySelector(x)?.textContent?.replace(/\s+/g, ' ')))

test('an experiment answers the six questions in one tile each, and in the same order below', async () => {
  open('/experiments/e', { 'experiments/e': experiment })
  await screen.findByRole('heading', { name: /数据来源/ })
  expect(tiles()).toEqual([
    ['01数据来源', '18 万局面', '4,096 局 · teacher + PUCT 400，自博弈'],
    ['02模型架构', 'ResNet 15×128', '参数量 570 万 · 数据搜索 PUCT 400 · 评测 无搜索'],
    ['03训练方法', '搜索策略蒸馏', '随机初始化'],
    ['04训练指标', '20 分钟 训练耗时', '吞吐量 10,000 局面/秒 · 数据生成 60 分钟'],
    ['05评测结果', 'Elo 2059 无搜索', 'w6 · 对 D2 74.0% ±2.0'],
    ['06运行状态', '无运行中任务', '1 已完成 · 1 失败']])
  for (const list of ['.panel h2', '.toc a']) expect([...document.querySelectorAll(list)].map(h => h.textContent)).toEqual(tiles().map(t => t[0]))
  expect(screen.getByText('84.6%').textContent).toContain('(70.1%)')
})

test('an experiment without a training shows its evaluations, not six empty answers', async () => {
  open('/experiments/e', { 'experiments/e': { ...experiment, training: [], networks: [], tests: [], other: [line('roster', { kind: 'evaluation' })] } })
  await screen.findByRole('heading', { name: /评测与诊断任务/ })
  expect(tiles().map(t => t[0])).toEqual(['01运行状态'])
})

test('what several trainings share is said once, what differs is a table', async () => {
  const two = { ...experiment, training: [{ ...line('slow'), training: training(0.0001), models: [] }, { ...line('fast'), training: training(0.001), models: [] }] }
  open('/experiments/e', { 'experiments/e': two })
  await screen.findByText('差异配置')
  const table = [...document.querySelectorAll('#method table')][0]
  expect([...table.querySelectorAll('th')].map(h => h.textContent)).toEqual(['训练', '学习率'])
  expect([...table.querySelectorAll('td')].map(h => h.textContent)).toEqual(['slow', '1×10⁻⁴', 'fast', '0.001'])
})

test('only a training that copies somebody has a teacher', async () => {
  const labelled = { ...games, recipe: { ...games.recipe, teachers: games.recipe.players } }
  const made = (method: 'value' | 'distillation') => ({ ...training(0.001), data: [labelled], recipe: { ...training(0.001).recipe, method } })
  for (const [method, name, note] of [['value', '价值头回归', '随机初始化'], ['distillation', '搜索策略蒸馏', '教师 teacher + PUCT 400 · 随机初始化']] as const) {
    open('/experiments/e', { 'experiments/e': { ...experiment, training: [{ ...line('x'), training: made(method), models: [] }] } })
    await screen.findByRole('heading', { name: /训练方法/ })
    expect(tiles()[2]).toEqual(['03训练方法', name, note])
    cleanup()
  }
})

test('while something runs its state comes first, with the time that is left and how busy the machine is', async () => {
  const now = line('w9', { status: 'running', finished: null, progress: { done: 5, total: 20, unit: 'epochs', per_second: 1 / 60, updated: Date.now() / 1000 } })
  open('/experiments/e', { 'experiments/e': { ...experiment, active: 1, training: [{ ...now, training: training(0.001), models: [] }] }, machine: { gpu: 97.4, gpu_memory: 40, cpu: null, memory: 20 } })
  await screen.findByText('训练服务器负载：GPU 利用率 97% · 显存 40% · 内存 20%')
  expect(document.querySelector('.tiles li.now')!.textContent).toMatch(/^01运行状态运行中.*5 \/ 20 轮（25%） · 预计剩余 15 分钟/)
  expect(document.querySelector('.panel h2')!.textContent).toBe('01运行状态')
})

const played = (elo: number, extra: Partial<TreeResult> = {}): TreeResult => ({ search: null, simulations: null, elo, error: 20, ms: null, d2: null, d3: null, sets: [], ...extra })
const card = (id: string, extra: Partial<TreeCard> = {}): TreeCard => ({ id, title: `卡 ${id}`, model: model(id), run: null, route: 'big', when: 1e9, parent: null, relation: null, sources: [], comparison: null, comparison_title: null, texts: {}, trains: 'policy',
  results: [played(1900)], greedy: null, fate: 'kept', reason: null, marks: [], mark: null, note: null, also: [], ...extra })
const family: Tree = { routes: [{ id: 'big', title: '大网络', about: '' }], main: ['b', 'a'], opponents: [{ name: 'Minimax D2', elo: 1882, ms: null }], branches: [], seeds: [], goals: [], cards: [card('a'),
  card('b', { parent: 'a', relation: 'teacher', sources: [{ card: 'a', name: 'a', relation: 'teacher' }], marks: ['best-direct'], results: [played(2060), played(2200, { search: 'puct', simulations: 100 })] }),
  card('c', { parent: 'a', relation: 'weights', fate: 'dropped', reason: { kind: 'parent', against: 'a', difference: -0.05 } }), card('d', { results: [], fate: 'untested' })] }

test('the models can be seen as a tree: gain over the parent, dropped ones crossed out, the choice in the address', async () => {
  const { router } = open('/models?view=tree', { tree: family })
  const box = (await screen.findByText('卡 b')).closest('button')!
  expect(box.textContent).toBe('卡 b2060 +160b无搜索最优')
  expect(screen.getByText('卡 c').closest('button')!.className).toContain('dropped')
  expect(screen.getByText('卡 d').closest('button')!.textContent).toContain('未评测')
  expect(document.querySelectorAll('path.edge.main.teacher')).toHaveLength(1)
  await userEvent.click(screen.getByText('卡 c'))
  await screen.findByText(/相对来源模型“卡 a”无显著提升/)
  expect(new URLSearchParams(router.state.location.search).get('model')).toBe('c')
  await userEvent.click(screen.getByRole('button', { name: 'PUCT 100' }))
  await waitFor(() => expect(screen.getByText('卡 b').closest('button')!.textContent).toContain('2200'))
  await userEvent.click(screen.getByLabelText('隐藏已淘汰模型'))
  await waitFor(() => expect(document.querySelectorAll('.box')).toHaveLength(3))
})

test('the bar above the tree and the tree move together', async () => {
  open('/models?view=tree', { tree: family })
  await screen.findByText('卡 b')
  const [bar, map] = ['.slider', '.scroller'].map(x => document.querySelector<HTMLElement>(x)!)
  expect(bar.compareDocumentPosition(map) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
  expect((bar.firstElementChild as HTMLElement).style.width).toBe((map.firstElementChild as HTMLElement).style.width)
  bar.scrollLeft = 300; fireEvent.scroll(bar)
  expect(map.scrollLeft).toBe(300)
  map.scrollLeft = 40; fireEvent.scroll(map)
  expect(bar.scrollLeft).toBe(40)
})

test('a card is changed from its details', async () => {
  const { calls } = open('/models?view=tree&model=b', { tree: family })
  await userEvent.click(await screen.findByRole('button', { name: '编辑' }))
  await userEvent.type(screen.getByLabelText('标记（中文）'), '转折点')
  await userEvent.type(screen.getByLabelText('标记（英文）'), 'turning point')
  vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => { calls.push([url, init]); return new Response(JSON.stringify(family)) })
  await userEvent.click(screen.getByRole('button', { name: '保存' }))
  await waitFor(() => expect(screen.queryByRole('button', { name: '保存' })).toBeNull())
  const [url, init] = calls.find(([, i]) => i?.method === 'PATCH')!
  expect(url).toBe('/api/tree/b')
  expect(JSON.parse(init!.body as string)).toMatchObject({ title: '卡 b', mark: '转折点', mark_en: 'turning point' })
})

test('the scatter plot is a slice of the tree: one point a node, lines to where it came from, and the choice shared with the tree', async () => {
  const point = (id: string, extra: object) => ({ model: { id, name: id }, card: id, route: 'big', network: 'ResNet', search: null, simulations: null, elo: 1900, error: 20, parameters: 1e6, positions: null, seconds: null, ms: null, ...extra })
  const points: Points = { points: [point('a', {}), point('b', { parameters: 5e6, positions: 4e5, elo: 2060 }), point('b', { search: 'puct', simulations: 100, parameters: 5e6, positions: 4e5, elo: 2200 })], opponents: [{ name: 'Minimax D2', elo: 1882, ms: 50 }], setup: null }
  const { router } = open('/models?view=points', { tree: family, points })
  await waitFor(() => expect(document.querySelectorAll('circle')).toHaveLength(2)) // without search, one point a node
  expect(document.querySelectorAll('svg[role=img] line.edge-line.main')).toHaveLength(1) // b came from a, both on the main line
  await userEvent.click(screen.getByRole('button', { name: '全部' }))
  await waitFor(() => expect(document.querySelectorAll('circle')).toHaveLength(3))
  await userEvent.selectOptions(screen.getByLabelText('横轴'), 'positions')
  await waitFor(() => expect(document.querySelectorAll('circle')).toHaveLength(2))
  expect(screen.getByText(/另有 1 个缺少“训练局面数”记录/)).toBeTruthy()
  expect(router.state.location.search).toContain('x=positions')
  await userEvent.click(screen.getByRole('button', { name: '无搜索' }))
  await userEvent.click(screen.getByLabelText('卡 b（b），无搜索，Elo 2060'))
  const node = await screen.findByRole('complementary', { name: '节点详情' })
  expect(node.textContent).toContain('来自 卡 a +160')
  expect(router.state.location.search).toContain('model=b')
  await userEvent.click(screen.getByRole('button', { name: '进化树' }))
  await waitFor(() => expect(router.state.location.search).toContain('view=tree'))
  expect(router.state.location.search).toContain('model=b')
})

const branch = (id: string, cards: string[], experiments: string[], extra: Partial<Branch> = {}): Branch => ({ id, title: id, route: 'big', cards, when: 1e9, experiments: experiments.map(e => ({ id: e, name: `实验 ${e}` })), verdict: 'improved', stated: false, decision: 'adopted', decided: false, evidence: [], texts: {}, conclusion: null, ...extra })
// b and c were compared: that branch belongs to two experiments. a and d stand alone.
const branched: Tree = { ...family, cards: family.cards.map(c => (c.id === 'b' || c.id === 'c' ? { ...c, comparison: '教师对照', comparison_title: '教师对照' } : c)), branches: [
  branch('a', ['a'], ['start']), branch('教师对照', ['b', 'c'], ['e', 'f'], { conclusion: 'b 更强', texts: { conclusion: 'b 更强' }, evidence: [
    { card: 'b', against: 'a', opponent: 'D2', search: null, simulations: null, difference: 0.08, error: 0.03, openings: 544, paired: true, verdict: 'better', sets: ['daily'], changes: [{ what: 'data', before: null, after: 'N1' }, { what: 'lr', before: '0.001', after: '0.01' }] },
    { card: 'c', against: 'a', opponent: 'D2', search: null, simulations: null, difference: -0.05, error: 0.05, openings: 544, paired: true, verdict: 'unclear', sets: ['daily'], changes: null }] }),
  branch('d', ['d'], ['e'], { verdict: 'untested', decision: 'open' })] }
const about = (id: string, extra: Partial<ExperimentLine> = {}): ExperimentLine => ({ id, title: `实验 ${id}`, question: null, conclusion: null, runs: 1, active: 0, failed: 0, incomplete: 0, models: 1, latest: 1e9, best: null, ...extra })
const names = (selector: string) => [...document.querySelectorAll(selector)].map(x => x.textContent)

test('a branch of the tree opens its experiment, and asks which one when there are several', async () => {
  const { router } = open('/models?view=tree', { tree: branched })
  await userEvent.click(await screen.findByRole('button', { name: '树枝 教师对照，显著提升' }))
  expect(names('.menu a')).toEqual(['实验 e', '实验 f'])
  await userEvent.click(screen.getByRole('link', { name: '实验 f' }))
  await waitFor(() => expect(router.state.location.pathname).toBe('/experiments/f'))
  cleanup()
  const one = open('/models?view=tree', { tree: { ...branched, branches: branched.branches.map(b => ({ ...b, experiments: b.experiments.slice(0, 1) })) } })
  await userEvent.click(await screen.findByRole('button', { name: '树枝 教师对照，显著提升' }))
  await waitFor(() => expect(one.router.state.location.pathname).toBe('/experiments/e'))
})

test('a chosen experiment stands out in the tree with all of its branches', async () => {
  const { router } = open('/models?view=tree', { tree: branched })
  await userEvent.selectOptions(await screen.findByLabelText('实验'), 'e')
  await waitFor(() => expect(document.querySelectorAll('.frame.focus')).toHaveLength(1))
  expect(screen.getByText('卡 d').closest('button')!.className).toContain('focus')
  expect([...document.querySelectorAll('.box.dim')].map(b => b.querySelector('b')!.textContent)).toEqual(['卡 a'])
  expect(router.state.location.search).toContain('experiment=e')
  expect(screen.getByRole('link', { name: '打开实验' }).getAttribute('href')).toBe('/experiments/e')
})

test('an experiment shows its part of the tree with the models around it, and a verdict for each branch', async () => {
  const { router, calls } = open('/experiments/e', { 'experiments/e': experiment, tree: branched })
  await screen.findByRole('heading', { name: /谱系与树枝结论/ })
  expect(names('.box:not(.context) .top b').sort()).toEqual(['卡 b', '卡 c', '卡 d'])
  expect(names('.box.context .top b')).toEqual(['卡 a'])
  expect([...document.querySelectorAll('.conclusions li')].map(l => [l.querySelector('b')!.textContent, l.querySelector('.judged')!.textContent])).toEqual([['教师对照', '▲ 显著提升'], ['d', '? 未对照评测']])
  const proof = document.querySelector('.conclusions li')! // everything a conclusion rests on is readable without pointing at it
  expect(proof.querySelector('.protocol')!.textContent).toBe('基线 卡 a · 无搜索 · 对 Minimax D2 · 开发开局集')
  expect([...proof.querySelectorAll('tbody td')].map(c => c.textContent)).toEqual(['卡 b', '+8.0[+5.0, +11.0]', '544配对', '▲ 显著提升', '变更：数据集 +N1；学习率 0.001 → 0.01', '卡 c', '−5.0[−10.0, 0.0]', '544配对', '～ 证据不足', '变更：训练配置未记录'])
  expect(proof.textContent).toContain('显著性按 2 次比较校正')
  expect(proof.querySelector('.coverage')!.textContent).toContain('D3 验收开局集 未评测')
  await userEvent.click(screen.getByRole('button', { name: '树枝 教师对照，显著提升' }))
  expect(document.querySelector('.conclusions li')!.className).toContain('chosen')
  expect(names('.menu a')).toEqual(['实验 f']) // the branch also belongs to another experiment
  expect(router.state.location.pathname).toBe('/experiments/e')
  await userEvent.click(screen.getByRole('button', { name: '编辑 教师对照 的结论' }))
  await userEvent.selectOptions(screen.getByLabelText('统计结论'), 'unclear')
  await userEvent.selectOptions(screen.getByLabelText('研究决策'), 'stopped')
  await userEvent.click(screen.getByRole('button', { name: '保存' }))
  await waitFor(() => expect(calls.some(([, i]) => i?.method === 'PATCH')).toBe(true))
  const [url, init] = calls.find(([, i]) => i?.method === 'PATCH')!
  expect(decodeURIComponent(url)).toBe('/api/branches/教师对照')
  expect(JSON.parse(init!.body as string)).toMatchObject({ conclusion: 'b 更强', verdict: 'unclear', decision: 'stopped' })
})

test('the dashboard and the list share the filters, and what needs attention sets them', async () => {
  const status = { models: 213, runs: 204, games: 1000, running: [], synced: 1, sync_error: null }
  const weak = { ...branched, branches: branched.branches.map(b => (b.id === 'a' ? { ...b, verdict: 'unclear' as const } : b)) }
  const { router, calls } = open('/experiments', { tree: weak, status, experiments: [about('e', { conclusion: '有效果' }), about('f', { failed: 1 }), about('start', { incomplete: 2 }), about('platform')] })
  await screen.findByRole('heading', { name: 'Elo 进展' })
  expect(names('.metrics .big')).toEqual(['0 个运行中', '1 条树枝', '2 次运行', '3 条'])
  expect(document.querySelector('.metrics')!.textContent).toContain('b 无搜索缺 D2 开发开局集、D2 验收开局集、D3 开发开局集、D3 验收开局集')
  expect(document.querySelector('.totals')!.textContent).toContain('204 次运行 · 213 个模型')
  expect(names('.experiment:first-child .judged')).toEqual(['? 未对照评测', '▲ 显著提升'])
  const rows = () => names('table tbody tr td:first-child'), search = () => router.state.location.search
  expect(rows()).toEqual(['实验 e', '实验 f', '实验 start', '实验 platform'])
  await userEvent.selectOptions(screen.getByLabelText('统计结论'), 'untested')
  await waitFor(() => expect(rows()).toEqual(['实验 e']))
  expect(document.querySelectorAll('.progress-chart circle.dim')).toHaveLength(4) // d, the only card left, was never rated
  await userEvent.click(screen.getByRole('button', { name: '清除筛选' }))
  await userEvent.click(within(screen.getByRole('heading', { name: '证据不足但已采用' }).parentElement!).getByRole('button', { name: '筛选' }))
  await waitFor(() => expect(rows()).toEqual(['实验 start']))
  expect(search()).toBe('?verdict=unclear&decision=adopted')
  await userEvent.click(screen.getByRole('button', { name: '列表' })) // the filters stay
  await waitFor(() => expect(names('.experiment-list h3 a')).toEqual(['实验 start']))
  expect(new URLSearchParams(search()).get('verdict')).toBe('unclear')
  await userEvent.click(screen.getByRole('button', { name: '清除筛选' }))
  await waitFor(() => expect(names('h2')).toEqual(['2001 年 9 月 3 个实验', '未关联进化树 1 个实验：平台验收、标定与评测记录']))
  await userEvent.selectOptions(screen.getByLabelText('排序'), 'models')
  await waitFor(() => expect(names('h2')).toEqual([])) // another order has no months
  await userEvent.click(screen.getByRole('button', { name: 'Dashboard' }))
  expect(search()).toBe('?sort=models')
  expect(calls).toHaveLength(3)
})

test('the line of the search results has one fixed budget, and the time axis has real distances', () => {
  const cards = [card('a', { when: 1e9, results: [played(1500), played(1700, { search: 'puct', simulations: 100, ms: 90 }), played(1900, { search: 'puct', simulations: 400, ms: 1500 })] }), card('b', { when: 1e9 + 86400, results: [played(1600), played(1800, { search: 'puct', simulations: 100, ms: 200 })] }), card('c', { when: 1e9 + 10 * 86400, results: [played(1400)] })]
  expect(budgets(cards)).toEqual([['puct-100', 'PUCT 100（2 个模型）'], ['puct-400', 'PUCT 400（1 个模型）'], ['ms', '搜索，单步耗时 ≤ 1 秒']])
  const elo = (budget: string) => progress(cards, budget).search.map(d => d.result.elo)
  expect([elo('puct-100'), elo('puct-400'), elo('ms')]).toEqual([[1700, 1800], [1900], [1700, 1800]])
  expect(progress(cards, 'puct-100').direct.map(d => [Number(d.x.toFixed(2)), d.record])).toEqual([[0.17, true], [0.5, true], [0.83, false]])
  expect(progress(cards, 'puct-100', true).direct.map(d => Number(d.x.toFixed(2)))).toEqual([0.01, 0.11, 0.99])
})

test('a training keeps its colour when another one is taken out, and every curve says what it was measured on', async () => {
  const runs = ['r1', 'r2', 'r3'].map(id => ({ ...line(id), training: training(0.001), models: [] }))
  const series = (v: number): Series[] => [{ part: '', metric: 'loss', axis: 'epoch', points: [[1, v], [2, v / 2]] }, { part: '', metric: 'R3.kl', axis: 'epoch', points: [[1, v], [2, v / 3]] }]
  const all = { r1: series(1), r2: series(2), r3: series(3) }
  const { router } = open('/experiments/e?run=r1&run=r2&run=r3', { 'experiments/e': { ...experiment, training: runs }, 'curves?run=r1&run=r2&run=r3': all, 'curves?run=r2&run=r3': all, 'curves?run=r2&run=r3&run=r1': all })
  await waitFor(() => expect(document.querySelectorAll('.compare polyline')).toHaveLength(6))
  const colours = () => [...document.querySelectorAll('.compare figure:first-child .legend li')].map(l => [l.textContent, l.querySelector('i')!.className])
  expect(colours()).toEqual([['r1', 's1'], ['r2', 's2'], ['r3', 's3']])
  expect(names('.compare .source')).toEqual(['训练集', '验证集：R3 留出对局'])
  expect(document.querySelector('.compare svg')!.textContent).toContain('训练轮次（epoch）')
  expect(document.querySelector('.compare .caution')!.textContent).toContain('验证集不一定相同')
  await userEvent.click(screen.getByRole('checkbox', { name: 'r1' }))
  await waitFor(() => expect(colours()).toEqual([['r2', 's2'], ['r3', 's3']]))
  expect(router.state.location.search).toBe('?run=&run=r2&run=r3')
})

test('models are compared against a baseline that can be changed', async () => {
  const rate = (r: number, openings: number): Rate => ({ rate: r, error: 0.03, games: 2 * openings, played: 2 * openings, openings })
  const full = (id: string, lr: number) => ({ ...model(id), names: [id], path: '', output: null, input: null, strengths: [], seats: [], change: null, training: training(lr), network, run: null, tests: [], results: [], parent: null, children: [] })
  const c = { models: [full('a', 0.001), full('b', 0.01)], base: model('a').sha256, seeds: [], protocols: [{ opponent: 'D2', search: null, simulations: null, cells: [
    { model: model('a').sha256, rate: rate(0.5, 544), sets: [{ opponent: 'D2', purpose: 'daily', value: rate(0.5, 544) }], difference: null },
    { model: model('b').sha256, rate: rate(0.6, 544), sets: [{ opponent: 'D2', purpose: 'daily', value: rate(0.6, 544) }], difference: { opponent: 'D2', search: null, simulations: null, difference: 0.1, error: 0.04, openings: 544, paired: true, verdict: 'better' } }] }] } as unknown as Comparison
  const [a, b] = ['a', 'b'].map(x => model(x).sha256.slice(0, 16)), answers = { models: { direct: [player('a', 0.5), player('b', 0.6)], search: [], untested: [], overlap: 0 } }
  const { router, calls } = open('/models', { ...answers, [`compare?model=${a}&model=${b}`]: c, [`compare?model=${a}&model=${b}&base=${b}`]: { ...c, base: model('b').sha256 } })
  await userEvent.click(await screen.findByRole('checkbox', { name: '对比 a' }))
  await userEvent.click(screen.getByRole('checkbox', { name: '对比 b' }))
  await userEvent.click(screen.getByRole('link', { name: '对比所选 2 个模型' }))
  await screen.findByText('配置与数据集差异')
  const row = (name: string) => [...document.querySelectorAll('.comparison tr')].find(r => r.querySelector('th')?.textContent === name)
  expect([...row('学习率')!.querySelectorAll('td')].map(x => x.textContent)).toEqual(['0.001', '0.01'])
  expect(row('批大小')).toBeUndefined() // the same for both: below the table
  expect(row('无搜索 · 对 D2')!.textContent).toContain('▲ 显著提升 +10.0 ±4.0')
  await userEvent.click(screen.getByRole('button', { name: '设为基线' }))
  await waitFor(() => expect(new URLSearchParams(router.state.location.search).get('base')).toBe(b))
  expect(calls.filter(([url]) => url.startsWith('/api/compare'))).toHaveLength(2)
})

test('a conclusion is saved, and a failure keeps the text', async () => {
  const { calls } = open('/experiments/e', { 'experiments/e': experiment })
  await userEvent.click(await screen.findByRole('button', { name: '添加' }))
  await userEvent.type(screen.getByRole('textbox', { name: '中文' }), '有用')
  vi.stubGlobal('fetch', async () => new Response('{"detail":"locked"}', { status: 500 }))
  await userEvent.click(screen.getByRole('button', { name: '保存' }))
  expect((await screen.findByRole('alert')).textContent).toContain('locked')
  expect((screen.getByRole('textbox', { name: '中文' }) as HTMLTextAreaElement).value).toBe('有用')
  vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => { calls.push([url, init]); return new Response(JSON.stringify(url === '/api/tree' ? family : { ...experiment, conclusion: '有用' })) })
  await userEvent.click(screen.getByRole('button', { name: '保存' }))
  await screen.findByText('有用')
  expect(calls.find(([, init]) => init?.method === 'PATCH')?.[1]?.body).toBe('{"conclusion":"有用","conclusion_en":""}')
})

test('a run shows only the settings that differ from the run before it', async () => {
  open('/runs/side/new', { 'runs/side/new': run('side/new', { lr: 1, data: { games: 8 } }), 'runs?experiment=e&kind=training': [line('side/new'), line('side/old')], 'runs/side/old': run('side/old', { lr: 1, data: { games: 4 } }) })
  await screen.findByText('配置对照')
  expect([...document.querySelectorAll('table')[0].querySelectorAll('td')].map(c => c.textContent)).toEqual(['data.games', '4', '8'])
})

test('an unknown address and a broken service are told apart', async () => {
  open('/models/none', {})
  await screen.findByText('页面不存在')
  cleanup()
  vi.stubGlobal('fetch', async () => { throw new TypeError('offline') })
  render(<RouterProvider router={createMemoryRouter(routes, { initialEntries: ['/models'] })} />)
  await screen.findByText('数据读取失败')
})

test('the home page is the front of the tree: the goals and where they were reached, the strongest node, the latest branches', async () => {
  const hit = { card: 'b', model: { id: 'b'.padEnd(64, '0'), name: 'b' }, player: 'b', search: null, simulations: null, wins: 461, games: 600, rate: 461 / 600, low: 0.73, ms: 44, when: 1e9 }
  const tree: Tree = { ...family, cards: family.cards.map(c => (c.id === 'b' ? { ...c, marks: ['best-direct', 'goal:direct-d2'] } : c)),
    branches: [branch('b', ['b'], ['e'], { title: '加入数据集 N4', conclusion: '首次达成目标', when: 2e9 })],
    goals: [{ id: 'direct-d2', title: '无搜索胜 Minimax D2', about: '胜率 ≥ 70%', opponent: 'D2', book: 'gate-v4-d2d3', line: 0.7, limit: null, first: hit, best: hit, reached: 1 },
      { id: 'time-d3', title: '等时击败 Minimax D3', about: '', opponent: 'D3', book: 'gate-v4-d2d3', line: 0.5, limit: 400, first: null, best: null, reached: 0 }] }
  open('/', { status: { version: 'x', models: 1, games: 1, runs: 1, active: [], synced: null, sync_error: null }, tree })
  const goal = (await screen.findByText(/无搜索胜 Minimax D2/)).closest('section')!
  expect(within(goal).getByText('卡 b').getAttribute('href')).toBe('/models?view=tree&model=b')
  expect(goal.textContent).toContain('461 / 600 局')
  expect(screen.getByText(/等时击败/).closest('section')!.textContent).toContain('尚未达成')
  expect(screen.getAllByRole('link', { name: '卡 b' }).length).toBeGreaterThan(1) // also the strongest
  expect(screen.getByRole('link', { name: '加入数据集 N4' })).toBeTruthy()
})

test('a model page says where the model is in the tree, and its lineage is the tree’s', async () => {
  const tree: Tree = { ...family, branches: [branch('教师', ['b'], ['e'], { title: '教师对照' })] }
  const detail = { ...model('b'), sha256: 'b', names: ['b'], path: '/m/b.pt', input: null, output: null, run: null, parent: null, children: [], strengths: [], seats: [], change: null, results: [], network: null, training: null, tests: [] }
  open('/models/b', { 'models/b': detail, tree })
  expect(await screen.findByRole('heading', { level: 1, name: '卡 b' })).toBeTruthy()
  expect(screen.getByRole('link', { name: '教师对照' })).toBeTruthy()
  const from = screen.getAllByRole('link', { name: '卡 a' })[0]
  expect(from.getAttribute('href')).toBe('/models?view=tree&model=a')
  expect(screen.getByText(/蒸馏教师/)).toBeTruthy()
  expect(screen.getByText('+160')).toBeTruthy()
})

test('the roadmap: every step says what came of it, and a chosen step shows the evidence and its models', async () => {
  const rate = (label: string, value: number, extra: object = {}) => ({ label, value, low: value - 0.05, high: value + 0.05, wins: value * 200, games: 200, detail: null, note: null, group: null, link: { id: label, name: label }, ...extra })
  const roadmap: Roadmap = { nodes: [
    { id: 'mlp', parent: null, title: 'MLP + DQN', verdict: 'dead', conclusion: '赢不了随机走子', charts: [{ title: '各次训练', unit: 'rate', bars: Array.from({ length: 10 }, (_, i) => rate(`r${i}`, i / 100)), lines: [], reference: 0.5, marks: [], axis: null, source: '来源：日志' }], models: [] },
    { id: 'cnn', parent: 'mlp', title: '改用 CNN', verdict: 'works', conclusion: '胜率从 6% 升到 65%', charts: [{ title: '相同训练下的胜率', unit: 'rate', bars: [rate('MLP', 0.06), rate('CNN', 0.65)], lines: [], reference: 0.5, marks: [], axis: null, source: '来源：日志' }],
      models: [{ model: { id: 'c'.repeat(64), name: 'cnn_random_2k' }, against: { id: 'm'.repeat(64), name: 'mlp_stable' }, facts: [{ label: '算法', value: 'Double DQN' }],
        charts: [{ title: '参数量', unit: 'count', bars: [rate('cnn_random_2k', 1438545, { low: null, high: null })], lines: [], reference: null, marks: [], axis: null, source: '来源：模型文件' }] }] },
  ] }
  const { router } = open('/roadmap', { roadmap })
  await userEvent.click(await screen.findByRole('button', { name: /改用 CNN.*有效/ }))
  expect(router.state.location.search).toBe('?step=cnn')
  expect(screen.getByText('相同训练下的胜率')).toBeTruthy()
  expect(screen.getByText('65%')).toBeTruthy()
  await userEvent.click(screen.getByRole('button', { name: 'cnn_random_2k' }))
  expect(router.state.location.search).toBe('?step=cnn&model=cnn_random_2k')
  expect(screen.getByText('Double DQN')).toBeTruthy()
  expect(screen.getByText('对照：mlp_stable')).toBeTruthy()
  await userEvent.click(screen.getByRole('button', { name: /MLP \+ DQN.*不通/ }))
  expect(screen.getByText('最高 9%')).toBeTruthy()
})
