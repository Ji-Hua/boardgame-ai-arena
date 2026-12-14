import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { createMemoryRouter, RouterProvider } from 'react-router-dom'
import { afterEach, expect, test, vi } from 'vitest'
import type { ExperimentDetail, ModelLine, NetworkUse, Points, RankedPlayer, RunDetail, RunLine, Training, Tree, TreeCard } from '../src/api'
import { routes } from '../src/routes'

let players = 0
const model = (name: string): ModelLine => ({ sha256: name.padEnd(64, '0'), name, architecture: 'res15', parameters: 5_700_000, trained: 1, experiment: { id: 'e', name: 'Big' } })
const player = (name: string, d2: number | null, extra: Partial<RankedPlayer> = {}): RankedPlayer =>
  ({ player: ++players, name, search: null, simulations: null, settings: {}, d2: d2 === null ? null : { rate: d2, error: 0.02, games: 1088 }, d3: null, elo: null, model: model(name), leading: false, enough: true, ...extra })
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
  id: 'e', title: 'Big', question: 'Does size help?', conclusion: null, runs: 2, active: 0, failed: 1, models: 1, latest: 1, best: null, baseline: null, other: [], networks: [network],
  tests: [{ model: { id: 'w6', name: 'w6' }, dataset: 'held-out games', metric: 'top1', value: 0.846, before: 0.701, positions: 900 }],
  training: [{ ...line('new', { status: 'failed', error: 'ValueError: no parent' }), models: [], training: null }, { ...line('old'), training: training(0.001), models: [{ ...model('w6'), strengths: [player('w6', 0.74, { elo: 2059 })],
    change: { baseline: { id: 'b', name: 'base' }, differences: [{ opponent: 'D2', search: null, simulations: null, difference: 0.237, error: 0.037, openings: 544, paired: true, verdict: 'better' }] } }] }],
}

/** Opens an address of the website with the given answers of the service. */
function open(address: string, answers: Record<string, unknown>) {
  const calls: [string, RequestInit | undefined][] = []
  vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => {
    calls.push([url, init])
    const body = answers[url.replace('/api/', '')]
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
  await screen.findByText('最优组：95% 置信水平下无显著差异')
  expect([...document.querySelectorAll('h3')].map(h => h.textContent)).toEqual(['最优组：95% 置信水平下无显著差异', '显著落后', '样本不足'])
  expect(screen.getAllByLabelText('对 D2 胜率 74.3% ±2.0，去重后 1,088 局')).toHaveLength(1)
  await userEvent.type(screen.getByRole('searchbox'), 'tiny')
  await waitFor(() => expect(document.querySelectorAll('.row:not(.head)')).toHaveLength(1))
  expect(router.state.location.search).toBe('?q=tiny')
  expect(calls).toHaveLength(1)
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

const card = (id: string, extra: Partial<TreeCard> = {}): TreeCard => ({ id, title: `卡 ${id}`, model: model(id), run: null, route: 'big', when: 1e9, parent: null, relation: null, sources: [], comparison: null, trains: 'policy',
  results: [{ search: null, simulations: null, elo: 1900, error: 20, d2: null, d3: null }], greedy: null, fate: 'kept', reason: null, marks: [], mark: null, note: null, also: [], ...extra })
const family: Tree = { routes: [{ id: 'big', title: '大网络', about: '' }], main: ['b', 'a'], cards: [card('a'),
  card('b', { parent: 'a', relation: 'teacher', sources: [{ card: 'a', name: 'a', relation: 'teacher' }], marks: ['best-direct'], results: [{ search: null, simulations: null, elo: 2060, error: 20, d2: null, d3: null }, { search: 'puct', simulations: 100, elo: 2200, error: 20, d2: null, d3: null }] }),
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
  await userEvent.type(screen.getByLabelText('标记'), '转折点')
  vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => { calls.push([url, init]); return new Response(JSON.stringify(family)) })
  await userEvent.click(screen.getByRole('button', { name: '保存' }))
  await waitFor(() => expect(screen.queryByRole('button', { name: '保存' })).toBeNull())
  const [url, init] = calls.find(([, i]) => i?.method === 'PATCH')!
  expect([url, JSON.parse(init!.body as string)]).toEqual(['/api/tree/b', { title: '卡 b', note: null, mark: '转折点' }])
})

test('the scatter plot leaves out what a point does not know, and a point opens its model', async () => {
  const point = (id: string, extra: object) => ({ model: { id, name: id }, card: id, route: 'big', network: 'ResNet', search: null, simulations: null, elo: 1900, error: 20, parameters: 1e6, positions: null, seconds: null, ms: null, ...extra })
  const points: Points = { points: [point('a', {}), point('b', { parameters: 5e6, positions: 4e5, elo: 2060 }), point('b', { search: 'puct', simulations: 100, parameters: 5e6, positions: 4e5, elo: 2200 })], opponents: [{ name: 'Minimax D2', elo: 1882, ms: 50 }], setup: null }
  const { router } = open('/models?view=points', { tree: family, points })
  await waitFor(() => expect(document.querySelectorAll('circle')).toHaveLength(3))
  await userEvent.selectOptions(screen.getByLabelText('横轴'), 'positions')
  await waitFor(() => expect(document.querySelectorAll('circle')).toHaveLength(2))
  expect(screen.getByText(/另有 1 个数据点缺少“训练局面数”记录/)).toBeTruthy()
  expect(router.state.location.search).toContain('x=positions')
  await userEvent.click(screen.getByLabelText('b，无搜索，Elo 2060'))
  await waitFor(() => expect(router.state.location.pathname).toBe('/models/b'))
})

test('a conclusion is saved, and a failure keeps the text', async () => {
  const { calls } = open('/experiments/e', { 'experiments/e': experiment })
  await userEvent.click(await screen.findByRole('button', { name: '添加' }))
  await userEvent.type(screen.getByRole('textbox'), '有用')
  vi.stubGlobal('fetch', async () => new Response('{"detail":"locked"}', { status: 500 }))
  await userEvent.click(screen.getByRole('button', { name: '保存' }))
  expect((await screen.findByRole('alert')).textContent).toContain('locked')
  expect((screen.getByRole('textbox') as HTMLTextAreaElement).value).toBe('有用')
  vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => { calls.push([url, init]); return new Response(JSON.stringify({ ...experiment, conclusion: '有用' })) })
  await userEvent.click(screen.getByRole('button', { name: '保存' }))
  await screen.findByText('有用')
  expect(calls.find(([, init]) => init?.method === 'PATCH')?.[1]?.body).toBe('{"conclusion":"有用"}')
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
