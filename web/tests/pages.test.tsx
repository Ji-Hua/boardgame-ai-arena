import { cleanup, render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { createMemoryRouter, RouterProvider } from 'react-router-dom'
import { afterEach, expect, test, vi } from 'vitest'
import type { ExperimentDetail, ModelLine, RankedPlayer, RunDetail, RunLine } from '../src/api'
import { routes } from '../src/routes'

let players = 0
const model = (name: string): ModelLine => ({ sha256: name.padEnd(64, '0'), name, architecture: 'res15', parameters: 5_700_000, trained: 1, experiment: { id: 'e', name: 'Big' } })
const player = (name: string, d2: number | null, extra: Partial<RankedPlayer> = {}): RankedPlayer =>
  ({ player: ++players, name, search: null, simulations: null, settings: {}, d2: d2 === null ? null : { rate: d2, error: 0.02, games: 1088 }, d3: null, elo: null, model: model(name), leading: false, enough: true, ...extra })
const line = (id: string, extra: Partial<RunLine> = {}): RunLine =>
  ({ id, name: id, kind: 'training', status: 'succeeded', error: null, question: null, created: 1, finished: 2, experiment: { id: 'e', name: 'Big' }, ...extra })
const run = (id: string, config: object): RunDetail => ({ ...line(id), started: 1, source_commit: null, config: JSON.stringify(config), path: null, models: [], evaluation: null, curves: [] })
const experiment: ExperimentDetail = {
  id: 'e', title: 'Big', question: 'Does size help?', conclusion: null, runs: 2, active: 0, failed: 1, models: 1, latest: 1, best: null, baseline: null, other: [],
  training: [{ ...line('new', { status: 'failed', error: 'ValueError: no parent' }), models: [] }, { ...line('old'), models: [{ ...model('w6'), strengths: [player('w6', 0.74)],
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
  await screen.findByText('并列第一，误差内分不出高下')
  expect([...document.querySelectorAll('h3')].map(h => h.textContent)).toEqual(['并列第一，误差内分不出高下', '更弱', '局数太少，还不能判断'])
  expect(screen.getAllByLabelText('对 D2 74.3% ±2.0，1,088 局不同的棋')).toHaveLength(1)
  await userEvent.type(screen.getByRole('searchbox'), 'tiny')
  await waitFor(() => expect(document.querySelectorAll('.row:not(.head)')).toHaveLength(1))
  expect(router.state.location.search).toBe('?q=tiny')
  expect(calls).toHaveLength(1)
})

test('an experiment says whether each training helped, and why one failed', async () => {
  open('/experiments/e', { 'experiments/e': experiment })
  expect((await screen.findByText(/变强/)).textContent).toContain('+23.7')
  expect(screen.getByText('ValueError: no parent')).toBeTruthy()
})

test('a conclusion is saved, and a failure keeps the text', async () => {
  const { calls } = open('/experiments/e', { 'experiments/e': experiment })
  await userEvent.click(await screen.findByRole('button', { name: '填写' }))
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
  await screen.findByText('改动的参数')
  expect([...document.querySelectorAll('table')[0].querySelectorAll('td')].map(c => c.textContent)).toEqual(['data.games', '4', '8'])
})

test('an unknown address and a broken service are told apart', async () => {
  open('/models/none', {})
  await screen.findByText('没有找到这一页')
  cleanup()
  vi.stubGlobal('fetch', async () => { throw new TypeError('offline') })
  render(<RouterProvider router={createMemoryRouter(routes, { initialEntries: ['/models'] })} />)
  await screen.findByText('没能读取数据')
})
