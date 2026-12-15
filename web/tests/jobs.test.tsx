import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { createMemoryRouter, RouterProvider } from 'react-router-dom'
import { afterEach, expect, test, vi } from 'vitest'
import type { JobDraft, JobOptions, RunDetail } from '../src/api'
import { routes } from '../src/routes'

const options: JobOptions = { writes: true, source: 'c'.repeat(40), gpu: 'RTX', cpu_runs: 2, ranges: { cpus: { low: 1, high: 12 }, memory_gb: { low: 2, high: 48 }, timeout_h: { low: 0.05, high: 72 } },
  entries: [{ id: 'train', title: '训练网络', about: null, kind: 'train', gpu: true, format: 'json', templates: ['a.json'], follow_ups: true, cpus: 6, memory_gb: 24, timeout_h: 12 },
    { id: 'arena', title: '评测批次', about: 'Checkpoints against a gate.', kind: 'evaluate', gpu: false, format: 'json', templates: [], follow_ups: false, cpus: 4, memory_gb: 8, timeout_h: 6 }] }
const draft = (extra: Partial<JobDraft> = {}): JobDraft => ({ entry: 'train', name: 'first', experiment: 'e', config: JSON.stringify({ lr: 0.001, net: { blocks: 15 } }, null, 2), format: 'json', cpus: 6, memory_gb: 24, timeout_h: 12, on_success: [], priority: 0, ...extra })
const run = (status: string): RunDetail => ({ id: 'job-1', name: 'first', kind: 'training', status, error: null, question: null, created: 1, started: 1, finished: null, experiment: null, progress: null,
  source_commit: null, config: '{}', path: null, models: [], evaluation: null, curves: [], training: null, networks: [], tests: [] })

/** Opens an address with the given answers; a function answers a request that changes something. */
function open(address: string, answers: Record<string, unknown>) {
  const calls: [string, unknown][] = []
  vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => {
    const key = url.replace('/api/', ''), body = init?.body ? JSON.parse(String(init.body)) : undefined
    if (init?.method === 'POST') calls.push([key, body])
    const answer = answers[key], value = typeof answer === 'function' ? answer(body) : answer
    if (value instanceof Response) return value
    return new Response(JSON.stringify(value ?? { detail: 'not found' }), { status: value === undefined ? 404 : 200 })
  })
  const router = createMemoryRouter(routes, { initialEntries: [address] })
  render(<RouterProvider router={router} />)
  return { calls, router }
}
afterEach(() => { cleanup(); vi.unstubAllGlobals(); localStorage.clear() })

test('an earlier run is started again with one setting changed, and the change is shown before it is sent', async () => {
  const { calls, router } = open('/runs/new?from=job-1', { 'jobs/options': options, experiments: [], 'jobs/draft?run=job-1': draft(), jobs: { id: 'job-2', known: true }, 'runs/job-2': run('queued') })
  const config = await screen.findByLabelText('配置（JSON）') as HTMLTextAreaElement
  expect(screen.getByText('配置与原运行完全一致。')).toBeTruthy()
  expect((screen.getByLabelText('运行类型') as HTMLSelectElement).disabled).toBe(true)
  fireEvent.change(config, { target: { value: config.value.replace('0.001', '0.0003') } })
  expect(screen.getByText('与原运行相比修改了 1 项')).toBeTruthy()
  expect([...document.querySelectorAll('.changes tbody td')].map(c => c.textContent)).toEqual(['lr', '0.001', '0.0003'])
  fireEvent.change(config, { target: { value: '{' } })
  expect(screen.getByText(/JSON 格式有误/)).toBeTruthy()
  expect((screen.getByRole('button', { name: '提交运行' }) as HTMLButtonElement).disabled).toBe(true)
  fireEvent.change(config, { target: { value: '{"lr": 0.0003}' } })
  expect((screen.getByRole('button', { name: '提交运行' }) as HTMLButtonElement).disabled).toBe(true) // no token yet
  await userEvent.type(screen.getByLabelText(/写入令牌/), 'secret')
  await userEvent.clear(screen.getByLabelText('名称'))
  await userEvent.type(screen.getByLabelText('名称'), 'second')
  await userEvent.click(screen.getByRole('button', { name: '提交运行' }))
  await waitFor(() => expect(router.state.location.pathname).toBe('/runs/job-2'))
  expect(calls).toEqual([['jobs', { ...draft(), name: 'second', config: '{"lr": 0.0003}', token: 'secret' }]])
  expect(localStorage.getItem('platform-token')).toBe('secret')
})

test('a new run starts from a kind and one of its files; a refusal is shown in the controller\'s words', async () => {
  localStorage.setItem('platform-token', 'secret')
  const { router } = open('/runs/new', { 'jobs/options': options, experiments: [{ id: 'e', title: 'Big' }], 'jobs/draft?entry=train': draft({ name: '', experiment: null, config: '{}' }),
    'jobs/draft?entry=train&template=a.json': draft({ name: '', experiment: null, config: '{"episodes": 5}' }), 'jobs/draft?entry=arena': draft({ entry: 'arena', name: '', experiment: null, config: '{"gate": "g"}', cpus: 4 }),
    jobs: () => new Response(JSON.stringify({ detail: 'Gate protocol g does not exist' }), { status: 422 }) })
  await screen.findByLabelText('配置（JSON）')
  await userEvent.selectOptions(screen.getByLabelText('配置模板'), 'a.json')
  await waitFor(() => expect((screen.getByLabelText('配置（JSON）') as HTMLTextAreaElement).value).toBe('{"episodes": 5}'))
  expect(router.state.location.search).toBe('?kind=train&file=a.json')
  expect(screen.getByLabelText(/成功后的后续步骤/)).toBeTruthy()
  await userEvent.selectOptions(screen.getByLabelText('运行类型'), 'arena')
  await screen.findByText('Checkpoints against a gate.', {}, { timeout: 3000 })
  expect(screen.queryByLabelText('配置模板')).toBeNull()
  expect(screen.queryByLabelText(/成功后的后续步骤/)).toBeNull()
  expect(screen.getByText(/不占用 GPU：最多同时运行 2 个/)).toBeTruthy()
  await userEvent.click(screen.getByRole('button', { name: '提交运行' }))
  await screen.findByText('提交失败：Gate protocol g does not exist')
})

test('a run that is going can be stopped, and its output read', async () => {
  let status = 'running'
  const { calls } = open('/runs/job-1', { 'runs/job-1': () => run(status), 'jobs/job-1/log?lines=400': { text: 'epoch 1\nepoch 2\n' }, 'jobs/job-1/cancel': () => { status = 'cancelled'; return { id: 'job-1', known: true } } })
  expect((await screen.findByRole('link', { name: '复制并修改' })).getAttribute('href')).toBe('/runs/new?from=job-1')
  fireEvent(document.querySelector('details.output')!, new Event('toggle'))
  ;(document.querySelector('details.output') as HTMLDetailsElement).open = true
  fireEvent(document.querySelector('details.output')!, new Event('toggle'))
  await screen.findByText(/epoch 2/)
  await userEvent.click(screen.getByRole('button', { name: '取消运行' }))
  await userEvent.type(screen.getByLabelText(/写入令牌/), 'secret')
  await userEvent.click(screen.getByRole('button', { name: '确认取消运行' }))
  await waitFor(() => expect(screen.queryByRole('button', { name: '取消运行' })).toBeNull())
  expect(calls).toEqual([['jobs/job-1/cancel', { token: 'secret' }]])
})
