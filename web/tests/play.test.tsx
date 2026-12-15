import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { createMemoryRouter, RouterProvider } from 'react-router-dom'
import { afterEach, expect, test, vi } from 'vitest'
import type { Match, Opponent } from '../src/api'
import { routes } from '../src/routes'
import { aim } from '../src/ui/Board'
import { moveFrom, moveName } from '../src/ui/moves'

// The board's own units: squares are 46 wide with grooves of 8, starting 22 from the edge; row 9 is at the top.
const square = (x: number, y: number) => [22 + x * 54 + 23, 22 + (8 - y) * 54 + 23] as const

test('a point on the board is a square, or the nearest wall in a groove', () => {
  expect(moveName(aim(...square(4, 0), 'h')!)).toBe('e1')
  expect(moveName(aim(...square(8, 8), 'h')!)).toBe('i9')
  const [x, y] = square(3, 3)
  expect(moveName(aim(x + 10, y - 27, 'h')!)).toBe('d4h')  // in the groove above d4, nearer the right end
  expect(moveName(aim(x - 10, y - 27, 'h')!)).toBe('c4h')
  expect(moveName(aim(x + 27, y + 10, 'h')!)).toBe('d3v')  // in the groove right of d4, lower half
  expect([aim(x + 27, y - 27, 'h'), aim(x + 27, y - 27, 'v')].map(m => moveName(m!))).toEqual(['d4h', 'd4v'])  // the crossing
  expect(aim(5, 5, 'h')).toBeNull()
})

test('moves are typed as they are written', () => {
  expect([moveFrom('e2'), moveFrom(' D4H '), moveFrom('h8v'), moveFrom('i4h'), moveFrom('e10'), moveFrom('x')]).toEqual([37, 81 + 27, 208, null, null, null])
})

const start = { turn: 1 as const, pawns: [36, 44], walls: [], stock: [10, 10], paths: [8, 8] }
const match = (moves: number[], extra: Partial<Match> = {}): Match => ({
  id: 'm1', opponent: { id: 7, name: 'w8big', model: 'a'.repeat(64) }, seat: 1, moves, position: start, before: null, legal: [27, 37, 45], winner: 0, ending: null, takebacks: 0, value: null, created: 1, ...extra,
})

function open(address: string, answers: Record<string, unknown>) {
  const calls: [string, string | undefined][] = []
  vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => {
    calls.push([url.replace('/api/', ''), init?.body as string | undefined])
    const body = answers[url.replace('/api/', '')]
    return new Response(JSON.stringify(body ?? { detail: 'not found' }), { status: body === undefined ? 404 : 200 })
  })
  const router = createMemoryRouter(routes, { initialEntries: [address] })
  render(<RouterProvider router={router} />)
  return { calls, router }
}
afterEach(() => { cleanup(); vi.unstubAllGlobals() })

test('a move is sent with the position it was made on, and the answer is shown', async () => {
  const answered = match([37, 43], { position: { turn: 1, pawns: [37, 43], walls: [], stock: [10, 10], paths: [7, 7] }, before: { turn: 2, pawns: [37, 44], walls: [], stock: [10, 10], paths: [7, 8] }, value: 0.62, legal: [38] })
  const { calls } = open('/play/m1', { 'play/m1': match([]), 'play/m1/moves': answered })
  fireEvent.keyDown(await screen.findByRole('button', { name: '棋子移动至 e2' }), { key: 'Enter' })
  await screen.findByText('62.0%')
  expect(calls.at(-1)).toEqual(['play/m1/moves', JSON.stringify({ ply: 0, move: 37 })])
  expect(screen.getAllByRole('listitem').map(li => li.textContent)).toEqual(['1e2', '2e8'])
})

test('a finished game links to its review, and a new game keeps the opponent', async () => {
  const opponents: Opponent[] = [{ id: 7, name: 'w8big', kind: 'model', model: 'a'.repeat(64), search: null, simulations: null, elo: 1995 }, { id: 2, name: 'Minimax D2', kind: 'minimax', model: null, search: null, simulations: null, elo: 1700 }]
  const { router } = open('/play/m1', { 'play/m1': match([37], { ending: 'resigned', winner: 2, legal: [] }), 'play/opponents': opponents, 'games?people=true': { games: [], total: 0, counts: {}, page: 1, pages: 1 } })
  await screen.findByRole('heading', { name: '你认输了' })
  expect(screen.getByRole('link', { name: '复盘这局' }).getAttribute('href')).toBe('/games/play-m1')
  await userEvent.click(screen.getByRole('link', { name: '新对局' }))
  await waitFor(() => expect(router.state.location.pathname).toBe('/play'))
  expect((screen.getByRole('combobox') as HTMLSelectElement).value).toBe('7')
})
