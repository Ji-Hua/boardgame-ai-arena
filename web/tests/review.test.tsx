import { cleanup, render, screen, waitFor } from '@testing-library/react'
import userEvent from '@testing-library/user-event'
import { createMemoryRouter, RouterProvider } from 'react-router-dom'
import { afterEach, expect, test, vi } from 'vitest'
import type { GameDetail, GameList, PlayerLine, Review, Thoughts } from '../src/api'
import { routes } from '../src/routes'
import { moveName, moveTitle, place } from '../src/ui/moves'

const moves = [37, 43, 38, 108, 39]  // e2 e8 | e3 d4h e4
const position = (turn: 1 | 2, pawns: number[], walls: number[], paths: number[]) => ({ turn, pawns, walls, stock: [10, 10 - walls.length], paths })
const players = [{ id: 1, name: 'w6a · PUCT 100', model: 'a'.repeat(64) }, { id: 2, name: 'Minimax D2', model: null }]
const game: GameDetail = {
  id: '7', players, winner: 2, ending: 'goal', opening: 2, book: 'daily-v1 #3', evaluation: { id: 'job-1', name: 'gate' }, played: 1, moves, mistake: 0.1, blunder: 0.2,
  judge: { model: 'b'.repeat(64), name: 'judge', simulations: 400, deep: 1600 }, references: [{ id: 2, name: 'Minimax D2', model: null }, { id: 3, name: 'Minimax D3', model: null }],
  positions: [position(1, [36, 44], [], [8, 8]), position(2, [37, 44], [], [7, 8]), position(1, [37, 43], [], [7, 7]), position(2, [38, 43], [], [6, 7]), position(1, [38, 43], [108], [7, 7]), position(2, [39, 43], [108], [6, 7])],
}
const candidate = (move: number, rank: number, win: number) => ({ move, rank, share: 1 / (rank + 1), win, score: null })
const review: Review = {
  complete: true, defeat: { player: 1, worst: 2, behind: 3, start: 0.6 },
  sides: [{ moves: 2, loss: 0.14, agreement: 0.5, mistakes: 0, blunders: 1 }, { moves: 1, loss: 0, agreement: 1, mistakes: 0, blunders: 0 }],
  positions: [{ ply: 2, chance: 0.6, simulations: 1600, moves: [candidate(28, 1, 0.62), candidate(38, 2, 0.5)], rank: 2, loss: 0.28 }, { ply: 3, chance: 0.34, simulations: 1600, moves: [candidate(108, 1, 0.66)], rank: 1, loss: 0 },
    { ply: 4, chance: 0.33, simulations: 400, moves: [candidate(39, 1, 0.33)], rank: 1, loss: 0 }, { ply: 5, chance: 0.3, simulations: 400, moves: [], rank: null, loss: null }],
}
const own: Thoughts = { player: { id: '1', name: 'w6a · PUCT 100' }, kind: 'puct', value: 0.71, moves: [candidate(38, 1, 0.71)], rank: 1 }

function open(address: string, answers: Record<string, unknown>) {
  const calls: string[] = []
  vi.stubGlobal('fetch', async (url: string) => {
    calls.push(url.replace('/api/', ''))
    const body = answers[url.replace('/api/', '')]
    return new Response(JSON.stringify(body ?? { detail: 'not found' }), { status: body === undefined ? 404 : 200 })
  })
  const router = createMemoryRouter(routes, { initialEntries: [address] })
  render(<RouterProvider router={router} />)
  return { calls, router }
}
afterEach(() => { cleanup(); vi.unstubAllGlobals() })

test('a move is one number with one name', () => {
  expect([37, 0, 108, 208].map(moveName)).toEqual(['e2', 'a1', 'd4h', 'h8v'])
  expect(place(108)).toEqual([3, 3])
  expect([moveTitle(37), moveTitle(108), moveTitle(208)]).toEqual(['棋子移动至 e2', '横墙 d4h', '竖墙 h8v'])
})

test('a review names the mistake that lost the game and shows the better move on the board', async () => {
  const { router, calls } = open('/games/7', { 'games/7': game, 'games/7/review?quick=true': { ...review, complete: false }, 'games/7/review': review, 'games/7/thoughts/2?player=1': own })
  await waitFor(() => expect(document.querySelector('.decisive')?.textContent).toBe('负方（先手）最大失误：第 3 手 e3，胜率损失 28.0 个百分点；评审推荐 d2（胜率 62.0%）。'))
  await waitFor(() => expect(calls).toContain('games/7/review'))
  expect(screen.getByText('自第 3 手起，先手胜率未再回到 50%。')).toBeTruthy()
  await userEvent.click(screen.getByRole('button', { name: '第 3 手 e3' }))
  expect(router.state.location.search).toBe('?move=3')
  expect(document.querySelector('.board .hint title')?.textContent).toBe('棋子移动至 d2')
  expect([...document.querySelectorAll('.candidates tbody tr')].map(r => r.textContent)).toEqual(['1d250.0%62.0%', '2e3实际着法33.3%50.0%'])
  await userEvent.click(screen.getByRole('button', { name: '行棋方：w6a · PUCT 100' }))
  expect((await screen.findByText(/自评胜率 71.0%/)).textContent).toContain('评审评估 60.0%')
  expect(calls.filter(c => c === 'games/7')).toHaveLength(1)  // going through the moves loads nothing again
})

test('the arrow keys go through the game, and a wall leads to the move that placed it', async () => {
  const { router } = open('/games/7?move=4', { 'games/7': game, 'games/7/review?quick=true': review })
  await screen.findByText('双方表现')
  await userEvent.keyboard('{ArrowRight}')
  expect(router.state.location.search).toBe('?move=5')
  await userEvent.keyboard('{ArrowRight}')
  expect(router.state.location.search).toBe('?move=5')
  await userEvent.click(document.querySelector('.board .wall')!)
  expect(router.state.location.search).toBe('?move=4')
  expect(document.querySelector('.board .wall')!.classList).toContain('p2')
  await userEvent.keyboard('{Home}')
  expect(screen.getByText('初始局面。选择任意一手以查看其候选着法。')).toBeTruthy()
})

test('without the judge the game can still be replayed', async () => {
  open('/games/7?move=3', { 'games/7': game })
  expect(await screen.findByText('评审计算失败，请刷新重试。棋谱与最短路径不受影响。')).toBeTruthy()
  expect(document.querySelectorAll('.board .pawn')).toHaveLength(2)
})

test('the list is told from the side of the chosen player, and its filters are the address', async () => {
  const line = { id: '7', players, winner: 2, ending: 'goal', plies: 5, opening: 3, evaluation: { id: 'job-1', name: 'gate' }, played: null, outcome: 'loss' as const, reviewed: true, worst: 2 }
  const list: GameList = { games: [line], total: 31, counts: { win: 9, loss: 31 }, page: 1, pages: 2 }
  const all: PlayerLine[] = [{ id: 1, name: 'w6a · PUCT 100', kind: 'model', model: 'a'.repeat(64), search: 'puct', simulations: 100, elo: 2195, games: 40 }, { id: 2, name: 'Minimax D2', kind: 'minimax', model: null, search: null, simulations: null, elo: 1800, games: 900 }]
  const { router } = open('/games?player=1&result=loss', { players: all, 'games?player=1&result=loss': list, 'games?player=1&opponent=2&result=loss': list, 'games?player=1&opponent=2&result=loss&page=2': { ...list, page: 2 } })
  expect((await screen.findByRole('link', { name: '最大失误：第 3 手' })).getAttribute('href')).toBe('/games/7?move=3')
  expect(screen.getByRole('button', { name: '全部 40' })).toBeTruthy()
  await userEvent.selectOptions(screen.getByLabelText('对手'), '2')
  await waitFor(() => expect(router.state.location.search).toBe('?player=1&result=loss&opponent=2'))
  await userEvent.click(screen.getByRole('button', { name: '下一页' }))
  await waitFor(() => expect(router.state.location.search).toBe('?player=1&result=loss&opponent=2&page=2'))
})
