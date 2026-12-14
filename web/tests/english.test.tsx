import { cleanup, render, screen } from '@testing-library/react'
import { createMemoryRouter, RouterProvider } from 'react-router-dom'
import { afterEach, expect, test, vi } from 'vitest'

// The language is chosen when the page loads: before any module of the website.
vi.hoisted(() => localStorage.setItem('lang', 'en'))
const { routes } = await import('../src/routes')
const { count, many, seconds } = await import('../src/text')

afterEach(() => { cleanup(); vi.unstubAllGlobals() })

test('the English page says the same in English and asks the service for English texts', async () => {
  const headers: (string | undefined)[] = []
  const match = { id: 'm1', opponent: { id: 7, name: 'w8big', model: null }, seat: 1, moves: [37], position: { turn: 2, pawns: [37, 44], walls: [], stock: [10, 10], paths: [7, 8] }, before: null,
    legal: [], winner: 2, ending: 'resigned', takebacks: 0, value: null, created: 1 }
  vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => {
    headers.push((init?.headers as Record<string, string>)['X-Lang'])
    return new Response(JSON.stringify(url === '/api/play/m1' ? match : { detail: 'not found' }), { status: url === '/api/play/m1' ? 200 : 404 })
  })
  render(<RouterProvider router={createMemoryRouter(routes, { initialEntries: ['/play/m1'] })} />)
  await screen.findByRole('heading', { name: 'You resigned' })
  expect(screen.getByRole('button', { name: '切换到中文' }).textContent).toBe('中文')
  expect([...document.querySelectorAll('nav.site a')].map(a => a.textContent)).toEqual(['QUORIDORLAB', 'Home', 'Roadmap', 'Experiments', 'Models', 'Review', 'Play'])
  expect(document.body.textContent!.replace('中文', '')).not.toMatch(/[\u4e00-\u9fa5]/)  // only the switch back is in Chinese
  expect(headers).toEqual(['en'])
  expect(document.documentElement.lang).toBe('en')
})

test('numbers are written the English way', () => {
  expect([count(4128), many(5_700_000, 'parameters'), many(4128, 'parameters'), seconds(0.25), seconds(30)]).toEqual(['4,128', '5.7M parameters', '4,128 parameters', '250 ms', '30 s'])
})
