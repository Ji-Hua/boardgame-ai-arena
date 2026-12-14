import { expect, test } from 'vitest'
import type { Tree, TreeCard } from '../src/api'
import { around, CARD, layout } from '../src/ui/layout'

const day = (d: number) => new Date(2026, 9, d, 12).getTime() / 1000
const card = (id: string, when: number, extra: Partial<TreeCard> = {}): TreeCard => ({ id, title: id, model: null, run: null, route: 'one', when: day(when), parent: null, relation: null, sources: [], comparison: null, texts: {}, trains: null, results: [], greedy: null, fate: 'open', reason: null, marks: [], mark: null, note: null, also: [], ...extra, comparison_title: extra.comparison_title ?? extra.comparison ?? null })
const from = (parent: string, relation: 'weights' | 'teacher' = 'weights') => ({ parent, relation })
const tree = (cards: TreeCard[], main: string[] = []): Tree => ({ routes: [...new Set(cards.map(c => c.route))].map(id => ({ id, title: id, about: '' })), cards, main, branches: [], seeds: [], opponents: [], goals: [] })
const place = (t: ReturnType<typeof layout>) => new Map(t.cards.map(c => [c.card.id, c]))

test('time goes to the right, and a model stands to the right of the one it came from even on the same day', () => {
  const by = place(layout(tree([card('a', 1), card('b', 1, from('a')), card('c', 2)])))
  expect(by.get('b')!.x).toBeGreaterThan(by.get('a')!.x + CARD.width)
  expect(by.get('c')!.x).toBeGreaterThan(by.get('b')!.x + CARD.width)
})

test('no two boxes cover each other, and every box is inside the region of its route', () => {
  const cards = Array.from({ length: 40 }, (_, i) => card(`c${i}`, 1 + (i % 5), { route: `r${i % 3}`, comparison: i % 4 ? null : `g${i % 8}`, ...(i > 6 ? from(`c${i - 6}`) : {}) }))
  const t = layout(tree(cards.sort((a, b) => a.when - b.when)))
  expect(t.cards).toHaveLength(40)
  for (const a of t.cards) {
    const region = t.regions.find(r => r.id === a.card.route)!
    expect(a.x >= region.x && a.y >= region.y && a.x + CARD.width <= region.x + region.width && a.y + CARD.height <= region.y + region.height).toBe(true)
    for (const b of t.cards) if (a !== b) expect(Math.abs(a.x - b.x) >= CARD.width || Math.abs(a.y - b.y) >= CARD.height).toBe(true)
  }
})

test('routes that cover each other in time have their own bands', () => {
  const t = layout(tree([card('a', 1), card('b', 3), card('c', 2, { route: 'two' })]))
  const [one, two] = t.regions
  expect(two.y >= one.y + one.height || one.y >= two.y + two.height).toBe(true)
})

test('models of one comparison share a frame and one line from where they came from', () => {
  const t = layout(tree([card('a', 1), card('puct', 2, { ...from('a'), comparison: 'PUCT 和 Gumbel' }), card('gumbel', 2, { ...from('a'), comparison: 'PUCT 和 Gumbel' })]))
  expect(t.frames.map(f => f.title)).toEqual(['PUCT 和 Gumbel'])
  expect(t.edges).toHaveLength(1)
  expect(t.edges[0].to.sort()).toEqual(['gumbel', 'puct'])
})

test('the header has months and days, and a long pause is told instead of drawn', () => {
  const t = layout(tree([card('a', 1), card('b', 2), card('c', 60)]))
  expect(t.months.map(m => m.label)).toEqual(['10 月', '11 月'])
  expect(t.days.slice(0, 2).map(d => d.label)).toEqual(['1 日', '2 日'])
  expect(t.breaks.map(b => b.days)).toEqual([58])
})

test('a model whose origin is hidden is still drawn', () => {
  const t = layout(tree([card('b', 2, from('gone'))]))
  expect([t.cards.length, t.edges.length]).toEqual([1, 0])
})

test('a part of the tree keeps the order of the whole, without the gaps', () => {
  // x has nothing to do with the last group; without it the group must still stand to the right of the one before it.
  const all = tree([card('a', 1), card('x', 2, from('a')), card('m1', 3, { ...from('x'), comparison: 'M' }), card('m2', 3, { ...from('x'), comparison: 'M' }), card('n1', 3, { ...from('m1'), comparison: 'N' }), card('n2', 3, { ...from('m2'), comparison: 'N' }), card('z', 4)])
  const { near, core } = around(all, [{ cards: ['n1', 'n2'] }])
  expect([...core]).toEqual(['n1', 'n2'])
  expect(around({ cards: all.cards.map(c => ({ ...c, sources: c.parent ? [{ card: c.parent, name: '', relation: 'weights' as const }] : [] })) }, [{ cards: ['n1', 'n2'] }]).near).toEqual(new Set(['n1', 'n2', 'm1', 'm2']))
  const part = layout(all, new Set([...near, 'a', 'm2'])), by = place(part)
  expect([...by.keys()].sort()).toEqual(['a', 'm2', 'n1', 'n2'])
  expect(by.get('m2')!.x - by.get('a')!.x).toBe(by.get('n1')!.x - by.get('m2')!.x) // neither the column of x nor its day is left
  expect(part.days.map(d => d.label)).toEqual(['1 日', '3 日'])
  expect(part.frames.map(f => [f.title, f.height])).toEqual([['M', CARD.height + 17], ['N', 2 * CARD.height + 32 + 17]])
  expect(part.edges.map(e => [e.from, e.to])).toEqual([['m2', ['n2']]])
})
