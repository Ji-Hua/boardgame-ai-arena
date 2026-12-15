import type { Tree, TreeCard } from '../api'
import { t } from '../lang'

/** Where every box and line of the model tree goes. Pure: the same cards always give the same picture. */
export const CARD = { width: 180, height: 54 }
/** The height of the time axis on top. */
export const HEAD = 46
const GAP = { x: 44, y: 32 }, ROWS = 4, TITLE = 38, PAD = 14, BREAK = 70, LONG = 20 // days without any model that are worth saying

export interface Placed { card: TreeCard; x: number; y: number }
export interface Region { id: string; x: number; y: number; width: number; height: number }
/** id: the branch, which is the comparison the cards belong to. */
export interface Frame { id: string; title: string; x: number; y: number; width: number; height: number }
/** to: one card, or a whole group of compared cards that come from the same model. */
export interface Edge { from: string; to: string[]; relation: 'weights' | 'teacher'; main: boolean; path: string }
export interface Layout {
  width: number; height: number; cards: Placed[]; regions: Region[]; frames: Frame[]; edges: Edge[]
  days: { x: number; label: string }[]; months: { x: number; width: number; label: string }[]; breaks: { x: number; days: number }[]
}

interface Unit { route: string; key: string | null; title: string | null; day: string; cells: Map<string, [number, number]>; width: number; height: number; first: number }
interface Spot { route: string; column: number; row: number }

/** The cards of some branches with the models they came from and the models that came from them. */
export function around(tree: Pick<Tree, 'cards'>, branches: { cards: string[] }[]): { near: Set<string>; core: Set<string> } {
  const core = new Set(branches.flatMap(b => b.cards)), near = new Set(core)
  for (const c of tree.cards) for (const s of c.sources) if (core.has(c.id)) near.add(s.card); else if (core.has(s.card)) near.add(c.id)
  return { near, core }
}

export const dayOf = (seconds: number) => { const d = new Date(seconds * 1000); return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}` }
const daysBetween = (a: string, b: string) => Math.round((Date.parse(b) - Date.parse(a)) / 864e5)

/** Cards of one comparison on one day stay together: those built on others of the group to the right of them, at most ROWS in a column. */
function unit(cards: TreeCard[], main: Set<string>): Unit {
  const ids = new Set(cards.map(c => c.id)), cells = new Map<string, [number, number]>()
  const depth = (c: TreeCard): number => { const p = cards.find(x => x.id === c.parent && x.id !== c.id); return p ? 1 + depth(p) : 0 }
  const levels = new Map<number, TreeCard[]>()
  for (const c of cards) levels.set(depth(c), [...(levels.get(depth(c)) ?? []), c])
  let column = 0, height = 0
  for (const [, level] of [...levels].sort((a, b) => a[0] - b[0])) {
    const ordered = [...level].sort((a, b) => Number(main.has(b.id)) - Number(main.has(a.id)) || a.when - b.when)
    ordered.forEach((c, i) => cells.set(c.id, [column + Math.floor(i / ROWS), i % ROWS]))
    height = Math.max(height, Math.min(ROWS, ordered.length)); column += Math.ceil(ordered.length / ROWS)
  }
  return { route: cards[0].route, key: ids.size > 1 ? cards[0].comparison : null, title: ids.size > 1 ? cards[0].comparison_title ?? cards[0].comparison : null, day: dayOf(cards[0].when), cells, width: column, height, first: Math.min(...cards.map(c => c.when)) }
}

/** only: a part of the tree. Its cards keep their order and neighbours; the empty columns and rows between them go. */
export function layout(tree: Pick<Tree, 'cards' | 'main' | 'routes'>, only?: Set<string>): Layout {
  const main = new Set(tree.main), byId = new Map(tree.cards.map(c => [c.id, c]))
  const groups = new Map<string, TreeCard[]>()
  for (const c of tree.cards) { const key = `${c.route}|${dayOf(c.when)}|${c.comparison ?? c.id}`; groups.set(key, [...(groups.get(key) ?? []), c]) }
  const units = [...groups.values()].map(g => unit(g, main)).sort((a, b) => a.first - b.first)
  // The main line keeps to the top row: it goes before an earlier card of the same day that fits below it.
  const onMain = (u: Unit) => [...u.cells.keys()].some(id => main.has(id))
  units.forEach((u, i) => {
    for (; i > 0 && onMain(u); i--) {
      const before = units[i - 1]
      if (before.route !== u.route || before.day !== u.day || onMain(before) || before.height + u.height > ROWS || [...u.cells.keys()].some(id => before.cells.has(byId.get(id)!.parent ?? ''))) break
      units[i - 1] = u; units[i] = before
    }
  })

  // 1. Columns and rows, day by day. A card stands to the right of what it was built on.
  const spots = new Map<string, Spot>(), taken = new Set<string>()
  let days = [...new Set(units.map(u => u.day))].sort()
  const dayStart = new Map<string, number>()
  let columns = 0
  for (const day of days) {
    const start = columns
    dayStart.set(day, start)
    for (const u of units.filter(x => x.day === day)) {
      let column = start, wish: number | null = null
      for (const [id, [dx, dy]] of u.cells) {
        const parent = byId.get(id)!.parent, at = parent && !u.cells.has(parent) ? spots.get(parent) : undefined
        if (!at) continue
        column = Math.max(column, at.column + 1 - dx)
        if (at.route === u.route && (wish === null || main.has(id))) wish = at.row - dy
      }
      const free = (c: number, r: number) => { for (let x = 0; x < u.width; x++) for (let y = 0; y < u.height; y++) if (taken.has(`${u.route}|${c + x}|${r + y}`)) return false; return true }
      for (;; column++) {
        const rows = Array.from({ length: ROWS - u.height + 1 }, (_, r) => r).filter(r => free(column, r)).sort((a, b) => Math.abs(a - (wish ?? 0)) - Math.abs(b - (wish ?? 0)))
        if (!rows.length) continue
        const row = rows[0]
        for (let x = 0; x < u.width; x++) for (let y = 0; y < u.height; y++) taken.add(`${u.route}|${column + x}|${row + y}`)
        for (const [id, [dx, dy]] of u.cells) spots.set(id, { route: u.route, column: column + dx, row: row + dy })
        columns = Math.max(columns, column + u.width)
        break
      }
    }
  }

  if (only) {
    for (const id of [...spots.keys()]) if (!only.has(id)) spots.delete(id)
    const sorted = (values: number[]) => [...new Set(values)].sort((a, b) => a - b), all = [...spots.values()], kept = sorted(all.map(s => s.column))
    const rows = new Map(tree.routes.map(r => [r.id, sorted(all.filter(s => s.route === r.id).map(s => s.row))]))
    for (const [id, s] of spots) spots.set(id, { route: s.route, column: kept.indexOf(s.column), row: rows.get(s.route)!.indexOf(s.row) })
    const starts = days.map(d => kept.filter(c => c < dayStart.get(d)!).length)
    days.forEach((d, i) => dayStart.set(d, starts[i]))
    days = days.filter((_, i) => starts[i] < (starts[i + 1] ?? kept.length)); columns = kept.length
  }

  // 2. Every route is a block of its own. Two routes share a band only where a whole column lies between them, so routes that follow each other closely run in parallel.
  // A part of the tree is small: there it is enough that they do not overlap.
  const apart = only ? 0 : 1
  const span = new Map<string, { from: number; to: number; rows: number }>()
  for (const s of spots.values()) { const r = span.get(s.route) ?? { from: s.column, to: s.column, rows: 0 }; span.set(s.route, { from: Math.min(r.from, s.column), to: Math.max(r.to, s.column), rows: Math.max(r.rows, s.row + 1) }) }
  const bands: string[][] = [], band = new Map<string, number>()
  for (const { id } of tree.routes) {
    const me = span.get(id)
    if (!me) continue
    let i = bands.findIndex(b => b.every(o => { const other = span.get(o)!; return other.to + apart < me.from || me.to + apart < other.from }))
    if (i < 0) i = bands.push([]) - 1
    bands[i].push(id); band.set(id, i)
  }

  // 3. Pixels.
  const breaks: Layout['breaks'] = [], left: number[] = []
  let x = PAD
  days.forEach((day, i) => {
    const quiet = i ? daysBetween(days[i - 1], day) : 0
    if (quiet > LONG) { breaks.push({ x: x + (BREAK - GAP.x) / 2, days: quiet }); x += BREAK }
    const end = i + 1 < days.length ? dayStart.get(days[i + 1])! : columns
    for (let c = dayStart.get(day)!; c < end; c++) { left.push(x); x += CARD.width + GAP.x }
  })
  const width = x - GAP.x + PAD
  const top: number[] = []
  let y = HEAD
  for (const b of bands) { top.push(y); y += TITLE + Math.max(...b.map(r => span.get(r)!.rows)) * (CARD.height + GAP.y) + 10 }
  const rowY = (route: string, row: number) => top[band.get(route)!] + TITLE + GAP.y / 2 + row * (CARD.height + GAP.y)
  const cards = tree.cards.filter(c => spots.has(c.id)).map(card => { const s = spots.get(card.id)!; return { card, x: left[s.column], y: rowY(s.route, s.row) } })
  const regions = [...span].map(([id, s]) => ({ id, x: left[s.from] - PAD, y: top[band.get(id)!], width: left[s.to] + CARD.width + PAD - (left[s.from] - PAD), height: TITLE + s.rows * (CARD.height + GAP.y) }))
  const frames = units.filter(u => u.key && [...u.cells.keys()].some(id => spots.has(id))).map((u): Frame => {
    const inside = [...u.cells.keys()].flatMap(id => spots.get(id) ?? []), xs = inside.map(s => left[s.column]), ys = inside.map(s => rowY(u.route, s.row))
    const x = Math.min(...xs) - 7, y = Math.min(...ys) - 9
    return { id: u.key!, title: u.title!, x, y, width: Math.max(...xs) + CARD.width + 7 - x, height: Math.max(...ys) + CARD.height + 8 - y }
  })

  // 4. Lines run in the gaps between cards and never through one.
  const at = new Map(cards.map(p => [p.card.id, p])), busy = new Set<string>()
  for (const s of spots.values()) busy.add(`${s.route}|${s.column}|${s.row}`)
  const clear = (route: string, row: number, from: number, to: number) => {
    for (let c = from; c <= to; c++) for (const [r, i] of band) if (i === band.get(route) && busy.has(`${r}|${c}|${row}`)) return false
    return true
  }
  const lanes = new Map<string, number>() // lines from different parents keep a little apart
  const edges = units.flatMap(u => {
    // Cards of one comparison that come from the same model share one line, which ends at the first of them.
    const bundles = new Map<string, TreeCard[]>()
    for (const id of u.cells.keys()) {
      const c = byId.get(id)!
      if (c.parent && at.has(id) && at.has(c.parent)) { const key = u.cells.has(c.parent) ? `${c.parent}|${id}` : `${c.parent}|${c.relation}`; bundles.set(key, [...(bundles.get(key) ?? []), c]) }
    }
    return [...bundles.values()].map((cards): Edge => {
      const c = [...cards].sort((a, b) => Number(main.has(b.id)) - Number(main.has(a.id)) || spots.get(a.id)!.column - spots.get(b.id)!.column || spots.get(a.id)!.row - spots.get(b.id)!.row)[0]
      const p = at.get(c.parent!)!, child = at.get(c.id)!, a = spots.get(c.parent!)!, b = spots.get(c.id)!
      if (!lanes.has(c.parent!)) lanes.set(c.parent!, lanes.size)
      const shift = ((lanes.get(c.parent!)! % 5) - 2) * 4
      const x0 = p.x + CARD.width, y0 = p.y + CARD.height / 2, x1 = child.x, y1 = child.y + CARD.height / 2
      const before = x1 - GAP.x / 2 + shift - 4, after = x0 + GAP.x / 2 + shift + 2
      let corners: [number, number][]
      if (y0 === y1 && clear(a.route, a.row, a.column + 1, b.column - 1)) corners = []
      else if (clear(a.route, a.row, a.column + 1, b.column - 1)) corners = [[before, y0], [before, y1]]
      else if (clear(b.route, b.row, a.column + 1, b.column - 1)) corners = [[after, y0], [after, y1]]
      else { const corridor = child.y - GAP.y + 8 + shift / 4; corners = [[after, y0], [after, corridor], [before, corridor], [before, y1]] }
      return { from: c.parent!, to: cards.map(x => x.id), relation: c.relation ?? 'weights', main: main.has(c.id) && main.has(c.parent!), path: rounded([[x0, y0], ...corners, [x1, y1]]) }
    })
  })

  const months: Layout['months'] = []
  days.forEach((day, i) => {
    const label = t(`${Number(day.slice(5, 7))} 月`, ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'][Number(day.slice(5, 7)) - 1]), from = left[dayStart.get(day)!], end = (i + 1 < days.length ? dayStart.get(days[i + 1])! : columns) - 1
    const last = months.at(-1), to = left[end] + CARD.width
    if (last && days[i - 1]?.slice(0, 7) === day.slice(0, 7)) last.width = to - last.x; else months.push({ x: from, width: to - from, label })
  })
  return { width, height: y, cards, regions, frames, edges, months, breaks, days: days.map(d => ({ x: left[dayStart.get(d)!], label: t(`${Number(d.slice(8))} 日`, `${Number(d.slice(8))}`) })) }
}

/** A line through right-angled corners, each rounded a little. */
function rounded(points: [number, number][]) {
  let d = `M${points[0][0]} ${points[0][1]}`
  for (let i = 1; i < points.length - 1; i++) {
    const [px, py] = points[i - 1], [x, y] = points[i], [nx, ny] = points[i + 1]
    const r = Math.min(8, (Math.abs(x - px) + Math.abs(y - py)) / 2, (Math.abs(nx - x) + Math.abs(ny - y)) / 2)
    d += `L${x - Math.sign(x - px) * r} ${y - Math.sign(y - py) * r}Q${x} ${y} ${x + Math.sign(nx - x) * r} ${y + Math.sign(ny - y) * r}`
  }
  return `${d}L${points.at(-1)![0]} ${points.at(-1)![1]}`
}
