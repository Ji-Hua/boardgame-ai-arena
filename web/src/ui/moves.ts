import { t } from '../lang'

/** Moves are numbers: 0-80 the pawn to column * 9 + row, 81-144 a horizontal and 145-208 a vertical wall at column * 8 + row. */
export const isPawn = (m: number) => m < 81
export const isHorizontal = (m: number) => m >= 81 && m < 145
/** [column, row] from the lower left corner, both from 0; for a wall its lower left square. */
export const place = (m: number): [number, number] => (isPawn(m) ? [Math.floor(m / 9), m % 9] : [Math.floor(((m - 81) % 64) / 8), (m - 81) % 8])
export const moveName = (m: number) => { const [x, y] = place(m); return `${String.fromCharCode(97 + x)}${y + 1}${isPawn(m) ? '' : isHorizontal(m) ? 'h' : 'v'}` }
/** A move as people write it (e4, e4h, e4v) -> its number, or null. */
export function moveFrom(text: string): number | null {
  const found = /^([a-i])([1-9])([hv]?)$/.exec(text.trim().toLowerCase())
  if (!found) return null
  const x = found[1].charCodeAt(0) - 97, y = Number(found[2]) - 1
  if (!found[3]) return x * 9 + y
  return x < 8 && y < 8 ? (found[3] === 'h' ? 81 : 145) + x * 8 + y : null
}
export const moveTitle = (m: number) => (isPawn(m) ? t(`棋子移动至 ${moveName(m)}`, `Pawn to ${moveName(m)}`) : `${isHorizontal(m) ? t('横墙', 'Horizontal wall') : t('竖墙', 'Vertical wall')} ${moveName(m)}`)

export const SEAT = t<readonly [string, string]>(['先手', '后手'], ['First player', 'Second player'])
export const ENDING: Record<string, string> = t(
  { goal: '到达终点行', deterministic_cycle: '局面循环，判和', move_limit: '达到手数上限', ply_limit: '达到手数上限', resigned: '认输', stopped: '未完成' },
  { goal: 'reached the goal row', deterministic_cycle: 'position repeated, draw', move_limit: 'move limit reached', ply_limit: 'move limit reached', resigned: 'resigned', stopped: 'unfinished' })
/** The winner in words. */
export const resultOf = (g: { winner: number }) => (g.winner ? t(`${SEAT[g.winner - 1]}胜`, `${SEAT[g.winner - 1]} wins`) : t('和棋', 'Draw'))
