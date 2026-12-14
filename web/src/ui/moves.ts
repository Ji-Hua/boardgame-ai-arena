/** Moves are numbers: 0-80 the pawn to column * 9 + row, 81-144 a horizontal and 145-208 a vertical wall at column * 8 + row. */
export const isPawn = (m: number) => m < 81
export const isHorizontal = (m: number) => m >= 81 && m < 145
/** [column, row] from the lower left corner, both from 0; for a wall its lower left square. */
export const place = (m: number): [number, number] => (isPawn(m) ? [Math.floor(m / 9), m % 9] : [Math.floor(((m - 81) % 64) / 8), (m - 81) % 8])
export const moveName = (m: number) => { const [x, y] = place(m); return `${String.fromCharCode(97 + x)}${y + 1}${isPawn(m) ? '' : isHorizontal(m) ? 'h' : 'v'}` }
export const moveTitle = (m: number) => (isPawn(m) ? `棋子移动至 ${moveName(m)}` : `${isHorizontal(m) ? '横墙' : '竖墙'} ${moveName(m)}`)

export const SEAT = ['先手', '后手'] as const
export const ENDING: Record<string, string> = { goal: '到达终点行', deterministic_cycle: '局面循环，判和', move_limit: '达到手数上限', ply_limit: '达到手数上限', stopped: '未完成' }
/** The winner in words. */
export const resultOf = (g: { winner: number }) => (g.winner ? `${SEAT[g.winner - 1]}胜` : '和棋')
