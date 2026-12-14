import type { Position } from '../api'
import { isHorizontal, isPawn, moveTitle, place, SEAT } from './moves'

const CELL = 46, GAP = 8, STEP = CELL + GAP, EDGE = 22, SIZE = 9 * STEP - GAP + 2 * EDGE
const left = (x: number) => EDGE + x * STEP, top = (y: number) => EDGE + (8 - y) * STEP
const middle = (m: number) => { const [x, y] = place(m); return [left(x) + CELL / 2, top(y) + CELL / 2] as const }

function wallBox(m: number) {
  const [x, y] = place(m)
  return isHorizontal(m) ? { x: left(x), y: top(y) - GAP, width: 2 * CELL + GAP, height: GAP } : { x: left(x) + CELL, y: top(y + 1), width: GAP, height: 2 * CELL + GAP }
}

/** One position. Player 1 walks up, player 2 down; each goal row has the colour of the player it belongs to.
 *  walls: who placed each wall and with which move. last: the move that led here. hint: another move, drawn dashed. */
export function Board({ position, walls, last, from, hint, onMove }: {
  position: Position; walls: Map<number, { player: 1 | 2; move: number }>; last: number | null; from: number | null; hint: number | null; onMove: (move: number) => void
}) {
  const mover = last === null ? null : 3 - position.turn
  return (
    <svg className="board" viewBox={`0 0 ${SIZE} ${SIZE}`} role="img" aria-label={`棋盘：先手位于 ${moveTitle(position.pawns[0]).slice(6)}，后手位于 ${moveTitle(position.pawns[1]).slice(6)}，墙 ${position.walls.length} 块`}>
      {Array.from({ length: 81 }, (_, m) => { const [x, y] = place(m); return <rect key={m} className={`square${y === 8 ? ' p1' : y === 0 ? ' p2' : ''}`} x={left(x)} y={top(y)} width={CELL} height={CELL} rx="3" /> })}
      {Array.from({ length: 9 }, (_, i) => <g key={i}><text x={left(i) + CELL / 2} y={SIZE - 6} textAnchor="middle">{String.fromCharCode(97 + i)}</text><text x="10" y={top(i) + CELL / 2 + 4} textAnchor="middle">{i + 1}</text></g>)}
      {position.walls.map(m => { const w = walls.get(m); return <rect key={m} className={`wall${w ? ` p${w.player}` : ''}${m === last ? ' last' : ''}`} {...wallBox(m)} rx="2" onClick={() => w && onMove(w.move)}><title>{w ? `${moveTitle(m)} · ${SEAT[w.player - 1]} · 第 ${w.move} 手` : moveTitle(m)}</title></rect> })}
      {last !== null && from !== null && isPawn(last) && <g className={`step p${mover}`}><line x1={middle(from)[0]} y1={middle(from)[1]} x2={middle(last)[0]} y2={middle(last)[1]} /><circle cx={middle(from)[0]} cy={middle(from)[1]} r="7" /></g>}
      {position.pawns.map((m, i) => { const [x, y] = middle(m); return <g key={i} className={`pawn p${i + 1}${m === last && mover === i + 1 ? ' last' : ''}`}><circle cx={x} cy={y} r="16" /><text x={x} y={y + 5} textAnchor="middle">{i + 1}</text></g> })}
      {hint !== null && (isPawn(hint) ? <circle className="hint" cx={middle(hint)[0]} cy={middle(hint)[1]} r="18"><title>{moveTitle(hint)}</title></circle> : <rect className="hint" {...wallBox(hint)} rx="2"><title>{moveTitle(hint)}</title></rect>)}
    </svg>
  )
}
