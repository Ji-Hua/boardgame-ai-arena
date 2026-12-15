import { useState } from 'react'
import type { Position } from '../api'
import { t } from '../lang'
import { isHorizontal, isPawn, moveName, moveTitle, place, SEAT } from './moves'

const CELL = 46, GAP = 8, STEP = CELL + GAP, EDGE = 22, SIZE = 9 * STEP - GAP + 2 * EDGE
const left = (x: number) => EDGE + x * STEP, top = (y: number) => EDGE + (8 - y) * STEP
const middle = (m: number) => { const [x, y] = place(m); return [left(x) + CELL / 2, top(y) + CELL / 2] as const }

function wallBox(m: number) {
  const [x, y] = place(m)
  return isHorizontal(m) ? { x: left(x), y: top(y) - GAP, width: 2 * CELL + GAP, height: GAP } : { x: left(x) + CELL, y: top(y + 1), width: GAP, height: 2 * CELL + GAP }
}

export type Cross = 'h' | 'v'

/** The move under a point of the board, in the board's own units: a square, or in a groove the wall whose middle is nearest.
 *  Where two grooves cross, `cross` chooses between the horizontal and the vertical wall. */
export function aim(px: number, py: number, cross: Cross): number | null {
  const u = px - EDGE, v = py - EDGE, end = 9 * STEP - GAP
  if (u < 0 || v < 0 || u > end || v > end) return null
  const column = Math.floor(u / STEP), row = Math.floor(v / STEP)  // row counted from the top
  const inVertical = u % STEP > CELL && column < 8, inHorizontal = v % STEP > CELL && row < 8
  if (!inVertical && !inHorizontal) return column * 9 + 8 - row
  const near = (w: number) => Math.max(0, Math.min(7, Math.round((w - CELL - GAP / 2) / STEP)))
  return inHorizontal && (!inVertical || cross === 'h') ? 81 + near(u) * 8 + 7 - row : 145 + column * 8 + 7 - near(v)
}

/** A board to play on: the moves in `legal` can be chosen. Where grooves cross, the other wall is taken if only that one is allowed. */
interface Playing { legal: number[]; cross: Cross; onPlay: (move: number) => void }

/** One position. Player 1 walks up, player 2 down; each goal row has the colour of the player it belongs to.
 *  walls: who placed each wall and with which move. last: the move that led here. hint: another move, drawn dashed. */
export function Board({ position, walls, last, from, hint, onMove, playing }: {
  position: Position; walls: Map<number, { player: 1 | 2; move: number }>; last: number | null; from: number | null; hint: number | null
  onMove?: (move: number) => void; playing?: Playing
}) {
  const mover = last === null ? null : 3 - position.turn
  const [pointed, setPointed] = useState<number | null>(null)
  const allowed = new Set(playing?.legal ?? [])
  const choose = (e: { currentTarget: SVGSVGElement; clientX: number; clientY: number }) => {
    if (!playing) return null
    const box = e.currentTarget.getBoundingClientRect(), scale = SIZE / box.width
    const x = (e.clientX - box.left) * scale, y = (e.clientY - box.top) * scale
    const m = aim(x, y, playing.cross), other = aim(x, y, playing.cross === 'h' ? 'v' : 'h')
    return m !== null && !allowed.has(m) && other !== null && allowed.has(other) ? other : m
  }
  const ghost = pointed !== null && !isPawn(pointed) ? pointed : null
  return (
    <svg className={`board${playing?.legal.length ? ' playing' : ''}`} viewBox={`0 0 ${SIZE} ${SIZE}`} role="img"
      aria-label={t(`棋盘：先手位于 ${moveName(position.pawns[0])}，后手位于 ${moveName(position.pawns[1])}，墙 ${position.walls.length} 块`, `Board: first player on ${moveName(position.pawns[0])}, second player on ${moveName(position.pawns[1])}, ${position.walls.length} walls`)}
      onPointerMove={playing ? e => setPointed(choose(e)) : undefined} onPointerLeave={playing ? () => setPointed(null) : undefined}
      onClick={playing ? e => { const m = choose(e); if (m !== null && allowed.has(m)) { setPointed(null); playing.onPlay(m) } } : undefined}>
      {Array.from({ length: 81 }, (_, m) => { const [x, y] = place(m); return <rect key={m} className={`square${y === 8 ? ' p1' : y === 0 ? ' p2' : ''}`} x={left(x)} y={top(y)} width={CELL} height={CELL} rx="3" /> })}
      {Array.from({ length: 9 }, (_, i) => <g key={i}><text x={left(i) + CELL / 2} y={SIZE - 6} textAnchor="middle">{String.fromCharCode(97 + i)}</text><text x="10" y={top(i) + CELL / 2 + 4} textAnchor="middle">{i + 1}</text></g>)}
      {position.walls.map(m => { const w = walls.get(m); return <rect key={m} className={`wall${w ? ` p${w.player}` : ''}${m === last ? ' last' : ''}`} {...wallBox(m)} rx="2" onClick={onMove ? () => w && onMove(w.move) : undefined}><title>{w ? `${moveTitle(m)} · ${SEAT[w.player - 1]} · ${t(`第 ${w.move} 手`, `move ${w.move}`)}` : moveTitle(m)}</title></rect> })}
      {last !== null && from !== null && isPawn(last) && <g className={`step p${mover}`}><line x1={middle(from)[0]} y1={middle(from)[1]} x2={middle(last)[0]} y2={middle(last)[1]} /><circle cx={middle(from)[0]} cy={middle(from)[1]} r="7" /></g>}
      {position.pawns.map((m, i) => { const [x, y] = middle(m); return <g key={i} className={`pawn p${i + 1}${m === last && mover === i + 1 ? ' last' : ''}`}><circle cx={x} cy={y} r="16" /><text x={x} y={y + 5} textAnchor="middle">{i + 1}</text></g> })}
      {hint !== null && (isPawn(hint) ? <circle className="hint" cx={middle(hint)[0]} cy={middle(hint)[1]} r="18"><title>{moveTitle(hint)}</title></circle> : <rect className="hint" {...wallBox(hint)} rx="2"><title>{moveTitle(hint)}</title></rect>)}
      {playing?.legal.filter(isPawn).map(m => <circle key={m} className={`target p${position.turn}${m === pointed ? ' on' : ''}`} cx={middle(m)[0]} cy={middle(m)[1]} r={m === pointed ? 11 : 7}
        role="button" tabIndex={0} aria-label={moveTitle(m)} onKeyDown={e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); playing.onPlay(m) } }} />)}
      {ghost !== null && <rect className={`ghost ${allowed.has(ghost) ? `p${position.turn}` : 'bad'}`} {...wallBox(ghost)} rx="2"><title>{allowed.has(ghost) ? moveTitle(ghost) : t(`${moveTitle(ghost)}：不合规则`, `${moveTitle(ghost)}: not allowed by the rules`)}</title></rect>}
    </svg>
  )
}
