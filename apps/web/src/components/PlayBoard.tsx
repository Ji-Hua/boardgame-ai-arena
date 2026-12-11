/**
 * Interactive Quoridor board for live play.
 *
 * Engine coordinates: x = column 0-8 (left to right), y = row 0-8 (bottom to top). Wall head (x, y):
 * a horizontal wall lies between rows y and y+1 over columns x and x+1; a vertical wall lies between
 * columns x and x+1 over rows y and y+1. `flipped` turns the board 180 degrees so P2 sits at the bottom.
 * Only actions in `legal` (from the engine via the gameplay service) can be played; the board never
 * decides legality itself.
 */
import React, {useMemo, useState} from 'react'
import type {Position} from '../lab'

type Wire = {player?: number; type: string; target: number[]}
type Orientation = 'horizontal' | 'vertical'

const CELL = 48, GAP = 10, STEP = CELL + GAP, PAD = 24
export const PLAY_BOARD_SIZE = 9 * STEP - GAP + 2 * PAD

const left = (x: number) => PAD + x * STEP
const top = (y: number) => PAD + (8 - y) * STEP
const key = (a: Wire) => `${a.type}:${a.target[0]}:${a.target[1]}`

export interface PlayBoardProps {
  position: Position
  /** Actions that led to `position`: wall owners and the last-move marker. */
  actions?: Wire[]
  /** Legal actions of the player to move; empty or absent makes the board read only. */
  legal?: Wire[]
  onAction?: (action: Wire) => void
  /** Orientation chosen where a horizontal and a vertical groove cross. */
  orientation?: Orientation
  flipped?: boolean
  size?: number
}

export function PlayBoard({position, actions = [], legal = [], onAction, orientation = 'horizontal', flipped = false, size}: PlayBoardProps) {
  const [hover, setHover] = useState<Wire | null>(null)
  const [hoverCell, setHoverCell] = useState<string | null>(null)
  const interactive = !!onAction && legal.length > 0
  const legalKeys = useMemo(() => new Set(legal.map(key)), [legal])
  const pawnTargets = legal.filter(a => a.type === 'pawn')
  const owners = useMemo(() => {
    const o: Record<string, number> = {}
    for (const a of actions) if ((a.type === 'horizontal' || a.type === 'vertical') && a.player) o[key(a)] = a.player
    return o
  }, [actions])
  const last = actions.length ? actions[actions.length - 1] : null
  // Display coordinates: a 180-degree turn maps squares x -> 8-x, y -> 8-y and wall heads x -> 7-x, y -> 7-y.
  const sq = (x: number, y: number): [number, number] => flipped ? [8 - x, 8 - y] : [x, y]
  const head = (x: number, y: number): [number, number] => flipped ? [7 - x, 7 - y] : [x, y]

  function wallAt(px: number, py: number): Wire | null {
    const u = px - PAD, v = py - PAD
    if (u < 0 || v < 0 || u > 9 * STEP - GAP || v > 9 * STEP - GAP) return null
    const inV = u % STEP > CELL && Math.floor(u / STEP) < 8
    const inH = v % STEP > CELL && Math.floor(v / STEP) < 8
    if (!inV && !inH) return null
    const kind: Orientation = inH && inV ? orientation : inH ? 'horizontal' : 'vertical'
    const clamp = (n: number) => Math.max(0, Math.min(7, n))
    // Display head: the wall whose centre (the crossing it spans) is nearest the pointer.
    const dx = clamp(Math.round((u - CELL - GAP / 2) / STEP))
    const dyFromTop = clamp(Math.round((v - CELL - GAP / 2) / STEP))
    const [x, y] = head(dx, 7 - dyFromTop)
    return {type: kind, target: [x, y]}
  }

  function wallFrom(e: React.MouseEvent<SVGSVGElement>) {
    const box = e.currentTarget.getBoundingClientRect()
    const scale = PLAY_BOARD_SIZE / box.width
    return wallAt((e.clientX - box.left) * scale, (e.clientY - box.top) * scale)
  }

  function pointer(e: React.MouseEvent<SVGSVGElement>) {
    if (interactive) setHover(wallFrom(e))
  }

  // The wall under the click itself (also works on touch screens, which have no hover).
  function click(e: React.MouseEvent<SVGSVGElement>) {
    if (!interactive) return
    const wall = wallFrom(e)
    if (wall && legalKeys.has(key(wall))) {
      onAction?.({...wall, player: position.turn})
      setHover(null)
    }
  }

  function wallRect(a: Wire) {
    const [x, y] = head(a.target[0], a.target[1])
    return a.type === 'horizontal'
      ? {x: left(x) + 2, y: top(y) - GAP + 1, width: 2 * CELL + GAP - 4, height: GAP - 2}
      : {x: left(x) + CELL + 1, y: top(y + 1) + 2, width: GAP - 2, height: 2 * CELL + GAP - 4}
  }

  const walls = position.walls.map(w => ({type: w.orientation, target: [w.x, w.y]} as Wire))
  const lastKey = last ? key(last) : ''
  const ghostLegal = hover ? legalKeys.has(key(hover)) : false
  const goalTint = (y: number) => y === 8 ? 'var(--pb-goal-p1)' : y === 0 ? 'var(--pb-goal-p2)' : 'var(--pb-cell)'

  return (
    <svg className={'pb-board' + (interactive ? ' pb-interactive' : '')} viewBox={`0 0 ${PLAY_BOARD_SIZE} ${PLAY_BOARD_SIZE}`}
      width={size} height={size} role="img" aria-label="Quoridor 棋盘"
      onMouseMove={pointer} onMouseLeave={() => setHover(null)} onClick={click}>
      <defs>
        {[1, 2].map(p => <radialGradient key={p} id={`pb-pawn-${p}`} cx="35%" cy="30%" r="75%">
          <stop offset="0%" stopColor={`var(--pb-p${p}-light)`}/><stop offset="100%" stopColor={`var(--pb-p${p})`}/>
        </radialGradient>)}
        <filter id="pb-shadow" x="-30%" y="-30%" width="160%" height="160%"><feDropShadow dx="0" dy="2" stdDeviation="2" floodOpacity=".35"/></filter>
      </defs>
      <rect className="pb-frame" x={0} y={0} width={PLAY_BOARD_SIZE} height={PLAY_BOARD_SIZE} rx={14}/>
      {Array.from({length: 81}, (_, i) => {
        const x = i % 9, y = Math.floor(i / 9), [dx, dy] = sq(x, y)
        const target = pawnTargets.find(a => a.target[0] === x && a.target[1] === y)
        const id = `${x}:${y}`
        return <g key={id}>
          <rect className={'pb-cell' + (target ? ' pb-target' : '')} x={left(dx)} y={top(dy)} width={CELL} height={CELL} rx={7}
            fill={goalTint(y)} role={target ? 'button' : undefined} tabIndex={target ? 0 : undefined}
            aria-label={target ? `移动到 ${'abcdefghi'[x]}${y + 1}` : undefined}
            onMouseEnter={() => setHoverCell(id)} onMouseLeave={() => setHoverCell(c => c === id ? null : c)}
            onClick={e => { if (target && interactive) { e.stopPropagation(); onAction?.({...target, player: position.turn}) } }}
            onKeyDown={e => { if (target && interactive && (e.key === 'Enter' || e.key === ' ')) { e.preventDefault(); onAction?.({...target, player: position.turn}) } }}/>
          {target && interactive && <circle className={'pb-dot' + (hoverCell === id ? ' pb-dot-hover' : '')} cx={left(dx) + CELL / 2} cy={top(dy) + CELL / 2} r={hoverCell === id ? 10 : 7} pointerEvents="none"/>}
        </g>
      })}
      {last?.type === 'pawn' && (() => { const [dx, dy] = sq(last.target[0], last.target[1]); return <rect className="pb-last-cell" x={left(dx) - 2} y={top(dy) - 2} width={CELL + 4} height={CELL + 4} rx={9} pointerEvents="none"/> })()}
      {walls.map(w => {
        const owner = owners[key(w)]
        return <rect key={key(w)} data-wall={key(w)} data-owner={owner ?? 'unknown'} className={'pb-wall' + (owner ? ' pb-wall-p' + owner : '') + (key(w) === lastKey ? ' pb-wall-last' : '')} rx={3} {...wallRect(w)} filter="url(#pb-shadow)" pointerEvents="none"/>
      })}
      {hover && interactive && <rect className={'pb-ghost' + (ghostLegal ? ' pb-ghost-p' + position.turn : ' pb-ghost-bad')} rx={3} {...wallRect(hover)} pointerEvents="none"/>}
      {position.pawns.map(([x, y], i) => {
        const [dx, dy] = sq(x, y), cx = left(dx) + CELL / 2, cy = top(dy) + CELL / 2
        return <g key={i} pointerEvents="none" className={'pb-pawn' + (position.turn === i + 1 ? ' pb-pawn-turn' : '')}>
          {position.turn === i + 1 && <circle className="pb-pawn-halo" cx={cx} cy={cy} r={CELL * .44}/>}
          <circle cx={cx} cy={cy} r={CELL * .34} fill={`url(#pb-pawn-${i + 1})`} filter="url(#pb-shadow)" stroke="#ffffffcc" strokeWidth={2}/>
          <text x={cx} y={cy + 5} textAnchor="middle" className="pb-pawn-label">{i + 1}</text>
        </g>
      })}
      {Array.from({length: 9}, (_, i) => {
        const [dx] = sq(i, 0), [, dy] = sq(0, i)
        return <React.Fragment key={i}>
          <text className="pb-coord" x={left(dx) + CELL / 2} y={PLAY_BOARD_SIZE - 7} textAnchor="middle">{'abcdefghi'[i]}</text>
          <text className="pb-coord" x={11} y={top(dy) + CELL / 2 + 4} textAnchor="middle">{i + 1}</text>
        </React.Fragment>
      })}
    </svg>
  )
}
