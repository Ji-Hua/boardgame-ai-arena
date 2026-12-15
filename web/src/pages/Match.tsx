import { useEffect, useMemo, useState } from 'react'
import { Link, useLoaderData, type LoaderFunctionArgs } from 'react-router-dom'
import { get, post, type Match, type Position } from '../api'
import { percent } from '../text'
import { Board, type Cross } from '../ui/Board'
import { ENDING, isPawn, moveFrom, moveName, SEAT } from '../ui/moves'
import { modelPath, Page } from '../ui/parts'
import { t } from '../lang'

export const loader = ({ params, request: { signal } }: LoaderFunctionArgs) => get<Match>(`play/${params.id}`, signal)

/** The position after the person's move, shown while the opponent thinks. Path lengths come from the engine only, so they are left out. */
function after(p: Position, move: number): Position {
  const i = p.turn - 1, pawns = [...p.pawns], stock = [...p.stock]
  if (isPawn(move)) pawns[i] = move
  else stock[i] -= 1
  return { turn: p.turn === 1 ? 2 : 1, pawns, walls: isPawn(move) ? p.walls : [...p.walls, move], stock, paths: [null, null] }
}

export function Component() {
  const loaded = useLoaderData() as Match
  const [match, setMatch] = useState(loaded), [shown, setShown] = useState<{ position: Position; move: number } | null>(null)
  const [busy, setBusy] = useState<string | null>(null), [problem, setProblem] = useState<string | null>(null), [cross, setCross] = useState<Cross>('h'), [typed, setTyped] = useState('')
  useEffect(() => { setMatch(loaded); setShown(null) }, [loaded])

  async function act(path: string, doing: string, body?: unknown, move?: number) {
    setBusy(doing); setProblem(null)
    if (move !== undefined) setShown({ position: after(match.position, move), move })
    try { setMatch(await post<Match>(`play/${match.id}/${path}`, body)) } catch (error) {
      setProblem(error instanceof Error ? error.message : t('原因未知', 'unknown cause'))
      setMatch(await get<Match>(`play/${match.id}`).catch(() => match))
    } finally { setBusy(null); setShown(null) }
  }
  const play = (move: number) => act('moves', t('对手思考中…', 'The opponent is thinking…'), { ply: match.moves.length, move }, move)

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.target as HTMLElement).closest?.('input, select, textarea') || e.ctrlKey || e.metaKey || e.altKey) return
      if (e.key === 'r' || e.key === 'R') setCross(c => (c === 'h' ? 'v' : 'h'))
    }
    addEventListener('keydown', onKey)
    return () => removeEventListener('keydown', onKey)
  }, [])

  const moves = shown ? [...match.moves, shown.move] : match.moves, position = shown?.position ?? match.position
  const walls = useMemo(() => new Map(moves.flatMap((m, i) => (m >= 81 ? [[m, { player: (i % 2 + 1) as 1 | 2, move: i + 1 }] as const] : []))), [moves])
  const last = moves.length ? moves[moves.length - 1] : null, before = shown ? match.position : match.before
  const over = match.ending !== null, mine = !over && !busy && match.position.turn === match.seat
  const stuck = !over && !busy && match.position.turn !== match.seat  // the opponent's answer failed
  const own = moves.some((_, i) => i % 2 + 1 === match.seat)
  const you = t('你', 'You'), names = match.seat === 1 ? [you, match.opponent.name] : [match.opponent.name, you]
  const typedMove = moveFrom(typed)

  const status = over
    ? match.ending === 'resigned' ? (match.winner === match.seat ? t('对手认输，你赢了', 'The opponent resigned, you won') : t('你认输了', 'You resigned')) : `${match.winner === match.seat ? t('你赢了', 'You won') : match.winner ? t('对手获胜', 'The opponent won') : t('和棋', 'Draw')} · ${ENDING[match.ending!] ?? match.ending}`
    : busy ?? (stuck ? t('对手未能应答', 'The opponent did not answer') : t('轮到你走', 'Your move'))

  return (
    <Page title={t(`对战 ${match.opponent.name}`, `Playing ${match.opponent.name}`)}>
      <p className="versus"><i className="p1" />{SEAT[0]} {names[0]}<i className="p2" />{SEAT[1]} {names[1]}
        {match.opponent.model && <small> · <Link to={modelPath(match.opponent.model)}>{t('对手模型详情', 'About the opponent’s model')}</Link></small>}</p>
      <div className="review">
        <div className="table">
          <Side position={position} seat={2} name={names[1]} winner={over ? match.winner : 0} />
          <Board position={position} walls={walls} last={last} from={last !== null && before ? before.pawns[before.turn - 1] : null} hint={null}
            playing={mine ? { legal: match.legal, cross, onPlay: play } : undefined} />
          <Side position={position} seat={1} name={names[0]} winner={over ? match.winner : 0} />
        </div>
        <div className="analysis">
          <section className="panel play-panel">
            <h2 className={over ? (match.winner === match.seat ? 'good' : 'error') : undefined} aria-live="polite">{status}</h2>
            {problem && <p className="error">{t(`操作未完成：${problem}`, `Not done: ${problem}`)}</p>}
            {match.value !== null && !over && <p>{t('对手自评胜率', 'The opponent’s own chance to win')} <b className="figure">{percent(match.value)}%</b><small>{t('（对手走完上一步后，自己的价值估计）', ' (its value estimate after its last move)')}</small></p>}
            {mine && <>
              <p className="muted">{t('点击圆点移动棋子；在格线上点击放墙，悬停可预览。两条格线交叉处放 ', 'Click a dot to move the pawn; click a groove to place a wall, hover to preview. Where two grooves cross, place a ')}<button className="pick" aria-pressed onClick={() => setCross(c => (c === 'h' ? 'v' : 'h'))}>{cross === 'h' ? t('横墙', 'horizontal wall') : t('竖墙', 'vertical wall')}</button>{t('（R 键切换）。', ' (R switches).')}</p>
              <form className="bar" onSubmit={e => { e.preventDefault(); if (typedMove !== null && match.legal.includes(typedMove)) { setTyped(''); void play(typedMove) } }}>
                <label>{t('输入着法', 'Type a move')} <input value={typed} onChange={e => setTyped(e.target.value)} placeholder={t('e2、d4h、c5v', 'e2, d4h, c5v')} size={10} /></label>
                <button disabled={typedMove === null || !match.legal.includes(typedMove)}>{t('走', 'Play')}</button>
                {typed && (typedMove === null ? <small>{t('格式：列 a–i + 行 1–9，墙加 h 或 v', 'Format: column a–i + row 1–9, add h or v for a wall')}</small> : !match.legal.includes(typedMove) && <small className="error">{t('不合规则', 'Not allowed by the rules')}</small>)}
              </form>
            </>}
            <div className="bar">
              {stuck && <button className="go" onClick={() => void act('answer', t('对手思考中…', 'The opponent is thinking…'))}>{t('让对手重新应答', 'Ask the opponent again')}</button>}
              {!over && <button disabled={!!busy || !own} onClick={() => void act('takeback', t('悔棋中…', 'Taking back…'))}>{t('悔棋', 'Take back')}</button>}
              {!over && <button disabled={!!busy} onClick={() => { if (confirm(t('确定认输？', 'Resign this game?'))) void act('resign', t('认输中…', 'Resigning…')) }}>{t('认输', 'Resign')}</button>}
              {over && match.ending !== 'resigned' && <button disabled={!!busy || !own} onClick={() => void act('takeback', t('悔棋中…', 'Taking back…'))}>{t('悔一步继续', 'Take back and continue')}</button>}
              {over && <Link className="go" to={`/games/play-${match.id}`}>{t('复盘这局', 'Review this game')}</Link>}
              <Link to={`/play?opponent=${match.opponent.id}&seat=${match.seat}`}>{t('新对局', 'New game')}</Link>
            </div>
            {match.takebacks > 0 && <p className="muted">{t(`本局已悔棋 ${match.takebacks} 次。`, `Moves taken back in this game: ${match.takebacks}.`)}</p>}
          </section>
          <section className="panel">
            <h2>{t('着法', 'Moves')} <small>{t(`${moves.length} 手`, `${moves.length} moves`)}</small></h2>
            <ol className="moves plain">{moves.map((m, i) => <li key={i} className={`p${i % 2 + 1}`}><small>{i + 1}</small>{moveName(m)}</li>)}</ol>
          </section>
        </div>
      </div>
    </Page>
  )
}

function Side({ position, seat, name, winner }: { position: Position; seat: 1 | 2; name: string; winner: number }) {
  const i = seat - 1, path = position.paths[i]
  return (
    <div className={`side p${seat}${!winner && position.turn === seat ? ' turn' : ''}`}><i /><b>{SEAT[i]} · {name}</b>
      {winner === seat && <span className="won">{t('胜', 'won')}</span>}
      <span className="stock" aria-hidden>{Array.from({ length: 10 }, (_, k) => <i key={k} className={k < position.stock[i] ? 'left' : ''} />)}</span>
      <span className="figure">{t(`墙 ${position.stock[i]} · 距终点 ${path ?? '…'} 步`, `walls ${position.stock[i]} · ${path ?? '…'} steps to goal`)}</span>
    </div>
  )
}
