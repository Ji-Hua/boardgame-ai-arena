import { useEffect, useMemo, useState } from 'react'
import { Link, useLoaderData, type LoaderFunctionArgs } from 'react-router-dom'
import { get, post, type Match, type Position } from '../api'
import { percent } from '../text'
import { Board, type Cross } from '../ui/Board'
import { ENDING, isPawn, moveFrom, moveName, SEAT } from '../ui/moves'
import { modelPath, Page } from '../ui/parts'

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
      setProblem(error instanceof Error ? error.message : '原因未知')
      setMatch(await get<Match>(`play/${match.id}`).catch(() => match))
    } finally { setBusy(null); setShown(null) }
  }
  const play = (move: number) => act('moves', '对手思考中…', { ply: match.moves.length, move }, move)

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
  const names = match.seat === 1 ? ['你', match.opponent.name] : [match.opponent.name, '你']
  const typedMove = moveFrom(typed)

  const status = over
    ? match.ending === 'resigned' ? (match.winner === match.seat ? '对手认输，你赢了' : '你认输了') : `${match.winner === match.seat ? '你赢了' : match.winner ? '对手获胜' : '和棋'} · ${ENDING[match.ending!] ?? match.ending}`
    : busy ?? (stuck ? '对手未能应答' : '轮到你走')

  return (
    <Page title={`对战 ${match.opponent.name}`}>
      <p className="versus"><i className="p1" />{SEAT[0]} {names[0]}<i className="p2" />{SEAT[1]} {names[1]}
        {match.opponent.model && <small> · <Link to={modelPath(match.opponent.model)}>对手模型详情</Link></small>}</p>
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
            {problem && <p className="error">操作未完成：{problem}</p>}
            {match.value !== null && !over && <p>对手自评胜率 <b className="figure">{percent(match.value)}%</b><small>（对手走完上一步后，自己的价值估计）</small></p>}
            {mine && <>
              <p className="muted">点击圆点移动棋子；在格线上点击放墙，悬停可预览。两条格线交叉处放 <button className="pick" aria-pressed onClick={() => setCross(c => (c === 'h' ? 'v' : 'h'))}>{cross === 'h' ? '横墙' : '竖墙'}</button>（R 键切换）。</p>
              <form className="bar" onSubmit={e => { e.preventDefault(); if (typedMove !== null && match.legal.includes(typedMove)) { setTyped(''); void play(typedMove) } }}>
                <label>输入着法 <input value={typed} onChange={e => setTyped(e.target.value)} placeholder="e2、d4h、c5v" size={10} /></label>
                <button disabled={typedMove === null || !match.legal.includes(typedMove)}>走</button>
                {typed && (typedMove === null ? <small>格式：列 a–i + 行 1–9，墙加 h 或 v</small> : !match.legal.includes(typedMove) && <small className="error">不合规则</small>)}
              </form>
            </>}
            <div className="bar">
              {stuck && <button className="go" onClick={() => void act('answer', '对手思考中…')}>让对手重新应答</button>}
              {!over && <button disabled={!!busy || !own} onClick={() => void act('takeback', '悔棋中…')}>悔棋</button>}
              {!over && <button disabled={!!busy} onClick={() => { if (confirm('确定认输？')) void act('resign', '认输中…') }}>认输</button>}
              {over && match.ending !== 'resigned' && <button disabled={!!busy || !own} onClick={() => void act('takeback', '悔棋中…')}>悔一步继续</button>}
              {over && <Link className="go" to={`/games/play-${match.id}`}>复盘这局</Link>}
              <Link to={`/play?opponent=${match.opponent.id}&seat=${match.seat}`}>新对局</Link>
            </div>
            {match.takebacks > 0 && <p className="muted">本局已悔棋 {match.takebacks} 次。</p>}
          </section>
          <section className="panel">
            <h2>着法 <small>{moves.length} 手</small></h2>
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
      {winner === seat && <span className="won">胜</span>}
      <span className="stock" aria-hidden>{Array.from({ length: 10 }, (_, k) => <i key={k} className={k < position.stock[i] ? 'left' : ''} />)}</span>
      <span className="figure">墙 {position.stock[i]} · 距终点 {path ?? '…'} 步</span>
    </div>
  )
}
