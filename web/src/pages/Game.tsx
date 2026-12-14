import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import { Link, useLoaderData, useSearchParams, type LoaderFunctionArgs } from 'react-router-dom'
import { get, type Candidate, type GameDetail, type GamePlayer, type Review, type Thoughts } from '../api'
import { count, percent, time } from '../text'
import { Board } from '../ui/Board'
import { ENDING, moveName, moveTitle, resultOf, SEAT } from '../ui/moves'
import { modelPath, Page } from '../ui/parts'
import { Track, type Mark } from '../ui/Track'

export const loader = ({ params, request: { signal } }: LoaderFunctionArgs) => get<GameDetail>(`games/${params.id}`, signal)
/** Which move is shown is part of the address, but needs no new data. */
export const shouldRevalidate = ({ currentParams, nextParams }: { currentParams: { id?: string }; nextParams: { id?: string } }) => currentParams.id !== nextParams.id

/** The judge's opinion: first its quick look, then the finished one. */
function useReview(id: string) {
  const [review, setReview] = useState<Review | null>(null), [failed, setFailed] = useState(false)
  useEffect(() => {
    const stop = new AbortController()
    setReview(null); setFailed(false)
    void (async () => {
      try {
        const quick = await get<Review>(`games/${id}/review?quick=true`, stop.signal)
        setReview(quick)
        if (!quick.complete) setReview(await get<Review>(`games/${id}/review`, stop.signal))
      } catch { if (!stop.signal.aborted) setFailed(true) }
    })()
    return () => stop.abort()
  }, [id])
  return { review, failed }
}

/** What another player thinks before move `ply` (from 0). Waits a moment, because people run through the moves with the arrow keys. */
function useThoughts(id: string, ply: number, player: number | null) {
  const [found, setFound] = useState<{ key: string; thoughts: Thoughts | null }>({ key: '', thoughts: null }), key = `${ply}/${player}`
  useEffect(() => {
    if (player === null || ply < 0) return
    const stop = new AbortController()
    const timer = setTimeout(() => get<Thoughts>(`games/${id}/thoughts/${ply}?player=${player}`, stop.signal)
      .then(thoughts => setFound({ key, thoughts }), () => { if (!stop.signal.aborted) setFound({ key, thoughts: null }) }), 200)
    return () => { clearTimeout(timer); stop.abort() }
  }, [id, ply, player, key])
  return found.key === key ? found.thoughts : undefined
}

const PlayerName = ({ player }: { player: GamePlayer }) => player.model ? <Link to={modelPath(player.model)}>{player.name}</Link> : <>{player.name}</>
const points = (x: number) => `${percent(x)} 个百分点`

export function Component() {
  const game = useLoaderData() as GameDetail, { review, failed } = useReview(game.id)
  const [params, setParams] = useSearchParams(), end = game.moves.length
  const asked = Number(params.get('move') ?? game.opening), at = Number.isInteger(asked) ? Math.min(end, Math.max(0, asked)) : game.opening  // how many moves have been played
  const go = (k: number) => setParams(p => { p.set('move', String(Math.min(end, Math.max(0, k)))); return p }, { replace: true, preventScrollReset: true })
  const [playing, setPlaying] = useState(false), [over, setOver] = useState<number | null>(null), [pointed, setPointed] = useState<number | null>(null)
  const now = useRef({ at, go, playing }); now.current = { at, go, playing }

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.ctrlKey || e.metaKey || e.altKey || (e.target as HTMLElement).closest?.('input, select, textarea')) return
      const { at, go } = now.current, to = { ArrowLeft: at - 1, ArrowRight: at + 1, Home: 0, End: end }[e.key]
      if (to !== undefined) { e.preventDefault(); setPlaying(false); go(to) }
      if (e.key === ' ' && !(e.target as HTMLElement).closest?.('button, a, summary')) { e.preventDefault(); setPlaying(p => !p) }
    }
    addEventListener('keydown', onKey)
    return () => removeEventListener('keydown', onKey)
  }, [end])
  useEffect(() => {
    if (!playing) return
    const timer = setInterval(() => { const { at, go } = now.current; if (at < end) go(at + 1); else setPlaying(false) }, 800)
    return () => clearInterval(timer)
  }, [playing, end])

  const walls = useMemo(() => new Map(game.moves.flatMap((m, i) => (m >= 81 ? [[m, { player: game.positions[i].turn, move: i + 1 }] as const] : []))), [game])
  const judged = useMemo(() => new Map((review?.positions ?? []).map(p => [p.ply, p])), [review])
  const chances = useMemo(() => game.positions.map((_, k) => judged.get(k)?.chance ?? null), [game, judged])
  const leads = useMemo(() => game.positions.map(p => (p.paths[0] === null || p.paths[1] === null ? null : p.paths[1]! - p.paths[0]!)), [game])
  const mistakes = useMemo(() => [...judged.values()].filter(p => (p.loss ?? 0) >= game.mistake), [judged, game])
  const marks: Mark[] = mistakes.map(p => ({ at: p.ply + 1, player: game.positions[p.ply].turn, heavy: p.loss! >= game.blunder }))
  const widest = Math.max(4, ...leads.map(v => Math.abs(v ?? 0))), position = game.positions[at], here = judged.get(at - 1), shown = over ?? at
  const hint = pointed ?? (here && here.rank !== 1 ? here.moves[0].move : null)
  const chart = { first: game.opening, last: end, at, over, onOver: setOver, onPick: go }
  const told = (k: number) => k === 0 ? '初始局面' : `第 ${k} 手 ${SEAT[game.positions[k - 1].turn - 1]} ${moveName(game.moves[k - 1])}`

  return (
    <Page title={`对局 ${game.id.startsWith('play-') ? game.id.slice(5, 13) : `#${game.id}`}`}>
      <p className="versus"><i className="p1" />{SEAT[0]} <PlayerName player={game.players[0]} /><i className="p2" />{SEAT[1]} <PlayerName player={game.players[1]} /></p>
      <p className="muted">{[resultOf(game), ENDING[game.ending] ?? game.ending, `${end} 手`, game.book && `开局 ${game.book}（前 ${game.opening} 手由开局集指定）`, !game.evaluation && time(game.played)].filter(Boolean).join(' · ')}
        {game.evaluation && <> · 评测 <Link to={`/games?evaluation=${encodeURIComponent(game.evaluation.id)}`}>{game.evaluation.name}</Link></>}</p>
      <div className="review wide">
        <div className="table">
          <Side game={game} seat={2} at={at} />
          <Board position={position} walls={walls} last={at ? game.moves[at - 1] : null} from={at ? game.positions[at - 1].pawns[game.positions[at - 1].turn - 1] : null} hint={at > game.opening ? hint : null} onMove={go} />
          <Side game={game} seat={1} at={at} />
          <div className="transport">
            <button onClick={() => go(0)} disabled={at === 0} aria-label="初始局面">⏮</button><button onClick={() => go(at - 1)} disabled={at === 0} aria-label="上一手">◀</button>
            <button onClick={() => { if (at === end) go(game.opening); setPlaying(p => !p) }} aria-label={playing ? '暂停' : '自动播放'}>{playing ? '❚❚' : '▶'}</button>
            <button onClick={() => go(at + 1)} disabled={at === end} aria-label="下一手">▶</button><button onClick={() => go(end)} disabled={at === end} aria-label="终局局面">⏭</button>
            <input type="range" min={0} max={end} value={at} onChange={e => go(Number(e.target.value))} aria-label="手数" /><span className="figure">{at} / {end}</span>
          </div>
          <p className="muted keys">键盘：←、→ 逐手，Home、End 跳转首尾，空格播放。{hint !== null && at > game.opening && <> 虚线：{pointed !== null ? '所指候选着法' : '评审首选着法'} {moveName(hint)}。</>}</p>
        </div>
        <div className="analysis">
          <div><section className="panel verdicts">
            <h2>对局诊断</h2>
            <Verdict game={game} review={review} failed={failed} at={at} onPick={go} />
            <Track title="先手胜率" note={review ? chances[shown] === null || chances[shown] === undefined ? `${told(shown)}（开局集，不作评估）` : `${told(shown)}：${percent(chances[shown]!)}%` : failed ? '评审不可用' : '评审计算中…'} values={chances} low={0} high={1} height={210} label={v => `${100 * v}%`} marks={marks} {...chart} />
            <Track title="最短路径差" note={`${told(shown)}：先手 ${game.positions[shown].paths[0]} 步，后手 ${game.positions[shown].paths[1]} 步`} values={leads} low={-widest} high={widest} height={110} label={v => (v > 0 ? `+${v}` : v < 0 ? `−${-v}` : '0')} {...chart} />
            <ul className="legend"><li className="p1"><i />先手占优</li><li className="p2"><i />后手占优</li><li>● 失误：胜率损失 ≥ {percent(game.mistake)} 个百分点</li><li>▲ 严重失误：≥ {percent(game.blunder)} 个百分点</li></ul>
          </section>
          {review && <Sides game={game} review={review} />}</div>
          <div><Decision game={game} at={at} judged={here} waiting={!review && !failed} onPoint={setPointed} />
          <Record game={game} review={review} at={at} onPick={go} /></div>
        </div>
      </div>
    </Page>
  )
}

function Side({ game, seat, at }: { game: GameDetail; seat: 1 | 2; at: number }) {
  const p = game.positions[at], i = seat - 1
  return (
    <div className={`side p${seat}${p.turn === seat && at < game.moves.length ? ' turn' : ''}`}>
      <i /><b title={game.players[i].name}>{SEAT[i]} · {game.players[i].name}</b>{game.winner === seat && <span className="won">胜</span>}
      <span className="figure" title="剩余墙数"><span className="stock" aria-hidden="true">{Array.from({ length: 10 }, (_, n) => <i key={n} className={n < p.stock[i] ? 'left' : ''} />)}</span>墙 {p.stock[i]}</span><span className="figure" title="至终点行的最短路径">路径 {p.paths[i]}</span>
    </div>
  )
}

/** Where the game was lost, and every mistake as a button that leads there. */
function Verdict({ game, review, failed, at, onPick }: { game: GameDetail; review: Review | null; failed: boolean; at: number; onPick: (k: number) => void }) {
  if (failed) return <p className="error">评审计算失败，请刷新重试。棋谱与最短路径不受影响。</p>
  if (!review) return <p className="muted" role="status">评审正在计算全部局面，约需 5–20 秒…</p>
  const d = review.defeat, loser = d && SEAT[d.player - 1], mistakes = review.positions.filter(p => (p.loss ?? 0) >= game.mistake), worst = d?.worst != null ? review.positions.find(p => p.ply === d.worst) : undefined
  const better = worst?.moves.find(c => c.move !== game.moves[worst.ply])
  return <>
    {!d ? <p>和棋。</p> : <>
      <p className="decisive">{worst && better ? <>负方（{loser}）最大失误：<button className="plain" onClick={() => onPick(worst.ply + 1)}>第 {worst.ply + 1} 手 {moveName(game.moves[worst.ply])}</button>，胜率损失 {points(worst.loss!)}；评审推荐 <b className="code">{moveName(better.move)}</b>（胜率 {percent(better.win!)}%）。</> : <>负方（{loser}）无单次失误达到 {percent(game.mistake)} 个百分点，胜率系逐步下降。</>}</p>
      <p className="muted">{d.behind === null ? `${loser}自首个评估局面起即处于劣势（胜率 ${percent(d.start)}%），其后未达到 50%。` : `自第 ${d.behind} 手起，${loser}胜率未再回到 50%。`}</p></>}
    {mistakes.length > 0 && <ul className="mistakes" aria-label="失误">{mistakes.map(p => <li key={p.ply}><button className={`p${game.positions[p.ply].turn}`} aria-current={p.ply + 1 === at ? 'true' : undefined} onClick={() => onPick(p.ply + 1)} title={`第 ${p.ply + 1} 手 · ${SEAT[game.positions[p.ply].turn - 1]} · ${moveTitle(game.moves[p.ply])} · 胜率损失 ${points(p.loss!)}`}>
      {p.ply + 1} <b className="code">{moveName(game.moves[p.ply])}</b> <i>{p.loss! >= game.blunder ? '▲' : '●'}</i> −{percent(p.loss!)}</button></li>)}</ul>}
    {!review.complete && <p className="muted" role="status">胜率突变处的深度复核进行中，结果可能调整。</p>}
  </>
}

function Sides({ game, review }: { game: GameDetail; review: Review }) {
  return (
    <section className="panel compare">
      <h2>双方表现</h2>
      <table className="sides"><thead><tr><th>棋手</th><th>平均胜率损失</th><th>失误</th><th>严重失误</th><th>与评审首选一致</th></tr></thead>
        <tbody>{review.sides.map((s, i) => <tr key={i}><td><i className={`p${i + 1}`} />{SEAT[i]}<small>{game.players[i].name}</small></td><td className="figure">{percent(s.loss)} <small>个百分点／手</small></td><td className="figure">{s.mistakes}</td><td className="figure">{s.blunders}</td><td className="figure">{percent(s.agreement)}% <small>共 {s.moves} 手</small></td></tr>)}</tbody></table>
      <p className="muted">评审：<Link to={modelPath(game.judge.model)}>{game.judge.name}</Link>，每个局面 PUCT {game.judge.simulations}，胜率突变处以 {count(game.judge.deep)} 次模拟复核。胜率损失：最佳替代着法与实际着法的胜率之差。评审并非最优解，棋手强于评审时，判定仅供参考。</p>
    </section>
  )
}

const KIND = { puct: ['访问占比', '胜率'], gumbel: ['改进策略', '胜率'], policy: ['策略概率', null], q: [null, '动作价值 Q'], steps: [null, '路径领先（步）'] } as const
type Kind = keyof typeof KIND

function Candidates({ kind, moves, played, onPoint }: { kind: Kind; moves: Candidate[]; played: number; onPoint: (m: number | null) => void }) {
  const [share, other] = KIND[kind], score = (c: Candidate) => kind === 'steps' ? c.score! >= 999 ? '必胜' : c.score! <= -999 ? '必败' : c.score! > 0 ? `+${c.score}` : String(c.score).replace('-', '−') : kind === 'q' ? c.score!.toFixed(3) : c.win === null ? '未访问' : `${percent(c.win)}%`
  return (
    <table className="candidates"><thead><tr><th>排序</th><th>着法</th>{share && <th>{share}</th>}{other && <th>{other}</th>}</tr></thead>
      <tbody>{moves.map(c => <tr key={c.move} className={c.move === played ? 'played' : ''} onMouseEnter={() => onPoint(c.move)} onMouseLeave={() => onPoint(null)}>
        <td className="figure">{c.rank}</td><td title={moveTitle(c.move)}><b className="code">{moveName(c.move)}</b>{c.move === played && <span className="tag">实际着法</span>}</td>
        {share && <td><span className="share-bar"><i style={{ width: `${100 * (c.share ?? 0)}%` }} /></span><span className="figure">{percent(c.share ?? 0)}%</span></td>}{other && <td className="figure">{score(c)}</td>}</tr>)}</tbody></table>
  )
}

/** The choice behind the move shown on the board: by the judge, by the player itself, or by anybody else who is asked. */
function Decision({ game, at, judged, waiting, onPoint }: { game: GameDetail; at: number; judged?: Review['positions'][0]; waiting: boolean; onPoint: (m: number | null) => void }) {
  const [by, setBy] = useState<'judge' | 'self' | number>('judge'), turn = at ? game.positions[at - 1].turn : 1, self = game.players[turn - 1], asked = by === 'self' ? self.id : by === 'judge' ? null : by
  const thoughts = useThoughts(game.id, at - 1, asked), book = at <= game.opening, played = game.moves[at - 1]
  useEffect(() => onPoint(null), [at, by, onPoint])
  let body: ReactNode
  if (book) body = <p className="muted">{at === 0 ? '初始局面。选择任意一手以查看其候选着法。' : '该着法由开局集指定，不作评估。'}</p>
  else if (by === 'judge') body = waiting ? <p className="muted">评审计算中…</p> : !judged ? <p className="muted">评审不可用。</p> : <>
    <p>{judged.rank === 1 ? <>实际着法 <b className="code">{moveName(played)}</b> 与评审首选一致</> : <>评审首选 <b className="code">{moveName(judged.moves[0].move)}</b>，实际着法 <b className="code">{moveName(played)}</b> 排序第 {judged.rank}</>}
      ；胜率损失 {points(judged.loss ?? 0)}{(judged.loss ?? 0) >= game.blunder ? <span className="judged ineffective"> ▲ 严重失误</span> : (judged.loss ?? 0) >= game.mistake ? <span className="judged ineffective"> ● 失误</span> : ''}。
      {judged.rank === 1 && (judged.loss ?? 0) >= game.mistake && ' 评审在该局面下同样选择此着法，其后续搜索才显示劣势，属搜索深度不足所致。'}</p>
    <Candidates kind="puct" moves={judged.moves} played={played} onPoint={onPoint} /><p className="muted">该局面搜索 {count(judged.simulations)} 次模拟。胜率均为行棋方视角；低访问量着法的胜率仅供参考。</p></>
  else if (asked === null) body = <p className="muted">该方为人类玩家，无可复现的决策过程。</p>
  else body = thoughts === undefined ? <p className="muted">计算中…</p> : thoughts === null ? <p className="muted">该棋手的决策无法复现（随机策略或权重文件缺失）。</p> : <>
    <p>{thoughts.rank === 1 ? <>首选与实际着法 <b className="code">{moveName(played)}</b> 一致</> : <>首选 <b className="code">{moveName(thoughts.moves[0].move)}</b>，实际着法 <b className="code">{moveName(played)}</b> {thoughts.rank ? `排序第 ${thoughts.rank}` : '未被考虑'}</>}
      {thoughts.value !== null && <>；自评胜率 {percent(thoughts.value)}%{judged && <>，评审评估 {percent(turn === 1 ? judged.chance : 1 - judged.chance)}%</>}</>}。</p>
    <Candidates kind={thoughts.kind} moves={thoughts.moves} played={played} onPoint={onPoint} />
    {thoughts.kind === 'gumbel' && <p className="muted">对局时根节点叠加 Gumbel 随机扰动；此处为去除扰动后的结果，首选可能与实际着法不同。</p>}</>
  const tabs: [typeof by, string][] = [['judge', '评审'], ['self', `行棋方：${self.name}`], ...game.references.filter(r => r.id !== self.id).map(r => [r.id!, r.name] as [number, string])]
  return (
    <section className="panel decision">
      <h2>{at ? `第 ${at} 手 · ${SEAT[turn - 1]} ${moveName(played)}` : '初始局面'}{at > 0 && <small>{moveTitle(played)}</small>}</h2>
      {!book && <div className="bar switch" role="group" aria-label="候选着法来源">{tabs.map(([id, name]) => <button key={id} aria-pressed={by === id} title={name} onClick={() => setBy(id)}>{name}</button>)}</div>}
      {body}
    </section>
  )
}

function Record({ game, review, at, onPick }: { game: GameDetail; review: Review | null; at: number; onPick: (k: number) => void }) {
  const loss = new Map(review?.positions.map(p => [p.ply + 1, p.loss ?? 0]) ?? []), worst = review?.defeat?.worst
  return (
    <section className="panel record">
      <h2>着法记录</h2>
      <ol className="moves">{game.moves.map((m, i) => { const k = i + 1, l = loss.get(k) ?? 0, seat = game.positions[i].turn
        return <li key={k}><button className={`p${seat}${k <= game.opening ? ' book' : ''}`} aria-current={k === at ? 'true' : undefined} onClick={() => onPick(k)} title={`第 ${k} 手 · ${SEAT[seat - 1]} · ${moveTitle(m)}${l >= game.mistake ? ` · 胜率损失 ${points(l)}` : ''}${i === worst ? ' · 负方最大失误' : ''}`}>
          <small>{k}</small>{moveName(m)}{l >= game.blunder ? <i>▲</i> : l >= game.mistake ? <i>●</i> : null}{i === worst && <em>最大</em>}</button></li> })}</ol>
    </section>
  )
}
