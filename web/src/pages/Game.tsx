import { useEffect, useMemo, useRef, useState, type ReactNode } from 'react'
import { Link, useLoaderData, useSearchParams, type LoaderFunctionArgs } from 'react-router-dom'
import { get, type Candidate, type GameDetail, type GamePlayer, type Review, type Thoughts } from '../api'
import { t } from '../lang'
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
const points = (x: number) => t(`${percent(x)} 个百分点`, `${percent(x)} points`)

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
  const told = (k: number) => k === 0 ? t('初始局面', 'Starting position') : t(`第 ${k} 手 ${SEAT[game.positions[k - 1].turn - 1]} ${moveName(game.moves[k - 1])}`, `Move ${k}, ${SEAT[game.positions[k - 1].turn - 1]} ${moveName(game.moves[k - 1])}`)

  return (
    <Page title={`${t('对局', 'Game')} ${game.id.startsWith('play-') ? game.id.slice(5, 13) : `#${game.id}`}`}>
      <p className="versus"><i className="p1" />{SEAT[0]} <PlayerName player={game.players[0]} /><i className="p2" />{SEAT[1]} <PlayerName player={game.players[1]} /></p>
      <p className="muted">{[resultOf(game), ENDING[game.ending] ?? game.ending, t(`${end} 手`, `${end} moves`), game.book && t(`开局 ${game.book}（前 ${game.opening} 手由开局集指定）`, `opening ${game.book} (the first ${game.opening} moves set by the opening book)`), !game.evaluation && time(game.played)].filter(Boolean).join(' · ')}
        {game.evaluation && <> · {t('评测', 'evaluation')} <Link to={`/games?evaluation=${encodeURIComponent(game.evaluation.id)}`}>{game.evaluation.name}</Link></>}</p>
      <div className="review wide">
        <div className="table">
          <Side game={game} seat={2} at={at} />
          <Board position={position} walls={walls} last={at ? game.moves[at - 1] : null} from={at ? game.positions[at - 1].pawns[game.positions[at - 1].turn - 1] : null} hint={at > game.opening ? hint : null} onMove={go} />
          <Side game={game} seat={1} at={at} />
          <div className="transport">
            <button onClick={() => go(0)} disabled={at === 0} aria-label={t('初始局面', 'Starting position')}>⏮</button><button onClick={() => go(at - 1)} disabled={at === 0} aria-label={t('上一手', 'Previous move')}>◀</button>
            <button onClick={() => { if (at === end) go(game.opening); setPlaying(p => !p) }} aria-label={playing ? t('暂停', 'Pause') : t('自动播放', 'Play through')}>{playing ? '❚❚' : '▶'}</button>
            <button onClick={() => go(at + 1)} disabled={at === end} aria-label={t('下一手', 'Next move')}>▶</button><button onClick={() => go(end)} disabled={at === end} aria-label={t('终局局面', 'Final position')}>⏭</button>
            <input type="range" min={0} max={end} value={at} onChange={e => go(Number(e.target.value))} aria-label={t('手数', 'Move number')} /><span className="figure">{at} / {end}</span>
          </div>
          <p className="muted keys">{t('键盘：←、→ 逐手，Home、End 跳转首尾，空格播放。', 'Keys: ← and → step through the moves, Home and End jump to the start and the end, space plays through.')}{hint !== null && at > game.opening && <> {t('虚线：', 'Dashed: ')}{pointed !== null ? t('所指候选着法', 'the candidate move pointed at') : t('评审首选着法', "the judge's first choice")} {moveName(hint)}{t('。', '.')}</>}</p>
        </div>
        <div className="analysis">
          <div><section className="panel verdicts">
            <h2>{t('对局诊断', 'Diagnosis')}</h2>
            <Verdict game={game} review={review} failed={failed} at={at} onPick={go} />
            <Track title={t('先手胜率', "First player's chance to win")} note={review ? chances[shown] === null || chances[shown] === undefined ? t(`${told(shown)}（开局集，不作评估）`, `${told(shown)} (opening book, not judged)`) : `${told(shown)}${t('：', ': ')}${percent(chances[shown]!)}%` : failed ? t('评审不可用', 'Judge unavailable') : t('评审计算中…', 'The judge is working…')} values={chances} low={0} high={1} height={210} label={v => `${100 * v}%`} marks={marks} {...chart} />
            <Track title={t('最短路径差', 'Shortest-path difference')} note={t(`${told(shown)}：先手 ${game.positions[shown].paths[0]} 步，后手 ${game.positions[shown].paths[1]} 步`, `${told(shown)}: first player ${game.positions[shown].paths[0]} steps, second player ${game.positions[shown].paths[1]} steps`)} values={leads} low={-widest} high={widest} height={110} label={v => (v > 0 ? `+${v}` : v < 0 ? `−${-v}` : '0')} {...chart} />
            <ul className="legend"><li className="p1"><i />{t('先手占优', 'First player ahead')}</li><li className="p2"><i />{t('后手占优', 'Second player ahead')}</li><li>{t(`● 失误：胜率损失 ≥ ${percent(game.mistake)} 个百分点`, `● Mistake: loses ≥ ${percent(game.mistake)} points of the chance to win`)}</li><li>{t(`▲ 严重失误：≥ ${percent(game.blunder)} 个百分点`, `▲ Blunder: ≥ ${percent(game.blunder)} points`)}</li></ul>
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
      <i /><b title={game.players[i].name}>{SEAT[i]} · {game.players[i].name}</b>{game.winner === seat && <span className="won">{t('胜', 'won')}</span>}
      <span className="figure" title={t('剩余墙数', 'Walls left')}><span className="stock" aria-hidden="true">{Array.from({ length: 10 }, (_, n) => <i key={n} className={n < p.stock[i] ? 'left' : ''} />)}</span>{t('墙', 'walls')} {p.stock[i]}</span><span className="figure" title={t('至终点行的最短路径', 'Shortest path to the goal row')}>{t('路径', 'path')} {p.paths[i]}</span>
    </div>
  )
}

/** Where the game was lost, and every mistake as a button that leads there. */
function Verdict({ game, review, failed, at, onPick }: { game: GameDetail; review: Review | null; failed: boolean; at: number; onPick: (k: number) => void }) {
  if (failed) return <p className="error">{t('评审计算失败，请刷新重试。棋谱与最短路径不受影响。', 'The judge failed; please reload and try again. The moves and shortest paths are not affected.')}</p>
  if (!review) return <p className="muted" role="status">{t('评审正在计算全部局面，约需 5–20 秒…', 'The judge is going through every position; this takes about 5–20 seconds…')}</p>
  const d = review.defeat, loser = d && SEAT[d.player - 1], mistakes = review.positions.filter(p => (p.loss ?? 0) >= game.mistake), worst = d?.worst != null ? review.positions.find(p => p.ply === d.worst) : undefined
  const better = worst?.moves.find(c => c.move !== game.moves[worst.ply])
  return <>
    {!d ? <p>{t('和棋。', 'Draw.')}</p> : <>
      <p className="decisive">{worst && better ? t(<>负方（{loser}）最大失误：<button className="plain" onClick={() => onPick(worst.ply + 1)}>第 {worst.ply + 1} 手 {moveName(game.moves[worst.ply])}</button>，胜率损失 {points(worst.loss!)}；评审推荐 <b className="code">{moveName(better.move)}</b>（胜率 {percent(better.win!)}%）。</>,
        <>Biggest mistake of the loser ({loser}): <button className="plain" onClick={() => onPick(worst.ply + 1)}>move {worst.ply + 1} {moveName(game.moves[worst.ply])}</button>, losing {points(worst.loss!)}; the judge recommends <b className="code">{moveName(better.move)}</b> (chance to win {percent(better.win!)}%).</>)
        : t(<>负方（{loser}）无单次失误达到 {percent(game.mistake)} 个百分点，胜率系逐步下降。</>, <>No single mistake of the loser ({loser}) reached {percent(game.mistake)} points; its chance to win fell step by step.</>)}</p>
      <p className="muted">{d.behind === null ? t(`${loser}自首个评估局面起即处于劣势（胜率 ${percent(d.start)}%），其后未达到 50%。`, `The ${loser} was behind from the first judged position on (chance to win ${percent(d.start)}%) and never reached 50% afterwards.`) : t(`自第 ${d.behind} 手起，${loser}胜率未再回到 50%。`, `From move ${d.behind} on, the ${loser}'s chance to win never got back to 50%.`)}</p></>}
    {mistakes.length > 0 && <ul className="mistakes" aria-label={t('失误', 'Mistakes')}>{mistakes.map(p => <li key={p.ply}><button className={`p${game.positions[p.ply].turn}`} aria-current={p.ply + 1 === at ? 'true' : undefined} onClick={() => onPick(p.ply + 1)} title={t(`第 ${p.ply + 1} 手 · ${SEAT[game.positions[p.ply].turn - 1]} · ${moveTitle(game.moves[p.ply])} · 胜率损失 ${points(p.loss!)}`, `Move ${p.ply + 1} · ${SEAT[game.positions[p.ply].turn - 1]} · ${moveTitle(game.moves[p.ply])} · loses ${points(p.loss!)}`)}>
      {p.ply + 1} <b className="code">{moveName(game.moves[p.ply])}</b> <i>{p.loss! >= game.blunder ? '▲' : '●'}</i> −{percent(p.loss!)}</button></li>)}</ul>}
    {!review.complete && <p className="muted" role="status">{t('胜率突变处的深度复核进行中，结果可能调整。', 'Deeper searches where the chance to win jumps are still running; the results may change.')}</p>}
  </>
}

function Sides({ game, review }: { game: GameDetail; review: Review }) {
  return (
    <section className="panel compare">
      <h2>{t('双方表现', 'How each side played')}</h2>
      <table className="sides"><thead><tr><th>{t('棋手', 'Player')}</th><th>{t('平均胜率损失', 'Mean loss of chance to win')}</th><th>{t('失误', 'Mistakes')}</th><th>{t('严重失误', 'Blunders')}</th><th>{t('与评审首选一致', "Agreement with the judge's first choice")}</th></tr></thead>
        <tbody>{review.sides.map((s, i) => <tr key={i}><td><i className={`p${i + 1}`} />{SEAT[i]}<small>{game.players[i].name}</small></td><td className="figure">{percent(s.loss)} <small>{t('个百分点／手', 'points per move')}</small></td><td className="figure">{s.mistakes}</td><td className="figure">{s.blunders}</td><td className="figure">{percent(s.agreement)}% <small>{t(`共 ${s.moves} 手`, `of ${s.moves} moves`)}</small></td></tr>)}</tbody></table>
      <p className="muted">{t('评审：', 'Judge: ')}<Link to={modelPath(game.judge.model)}>{game.judge.name}</Link>{t(`，每个局面 PUCT ${game.judge.simulations}，胜率突变处以 ${count(game.judge.deep)} 次模拟复核。胜率损失：最佳替代着法与实际着法的胜率之差。评审并非最优解，棋手强于评审时，判定仅供参考。`, `, PUCT ${game.judge.simulations} on every position, checked again with ${count(game.judge.deep)} simulations where the chance to win jumps. Loss of chance to win: the chance after the best other move minus the chance after the move played. The judge does not play perfectly; against a player stronger than it, its verdict is only a hint.`)}</p>
    </section>
  )
}

const KIND: Record<'puct' | 'gumbel' | 'policy' | 'q' | 'steps', readonly [string | null, string | null]> = t({ puct: ['访问占比', '胜率'], gumbel: ['改进策略', '胜率'], policy: ['策略概率', null], q: [null, '动作价值 Q'], steps: [null, '路径领先（步）'] },
  { puct: ['visit share', 'chance to win'], gumbel: ['improved policy', 'chance to win'], policy: ['policy probability', null], q: [null, 'action value Q'], steps: [null, 'path lead (steps)'] })
type Kind = keyof typeof KIND

function Candidates({ kind, moves, played, onPoint }: { kind: Kind; moves: Candidate[]; played: number; onPoint: (m: number | null) => void }) {
  const [share, other] = KIND[kind], score = (c: Candidate) => kind === 'steps' ? c.score! >= 999 ? t('必胜', 'forced win') : c.score! <= -999 ? t('必败', 'forced loss') : c.score! > 0 ? `+${c.score}` : String(c.score).replace('-', '−') : kind === 'q' ? c.score!.toFixed(3) : c.win === null ? t('未访问', 'not visited') : `${percent(c.win)}%`
  return (
    <table className="candidates"><thead><tr><th>{t('排序', 'Rank')}</th><th>{t('着法', 'Move')}</th>{share && <th>{share}</th>}{other && <th>{other}</th>}</tr></thead>
      <tbody>{moves.map(c => <tr key={c.move} className={c.move === played ? 'played' : ''} onMouseEnter={() => onPoint(c.move)} onMouseLeave={() => onPoint(null)}>
        <td className="figure">{c.rank}</td><td title={moveTitle(c.move)}><b className="code">{moveName(c.move)}</b>{c.move === played && <span className="tag">{t('实际着法', 'played')}</span>}</td>
        {share && <td><span className="share-bar"><i style={{ width: `${100 * (c.share ?? 0)}%` }} /></span><span className="figure">{percent(c.share ?? 0)}%</span></td>}{other && <td className="figure">{score(c)}</td>}</tr>)}</tbody></table>
  )
}

/** The choice behind the move shown on the board: by the judge, by the player itself, or by anybody else who is asked. */
function Decision({ game, at, judged, waiting, onPoint }: { game: GameDetail; at: number; judged?: Review['positions'][0]; waiting: boolean; onPoint: (m: number | null) => void }) {
  const [by, setBy] = useState<'judge' | 'self' | number>('judge'), turn = at ? game.positions[at - 1].turn : 1, self = game.players[turn - 1], asked = by === 'self' ? self.id : by === 'judge' ? null : by
  const thoughts = useThoughts(game.id, at - 1, asked), book = at <= game.opening, played = game.moves[at - 1]
  useEffect(() => onPoint(null), [at, by, onPoint])
  let body: ReactNode
  if (book) body = <p className="muted">{at === 0 ? t('初始局面。选择任意一手以查看其候选着法。', 'Starting position. Choose any move to see its candidate moves.') : t('该着法由开局集指定，不作评估。', 'This move was set by the opening book and is not judged.')}</p>
  else if (by === 'judge') body = waiting ? <p className="muted">{t('评审计算中…', 'The judge is working…')}</p> : !judged ? <p className="muted">{t('评审不可用。', 'The judge is unavailable.')}</p> : <>
    <p>{judged.rank === 1 ? t(<>实际着法 <b className="code">{moveName(played)}</b> 与评审首选一致</>, <>The move played, <b className="code">{moveName(played)}</b>, is the judge's first choice</>) : t(<>评审首选 <b className="code">{moveName(judged.moves[0].move)}</b>，实际着法 <b className="code">{moveName(played)}</b> 排序第 {judged.rank}</>, <>The judge's first choice is <b className="code">{moveName(judged.moves[0].move)}</b>; the move played, <b className="code">{moveName(played)}</b>, ranks {judged.rank}</>)}
      {t('；胜率损失 ', '; loss of chance to win ')}{points(judged.loss ?? 0)}{(judged.loss ?? 0) >= game.blunder ? <span className="judged degraded">{t(' ▲ 严重失误', ' ▲ blunder')}</span> : (judged.loss ?? 0) >= game.mistake ? <span className="judged degraded">{t(' ● 失误', ' ● mistake')}</span> : ''}{t('。', '.')}
      {judged.rank === 1 && (judged.loss ?? 0) >= game.mistake && t(' 评审在该局面下同样选择此着法，其后续搜索才显示劣势，属搜索深度不足所致。', ' The judge chooses this move here as well; only its search of the next position shows the disadvantage, so the search was not deep enough.')}</p>
    <Candidates kind="puct" moves={judged.moves} played={played} onPoint={onPoint} /><p className="muted">{t(`该局面搜索 ${count(judged.simulations)} 次模拟。胜率均为行棋方视角；低访问量着法的胜率仅供参考。`, `${count(judged.simulations)} simulations on this position. Chances to win are from the side to move; those of moves with few visits are only a hint.`)}</p></>
  else if (asked === null) body = <p className="muted">{t('该方为人类玩家，无可复现的决策过程。', 'This side is a person; there is no decision to repeat.')}</p>
  else body = thoughts === undefined ? <p className="muted">{t('计算中…', 'Computing…')}</p> : thoughts === null ? <p className="muted">{t('该棋手的决策无法复现（随机策略或权重文件缺失）。', "This player's decision cannot be repeated (random policy, or the weights file is missing).")}</p> : <>
    <p>{thoughts.rank === 1 ? t(<>首选与实际着法 <b className="code">{moveName(played)}</b> 一致</>, <>Its first choice is the move played, <b className="code">{moveName(played)}</b></>) : t(<>首选 <b className="code">{moveName(thoughts.moves[0].move)}</b>，实际着法 <b className="code">{moveName(played)}</b> {thoughts.rank ? `排序第 ${thoughts.rank}` : '未被考虑'}</>, <>Its first choice is <b className="code">{moveName(thoughts.moves[0].move)}</b>; the move played, <b className="code">{moveName(played)}</b>, {thoughts.rank ? `ranks ${thoughts.rank}` : 'is not considered'}</>)}
      {thoughts.value !== null && <>{t('；自评胜率 ', '; its own chance to win ')}{percent(thoughts.value)}%{judged && <>{t('，评审评估 ', ', by the judge ')}{percent(turn === 1 ? judged.chance : 1 - judged.chance)}%</>}</>}{t('。', '.')}</p>
    <Candidates kind={thoughts.kind} moves={thoughts.moves} played={played} onPoint={onPoint} />
    {thoughts.kind === 'gumbel' && <p className="muted">{t('对局时根节点叠加 Gumbel 随机扰动；此处为去除扰动后的结果，首选可能与实际着法不同。', 'In the game, random Gumbel noise was added at the root; this is the result without it, so the first choice may differ from the move played.')}</p>}</>
  const tabs: [typeof by, string][] = [['judge', t('评审', 'Judge')], ['self', t(`行棋方：${self.name}`, `Side to move: ${self.name}`)], ...game.references.filter(r => r.id !== self.id).map(r => [r.id!, r.name] as [number, string])]
  return (
    <section className="panel decision">
      <h2>{at ? t(`第 ${at} 手 · ${SEAT[turn - 1]} ${moveName(played)}`, `Move ${at} · ${SEAT[turn - 1]} ${moveName(played)}`) : t('初始局面', 'Starting position')}{at > 0 && <small>{moveTitle(played)}</small>}</h2>
      {!book && <div className="bar switch" role="group" aria-label={t('候选着法来源', 'Whose candidate moves')}>{tabs.map(([id, name]) => <button key={id} aria-pressed={by === id} title={name} onClick={() => setBy(id)}>{name}</button>)}</div>}
      {body}
    </section>
  )
}

function Record({ game, review, at, onPick }: { game: GameDetail; review: Review | null; at: number; onPick: (k: number) => void }) {
  const loss = new Map(review?.positions.map(p => [p.ply + 1, p.loss ?? 0]) ?? []), worst = review?.defeat?.worst
  return (
    <section className="panel record">
      <h2>{t('着法记录', 'Moves')}</h2>
      <ol className="moves">{game.moves.map((m, i) => { const k = i + 1, l = loss.get(k) ?? 0, seat = game.positions[i].turn
        return <li key={k}><button className={`p${seat}${k <= game.opening ? ' book' : ''}`} aria-current={k === at ? 'true' : undefined} onClick={() => onPick(k)} title={`${t(`第 ${k} 手`, `Move ${k}`)} · ${SEAT[seat - 1]} · ${moveTitle(m)}${l >= game.mistake ? t(` · 胜率损失 ${points(l)}`, ` · loses ${points(l)}`) : ''}${i === worst ? t(' · 负方最大失误', " · the loser's biggest mistake") : ''}`}>
          <small>{k}</small>{moveName(m)}{l >= game.blunder ? <i>▲</i> : l >= game.mistake ? <i>●</i> : null}{i === worst && <em>{t('最大', 'worst')}</em>}</button></li> })}</ol>
    </section>
  )
}
