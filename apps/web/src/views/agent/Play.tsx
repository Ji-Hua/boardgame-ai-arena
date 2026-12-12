import React, {useEffect, useMemo, useState} from 'react'
import {useSearchParams} from 'react-router-dom'
import {Bot, Copy, Crown, Cpu, Microscope, Pause, Play as PlayIcon, RefreshCw, RotateCcw, StepForward, Swords, User, X} from 'lucide-react'

// Game credentials stay in this browser (every tab), so a reload or a second tab can still play the game.
// Older games kept them per tab; those are still read.
function stored(key: string) { try { return localStorage.getItem(key) ?? sessionStorage.getItem(key) ?? '' } catch { return '' } }
function remember(key: string, value: string) { try { localStorage.setItem(key, value) } catch { sessionStorage.setItem(key, value) } }
function forget(key: string) { try { localStorage.removeItem(key) } catch { /* storage unavailable */ } sessionStorage.removeItem(key) }
import type {Position} from '../../lab'
import {PlayBoard} from '../../components/PlayBoard'
import {type Obj, evidence, enc, kind, agentVersion, notation, when, useData, ErrorBox} from './shared'
import {StepAnalysis} from './StepAnalysis'
import './Play.css'

type Seat = 'p1' | 'p2'
const SIDES: [string, string][] = [['p1', '我执先手'], ['p2', '我执后手'], ['ai', 'AI 对 AI']]

/** One line describing how an Agent plays: search budget, depth or plain policy. */
export function agentStyle(a: Obj) {
  const algo = a.algo ?? a.spec?.algo?.type, params = a.spec?.algo?.params ?? {}
  const sims = a.simulations ?? params.simulations, search = a.search ?? params.algorithm ?? 'puct'
  if (algo === 'mcts') return `${search === 'gumbel' ? 'Gumbel' : 'PUCT'} 搜索 · ${sims} 次模拟`
  if (algo === 'minimax') return `Minimax 深度 ${a.depth ?? params.depth ?? 2}`
  if (algo === 'dqn') return '策略网络直出'
  if (algo === 'greedy') return '贪心最短路'
  return kind(a)
}

/** "Model-8db9：AlphaZero-lite 专家迭代 · Gumbel 目标 · PUCT 400" for a trained model; the plain name for a baseline. */
export function agentTitle(a: Obj) {
  if (!a.model) return a.name
  const how = a.algo === 'mcts' ? `${a.search === 'gumbel' ? 'Gumbel' : 'PUCT'} ${a.simulations}` : '无搜索'
  return `${a.model.label}：${a.model.scheme} · ${how}`
}
const day = (t?: string | null) => t ? String(t).slice(0, 10) : null
const eloText = (a: Obj) => typeof a.elo === 'number' ? `Elo ${Math.round(a.elo)}${typeof a.ci95 === 'number' ? ' ±' + Math.round(a.ci95) : ''}` : '未评级'
export const TIERS = [{id: 'master', label: '大师', min: 2850}, {id: 'advanced', label: '高级', min: 2750},
  {id: 'intermediate', label: '中级', min: 2600}, {id: 'novice', label: '初级', min: 2300}, {id: 'beginner', label: '入门', min: null}]
const TIER_HINT: Record<string, string> = {master: '明显强于 Minimax D3', advanced: '与 Minimax D3 相当', intermediate: '与 Minimax D2 相当',
  novice: '会走最短路，偶尔放墙', beginner: '适合熟悉规则'}

function catalogFrom(roster: Obj, season: string): Obj[] {
  return roster.agents.filter((a: Obj) => a.playable).map((a: Obj) => ({id: a.id, name: a.name, kind: a.kind, season,
    algo: a.spec?.algo?.type, simulations: a.spec?.algo?.params?.simulations, search: a.spec?.algo?.params?.algorithm,
    depth: a.spec?.algo?.params?.depth, sha256: a.sha256, elo: a.ranking?.elo}))
}

function WallPips({left, seat}: {left: number; seat: number}) {
  return <span className="pg-pips" aria-label={`剩余 ${left} 块墙`}>{Array.from({length: 10}, (_, i) =>
    <i key={i} className={i < left ? 'pg-pip pg-pip-p' + seat : 'pg-pip'}/>)}<b>{left}</b></span>
}

function PlayerBar({agent, seat, walls, active, thinking, winner, you}: {agent: Obj; seat: number; walls: number; active: boolean; thinking: boolean; winner: number | null; you: boolean}) {
  const human = agent.kind === 'human'
  return <div className={'pg-player pg-player-p' + seat + (active ? ' pg-player-active' : '') + (winner === seat ? ' pg-player-won' : '')} aria-label={'P' + seat + ' 身份'}>
    <span className={'pg-avatar pg-avatar-p' + seat}>{human ? <User aria-hidden="true"/> : <Bot aria-hidden="true"/>}</span>
    <div className="pg-player-name">
      <strong>{human ? (you ? '你' : '玩家') : agent.name ?? agent.id}{winner === seat && <Crown className="pg-crown" aria-label="获胜"/>}</strong>
      <small>P{seat} · {seat === 1 ? '先手' : '后手'} · {human ? '人类玩家' : agentStyle(agent)}</small>
    </div>
    {thinking ? <span className="pg-thinking" role="status">思考中<i/><i/><i/></span> : active && winner === null ? <span className="pg-turn">行棋中</span> : null}
    <WallPips left={walls} seat={seat}/>
  </div>
}

export function Play({season, roster}: {season: string; roster: Obj}) {
  const [params, setParams] = useSearchParams()
  const [game, setGame] = useState<Obj | null>(null), [error, setError] = useState(''), [busy, setBusy] = useState(false)
  const [auto, setAuto] = useState(false), [analysis, setAnalysis] = useState(false), [derived, setDerived] = useState<Position | null>(null)
  const [historyPly, setHistoryPly] = useState<number | null>(null), [copied, setCopied] = useState(false)
  const [orientation, setOrientation] = useState<'horizontal' | 'vertical'>('horizontal'), [filter, setFilter] = useState('')
  const gameId = params.get('game'), watch = params.get('watch')
  const token = () => watch ?? stored('agent-preview:' + gameId)
  const finished = useData(gameId ? null : '/play')
  const catalogData = useData(gameId ? null : '/play/agents')
  // The gameplay catalog spans seasons; without it (older service) fall back to the selected season's roster.
  const catalog: Obj[] = useMemo(() => {
    const rows = catalogData.data?.agents
    if (Array.isArray(rows) && rows.length && rows.every((a: Obj) => a.season)) return rows
    return catalogData.data || catalogData.error ? catalogFrom(roster, season) : []
  }, [catalogData.data, catalogData.error, roster, season])
  const tiers: Obj[] = catalogData.data?.tiers?.length ? catalogData.data.tiers : TIERS
  const provisional = catalogData.data?.mode === 'provisional'
  const side = params.get('side') ?? 'p1'
  const opponent = params.get('opponent') ?? '', opponentSeason = params.get('os') ?? ''
  const chosen = catalog.find(a => a.id === opponent && (!opponentSeason || a.season === opponentSeason))
    ?? catalog.find(a => a.tier?.id === 'intermediate') ?? catalog[0]
  const aiP1 = params.get('ai1') ?? '', aiP2 = params.get('ai2') ?? ''
  const find = (value: string) => catalog.find(a => a.season + '/' + a.id === value)

  useEffect(() => {
    let active = true
    setGame(null); setError(''); setAnalysis(false); setHistoryPly(null); setDerived(null); setCopied(false)
    if (gameId) evidence('/play/' + enc(gameId), {headers: {'X-Game-Token': token()}}).then(d => {
      if (!active) return
      setGame(d)
      // Agents move on their own, against a person and in AI-versus-AI games; the latter can be paused.
      setAuto(d.role === 'player')
    }).catch(e => { if (active) setError(String(e)) })
    return () => { active = false }
  }, [gameId, watch])

  function set(values: Record<string, string | null>) {
    const p = new URLSearchParams(params)
    for (const [k, v] of Object.entries(values)) v === null ? p.delete(k) : p.set(k, v)
    setParams(p)
  }

  async function create(body: Obj) {
    setBusy(true); setError('')
    try {
      const d = await evidence('/play', {method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)})
      remember('agent-preview:' + d.id, d.token); remember('agent-preview-watch:' + d.id, d.watch_token)
      const p = new URLSearchParams(params); p.set('game', d.id); p.delete('watch'); setParams(p)
    } catch (e) { setError(String(e)) } finally { setBusy(false) }
  }

  function start() {
    if (side === 'ai') {
      const a = find(aiP1) ?? chosen, b = find(aiP2) ?? chosen
      if (!a || !b) return setError('请选择两个 Agent')
      return void create({season: b.season, p1: a.id, p2: b.id, p1_season: a.season, p2_season: b.season})
    }
    if (!chosen) return setError('没有可对战的 Agent')
    const seats = side === 'p2' ? {p1: chosen.id, p2: 'human', p1_season: chosen.season} : {p1: 'human', p2: chosen.id, p2_season: chosen.season}
    void create({season: chosen.season, ...seats})
  }

  function rematch(swap: boolean) {
    if (!game) return
    const ids = game.identities.map((i: Obj) => ({id: i.id, season: i.season ?? game.season}))
    const [a, b] = swap ? [ids[1], ids[0]] : ids
    void create({season: game.season, p1: a.id, p2: b.id, ...(a.id !== 'human' ? {p1_season: a.season} : {}), ...(b.id !== 'human' ? {p2_season: b.season} : {})})
  }

  async function step(action?: Obj) {
    if (!game || busy) return
    setBusy(true); setError('')
    try {
      setGame(await evidence('/play/' + enc(gameId!) + '/step', {method: 'POST', headers: {'Content-Type': 'application/json', 'X-Game-Token': token()},
        body: JSON.stringify({revision: game.revision, ...(action ? {action} : {})})}))
    } catch (e) { setError(String(e)); setAuto(false) } finally { setBusy(false) }
  }

  const ended = !!game && (game.winner !== null || game.limit)
  const player = game?.role === 'player'
  const actor = game?.identities[game.position.turn - 1]
  const humanSeat = game ? game.identities.findIndex((i: Obj) => i.kind === 'human') + 1 : 0
  const bothHuman = game?.identities.every((i: Obj) => i.kind === 'human')
  const flipped = humanSeat === 2 && !bothHuman
  const myTurn = !!game && player && actor?.kind === 'human' && !ended && !analysis
  // Against a person the agent always answers (analysing only holds it while open); only AI-versus-AI games pause.
  const running = humanSeat > 0 || auto
  const thinking = !!game && !ended && actor?.kind !== 'human' && !analysis && (busy || !!game.thinking || (running && player))

  // Watchers follow a live game by polling; they never write.
  useEffect(() => {
    if (!game || player || game.status !== 'active') return
    const t = setTimeout(() => evidence('/play/' + enc(gameId!), {headers: {'X-Game-Token': token()}}).then(setGame).catch(e => setError(String(e))), 2000)
    return () => clearTimeout(t)
  }, [game])
  useEffect(() => {
    if (!running || busy || !game || ended || actor?.kind === 'human' || analysis || !player) return
    const t = setTimeout(() => void step(), humanSeat ? 250 : 600)
    return () => clearTimeout(t)
  }, [running, busy, game, analysis])
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => { if ((e.key === 'r' || e.key === 'R') && !(e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement)) setOrientation(o => o === 'horizontal' ? 'vertical' : 'horizontal') }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])

  async function list(listed: boolean) {
    setBusy(true); setError('')
    try { setGame(await evidence('/play/' + enc(gameId!) + '/listing', {method: 'PUT', headers: {'Content-Type': 'application/json', 'X-Game-Token': token()}, body: JSON.stringify({listed})})) }
    catch (e) { setError(String(e)) } finally { setBusy(false) }
  }
  function share() {
    const q = new URLSearchParams({season, game: gameId!, watch: stored('agent-preview-watch:' + gameId)})
    void navigator.clipboard?.writeText(location.origin + '/play?' + q).catch(() => {})
    setCopied(true)
  }
  async function close() {
    setAuto(false); setBusy(true)
    try {
      await evidence('/play/' + enc(gameId!), {method: 'DELETE', headers: {'X-Game-Token': token()}})
      forget('agent-preview:' + gameId); forget('agent-preview-watch:' + gameId)
      set({game: null}); setGame(null)
    } catch (e) { setError(String(e)) } finally { setBusy(false) }
  }
  function inspect(ply: number) { setAuto(false); setHistoryPly(ply); setDerived(null); setAnalysis(true) }

  // ---- Lobby ---------------------------------------------------------------------------------------
  if (!gameId) {
    const q = filter.trim().toLowerCase()
    const match = (a: Obj) => !q || [agentTitle(a), a.name, a.id, ...(a.aliases ?? []), a.model?.detail ?? ''].join(' ').toLowerCase().includes(q)
    const groups: Obj[] = [...tiers.map(t => ({...t, rows: catalog.filter(a => a.tier?.id === t.id && match(a))})),
      {id: 'unrated', label: '未评级', min: null, rows: catalog.filter(a => !a.tier && match(a))}].filter(g => g.rows.length)
    const card = (a: Obj) => {
      const on = chosen && a.id === chosen.id && a.season === chosen.season
      return <button key={a.season + '/' + a.id} className={'pg-opponent' + (on ? ' pg-on' : '')} aria-pressed={!!on} onClick={() => set({opponent: a.id, os: a.season})}>
        <span className="pg-opponent-icon">{a.model ? <Cpu aria-hidden="true"/> : <Bot aria-hidden="true"/>}</span>
        <strong>{agentTitle(a)}</strong>
        <small>{a.model ? <>训练于 {day(a.model.created_at) ?? '未记录'}</> : agentStyle(a)}</small>
        <span className="pg-opponent-meta"><em>{eloText(a)}</em>{a.model && <span title={(a.aliases ?? []).join(' / ')}>{a.name}</span>}</span>
      </button>
    }
    const option = (a: Obj) => <option key={a.season + '/' + a.id} value={a.season + '/' + a.id}>{agentTitle(a)} — {a.model ? (day(a.model.created_at) ?? '') + ' — ' : ''}{eloText(a)}</option>
    return <div className="pg-lobby">
      <header className="pg-hero">
        <div><h1><Swords aria-hidden="true"/>人机对战</h1><p>和训练出的模型下一盘。对局不计入天梯，服务重启后可继续。</p></div>
        <div className="pg-side-pick" role="radiogroup" aria-label="执子">
          {SIDES.map(([value, label]) => <button key={value} role="radio" aria-checked={side === value} className={side === value ? 'pg-on' : ''} onClick={() => set({side: value})}>{label}</button>)}
        </div>
      </header>
      <ErrorBox text={error}/>
      {side === 'ai' ? <section className="pg-card pg-ai-pick">
        {[['ai1', 'P1 · 先手', aiP1], ['ai2', 'P2 · 后手', aiP2]].map(([k, label, value]) => <label key={k}>{label}
          <select aria-label={(k === 'ai1' ? 'P1' : 'P2') + ' 对战方'} value={value || (chosen ? chosen.season + '/' + chosen.id : '')} onChange={e => set({[k]: e.target.value})}>
            {groups.map(g => <optgroup key={g.id} label={g.label}>{g.rows.map(option)}</optgroup>)}
          </select></label>)}
      </section> : <section className="pg-card">
        <div className="pg-card-head"><h2>选择对手</h2><input type="search" placeholder="搜索模型、训练方案…" aria-label="搜索对手" value={filter} onChange={e => setFilter(e.target.value)}/></div>
        {provisional && <p className="pg-note">统一校准进行中：当前分数由旧评测合并得出，仅供参考。</p>}
        {catalogData.error && <p className="pg-note">无法读取统一天梯，只列出当前批次的 Agent。</p>}
        {groups.map(g => <div key={g.id} className={'pg-group pg-tier pg-tier-' + g.id}>
          <h3>{g.label}<small>{g.min != null ? `Elo ≥ ${g.min}` : g.id === 'beginner' ? `Elo < ${tiers.find(t => t.id === 'novice')?.min ?? 2300}` : ''}{TIER_HINT[g.id] ? ' · ' + TIER_HINT[g.id] : ''}</small></h3>
          <div className="pg-opponents">{g.rows.map(card)}</div></div>)}
        {q && !groups.length && <p>没有匹配的对手</p>}
        {!catalog.length && <p role="status">{catalogData.data || catalogData.error ? '当前没有可对战的 Agent' : '加载 Agent…'}</p>}
      </section>}
      <div className="pg-start">
        <span>{side === 'ai' ? '两个 Agent 对弈，你可以逐步或自动播放' : chosen ? <>你将执 <b>{side === 'p2' ? '后手 P2' : '先手 P1'}</b> 对阵 <b>{agentTitle(chosen)}</b></> : null}</span>
        <button className="pf-primary pg-start-button" disabled={busy || !catalog.length} onClick={start}>{busy ? '加载模型…' : '开始对局'}</button>
      </div>
      <section className="pg-card">
        <h2>已公开的对局</h2>
        {finished.data?.games?.length ? <table><thead><tr><th>对局</th><th>结果</th><th>步数</th><th>时间</th></tr></thead><tbody>
          {finished.data.games.map((g: Obj) => <tr key={g.id}>
            <td><a href={'/play?' + new URLSearchParams({season: g.season, game: g.id})}>{g.players.map((x: Obj) => x.kind === 'human' ? '玩家' : x.name ?? x.id).join(' × ')}</a></td>
            <td>{g.winner ? 'P' + g.winner + ' 胜' : '步数上限'}</td><td>{g.plies}</td><td>{when(g.updated)}</td></tr>)}
        </tbody></table> : <p>{finished.error || '还没有加入列表的对局'}</p>}
      </section>
    </div>
  }

  if (!game) return <div className="pg-lobby"><ErrorBox text={error}/>{!error && <p role="status">加载对局…</p>}
    {error && <p className="pg-note">只有创建对局的浏览器能控制这局；别处请用"复制观战链接"得到的链接观战。<a href="/play">返回大厅</a></p>}</div>

  // ---- Game ----------------------------------------------------------------------------------------
  const inspectPly = Math.min(historyPly ?? game.revision, game.actions.length)
  const inspectPosition: Position | null = game.positions?.[inspectPly] ?? (inspectPly === game.revision ? game.position : null)
  const inspectActual = game.actions[inspectPly]
  const inspectActor = inspectPosition ? game.identities[inspectPosition.turn - 1] : null
  const shownPosition: Position = derived ?? (analysis ? inspectPosition : game.position) ?? game.position
  const shownActions = derived ? [] : game.actions.slice(0, analysis ? inspectPly : game.revision)
  const agents = game.identities.map((i: Obj) => ({...roster.agents.find((a: Obj) => a.id === i.id), ...i}))
  const seats = flipped ? [1, 2] : [2, 1]
  const youWon = humanSeat && !bothHuman && game.winner === humanSeat
  const verdict = game.winner === null ? '达到步数上限' : bothHuman || !humanSeat ? `P${game.winner} 胜` : youWon ? '你赢了！' : `${agents[game.winner - 1].name ?? 'AI'} 获胜`
  const status = ended ? verdict : thinking ? `${actor.name ?? 'AI'} 思考中…` : myTurn ? '轮到你了' : `P${game.position.turn} 行棋`
  const rounds: Obj[][] = []
  game.actions.forEach((a: Obj, i: number) => { if (i % 2 === 0) rounds.push([]); rounds[rounds.length - 1].push({...a, ply: i}) })

  return <div className="pg-game">
    <div className="pg-topline">
      <h1><Swords aria-hidden="true"/>{agents[0].kind === 'human' ? '玩家' : agents[0].name} <span>vs</span> {agents[1].kind === 'human' ? '玩家' : agents[1].name}</h1>
      {player ? <div className="pg-top-actions">
        {!humanSeat && !ended && <>
          <button className={'pg-run' + (auto ? ' pg-run-on' : '')} onClick={() => setAuto(a => !a)} aria-pressed={auto}>
            {auto ? <><Pause aria-hidden="true"/>暂停</> : <><PlayIcon aria-hidden="true"/>{game.revision ? '继续' : '开始对局'}</>}</button>
          {!auto && <button disabled={busy} onClick={() => void step()}><StepForward aria-hidden="true"/>下一手</button>}
        </>}
        <button disabled={busy} onClick={share}><Copy aria-hidden="true"/>{copied ? '已复制观战链接' : '复制观战链接'}</button>
        <button disabled={busy} onClick={() => void close()}><X aria-hidden="true"/>关闭对局</button>
      </div> : <span className="aw-tag">{game.role === 'watcher' ? '观战 · 只读' : '公开对局 · 只读'}</span>}
    </div>
    <ErrorBox text={error}/>
    <div className="pg-layout">
      <section className="pg-board-column">
        {seats.slice(0, 1).map(s => <PlayerBar key={s} agent={agents[s - 1]} seat={s} walls={shownPosition.walls_remaining[s - 1]} active={!derived && shownPosition.turn === s} thinking={thinking && game.position.turn === s && !analysis} winner={game.winner} you={s === humanSeat}/>)}
        <div className="pg-board-wrap">
          <PlayBoard position={shownPosition} actions={shownActions} legal={myTurn && !busy ? game.legal_actions : []}
            onAction={a => void step(a)} orientation={orientation} flipped={flipped}/>
          {ended && !analysis && <div className={'pg-result' + (youWon ? ' pg-result-win' : '')} role="status">
            <strong>{verdict}</strong><span>{game.revision} 步</span>
            {player && <div><button onClick={() => rematch(false)} disabled={busy}><RefreshCw aria-hidden="true"/>再来一局</button>
              {humanSeat > 0 && !bothHuman && <button onClick={() => rematch(true)} disabled={busy}><RotateCcw aria-hidden="true"/>交换先后手</button>}
              <button onClick={() => inspect(Math.max(0, game.actions.length - 1))}><Microscope aria-hidden="true"/>复盘</button></div>}
          </div>}
        </div>
        {seats.slice(1).map(s => <PlayerBar key={s} agent={agents[s - 1]} seat={s} walls={shownPosition.walls_remaining[s - 1]} active={!derived && shownPosition.turn === s} thinking={thinking && game.position.turn === s && !analysis} winner={game.winner} you={s === humanSeat}/>)}
      </section>
      <aside className="pg-side">
        {analysis ? <section className="pg-card aw-inspector aw-play-inspector">
          <button onClick={() => { setAnalysis(false); setDerived(null) }}>返回对局</button>
          <div className="aw-toolbar"><button disabled={inspectPly === 0} onClick={() => inspect(inspectPly - 1)}>上一步</button>
            <select aria-label="诊断历史步" value={inspectPly} onChange={e => inspect(+e.target.value)}>{game.actions.map((a: Obj, i: number) => <option key={i} value={i}>第 {i + 1} 手前 · P{a.player} {notation(a)}</option>)}<option value={game.actions.length}>当前局面</option></select>
            <button disabled={inspectPly === game.actions.length} onClick={() => inspect(inspectPly + 1)}>下一步</button></div>
          <small>{derived ? '假设分支' : inspectActual ? `历史快照 · 第 ${inspectPly + 1} 手前` : '当前局面'} · 未修改对局</small>
          {inspectPosition && inspectActor && (inspectActual || !ended) ? <StepAnalysis key={gameId + ':' + inspectPly} position={inspectPosition} actor={inspectActor} actual={inspectActual} roster={roster} onBranch={setDerived} autoAnalyze/>
            : <p>{inspectPosition ? '终局 · 请选择历史步' : '缺少该步历史快照'}</p>}
        </section> : <>
          <section className={'pg-card pg-status' + (myTurn ? ' pg-status-you' : '') + (ended ? ' pg-status-end' : '')}>
            <span className="pg-status-text" aria-live="polite">{status}</span>
            <small>第 {game.revision} 步{busy && !thinking ? ' · 提交中' : ''}</small>
            {myTurn && <div className="pg-help">
              <p>点击绿点移动棋子；把鼠标移到格子之间的缝隙上预览墙，点击放下。</p>
              <div className="pg-orient" role="radiogroup" aria-label="交叉点墙的方向">
                <span>交叉点放置</span>
                {(['horizontal', 'vertical'] as const).map(o => <button key={o} role="radio" aria-checked={orientation === o} className={orientation === o ? 'pg-on' : ''} onClick={() => setOrientation(o)}>{o === 'horizontal' ? '横墙' : '竖墙'}</button>)}
                <kbd>R</kbd>
              </div>
              <select aria-label="合法动作" value="" disabled={busy} onChange={e => { if (e.target.value) void step(JSON.parse(e.target.value)) }}>
                <option value="">或从列表选择合法动作…</option>
                {game.legal_actions.map((a: Obj) => <option key={JSON.stringify(a)} value={JSON.stringify(a)}>{notation(a)}</option>)}
              </select>
            </div>}
            {player && game.status === 'finished' && <label className="pg-listed"><input type="checkbox" checked={game.listed} disabled={busy} onChange={e => void list(e.target.checked)}/>加入公开对局列表</label>}
            <button className="pg-analyze" disabled={busy} onClick={() => inspect(game.revision)}><Microscope aria-hidden="true"/>分析当前局面</button>
          </section>
          <section className="pg-card pg-moves-card">
            <h2>走子记录</h2>
            {rounds.length ? <ol className="pg-moves">{rounds.map((r, i) => <li key={i}><span>{i + 1}</span>
              {r.map(a => <button key={a.ply} className={'pg-move pg-move-p' + a.player + (a.ply === game.actions.length - 1 ? ' pg-move-last' : '')} disabled={busy} onClick={() => inspect(a.ply)}>{notation(a)}</button>)}</li>)}</ol>
              : <p className="pg-note">还没有走子</p>}
          </section>
          <details className="pg-card pg-identities"><summary>对局双方</summary><dl>{game.identities.map((a: Obj, i: number) => <React.Fragment key={i}>
            <dt>P{i + 1}</dt><dd>{a.name} · {kind(a)} · {a.kind === 'human' ? '人类玩家' : agentVersion(a)}<small className="aw-hash">{a.actual_sha256 ?? ''}</small></dd></React.Fragment>)}</dl></details>
        </>}
      </aside>
    </div>
  </div>
}
