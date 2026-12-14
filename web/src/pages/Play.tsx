import { useState } from 'react'
import { Link, useLoaderData, useNavigate, useSearchParams, type LoaderFunctionArgs } from 'react-router-dom'
import { get, post, type GameList, type Match, type Opponent } from '../api'
import { time } from '../text'
import { ENDING, resultOf } from '../ui/moves'
import { Page } from '../ui/parts'

export async function loader({ request: { signal } }: LoaderFunctionArgs) {
  const [opponents, recent] = await Promise.all([get<Opponent[]>('play/opponents', signal), get<GameList>('games?people=true', signal)])
  return { opponents, recent }
}

const GROUPS = [
  ['无搜索模型（策略网络直接落子）', (o: Opponent) => o.kind === 'model' && !o.search],
  ['带搜索模型', (o: Opponent) => o.kind === 'model' && !!o.search],
  ['固定程序', (o: Opponent) => o.kind !== 'model'],
] as const

export const label = (o: Opponent) => `${o.name}${o.elo === null ? ' · 未定级' : ` · Elo ${Math.round(o.elo)}`}`

export function Component() {
  const { opponents, recent } = useLoaderData() as Awaited<ReturnType<typeof loader>>
  const [params] = useSearchParams(), navigate = useNavigate()
  const asked = Number(params.get('opponent')), first = opponents.find(GROUPS[0][1]) ?? opponents[0]
  const [opponent, setOpponent] = useState(opponents.some(o => o.id === asked) ? asked : first?.id)
  const [seat, setSeat] = useState<1 | 2>(params.get('seat') === '2' ? 2 : 1)
  const [state, setState] = useState<'idle' | 'starting' | string>('idle')
  const chosen = opponents.find(o => o.id === opponent)

  async function start() {
    setState('starting')
    try {
      const match = await post<Match>('play', { opponent, seat })
      navigate(`/play/${match.id}`)
    } catch (error) { setState(`开局失败：${error instanceof Error ? error.message : '原因未知'}`) }
  }

  return (
    <Page title="对战">
      {opponents.length ? <form className="card setup" onSubmit={e => { e.preventDefault(); void start() }}>
        <label>对手 <select value={opponent} onChange={e => setOpponent(Number(e.target.value))}>
          {GROUPS.map(([title, test]) => <optgroup key={title} label={title}>{opponents.filter(test).map(o => <option key={o.id} value={o.id}>{label(o)}</option>)}</optgroup>)}
        </select></label>
        <fieldset><legend>执子</legend>
          {([1, 2] as const).map(s => <label key={s}><input type="radio" name="seat" checked={seat === s} onChange={() => setSeat(s)} />{s === 1 ? '先手（从 e1 出发，先走）' : '后手（从 e9 出发）'}</label>)}
        </fieldset>
        <p className="muted">{chosen && (chosen.search ? `${chosen.name} 每步搜索 ${chosen.simulations} 次，在服务器 CPU 上每步可能需要数秒。` : chosen.kind === 'model' ? `${chosen.name} 直接按策略网络的最高分落子，不搜索。` : `${chosen.name} 是固定算法。`)}
          对手的着法与评测中完全一致；悔棋会记录在对局中。</p>
        <p><button className="go" disabled={state === 'starting' || opponent === undefined}>{state === 'starting' ? (seat === 2 ? '对手思考第一手…' : '开局中…') : '开始对局'}</button>
          {state !== 'idle' && state !== 'starting' && <span className="error"> {state}</span>}</p>
      </form> : <p>没有可对战的选手：模型文件不在本机。</p>}
      <h2>最近对局</h2>
      {recent.games.length ? <table className="games"><tbody>{recent.games.slice(0, 12).map(g => <tr key={g.id}>
        <td><Link to={`/games/${g.id}`}>{g.players.map(p => p.name).join(' 对 ')}</Link></td><td>{resultOf(g)} · {ENDING[g.ending] ?? g.ending}</td><td className="figure">{g.plies} 手</td><td>{time(g.played)}</td>
      </tr>)}</tbody></table> : <p className="muted">还没有 10 手以上的对局。</p>}
      <p className="muted">全部对局与评审见 <Link to="/games?people=true">复盘</Link>。</p>
    </Page>
  )
}
