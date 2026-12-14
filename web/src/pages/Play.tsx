import { useState } from 'react'
import { Link, useLoaderData, useNavigate, useSearchParams, type LoaderFunctionArgs } from 'react-router-dom'
import { get, post, type GameList, type Match, type Opponent } from '../api'
import { time } from '../text'
import { ENDING, resultOf } from '../ui/moves'
import { Page } from '../ui/parts'
import { t } from '../lang'

export async function loader({ request: { signal } }: LoaderFunctionArgs) {
  const [opponents, recent] = await Promise.all([get<Opponent[]>('play/opponents', signal), get<GameList>('games?people=true', signal)])
  return { opponents, recent }
}

const GROUPS = [
  [t('无搜索模型（策略网络直接落子）', 'Models without search (the policy network plays directly)'), (o: Opponent) => o.kind === 'model' && !o.search],
  [t('带搜索模型', 'Models with search'), (o: Opponent) => o.kind === 'model' && !!o.search],
  [t('固定程序', 'Fixed programs'), (o: Opponent) => o.kind !== 'model'],
] as const

export const label = (o: Opponent) => `${o.name}${o.elo === null ? t(' · 未定级', ' · unrated') : ` · Elo ${Math.round(o.elo)}`}`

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
    } catch (error) { setState(t(`开局失败：${error instanceof Error ? error.message : '原因未知'}`, `Could not start the game: ${error instanceof Error ? error.message : 'unknown cause'}`)) }
  }

  return (
    <Page title={t('对战', 'Play')}>
      {opponents.length ? <form className="card setup" onSubmit={e => { e.preventDefault(); void start() }}>
        <label>{t('对手', 'Opponent')} <select value={opponent} onChange={e => setOpponent(Number(e.target.value))}>
          {GROUPS.map(([title, test]) => <optgroup key={title} label={title}>{opponents.filter(test).map(o => <option key={o.id} value={o.id}>{label(o)}</option>)}</optgroup>)}
        </select></label>
        <fieldset><legend>{t('执子', 'Your side')}</legend>
          {([1, 2] as const).map(s => <label key={s}><input type="radio" name="seat" checked={seat === s} onChange={() => setSeat(s)} />{s === 1 ? t('先手（从 e1 出发，先走）', 'First player (starts on e1, moves first)') : t('后手（从 e9 出发）', 'Second player (starts on e9)')}</label>)}
        </fieldset>
        <p className="muted">{chosen && (chosen.search ? t(`${chosen.name} 每步搜索 ${chosen.simulations} 次，在服务器 CPU 上每步可能需要数秒。`, `${chosen.name} runs ${chosen.simulations} simulations per move; on the server CPU a move may take several seconds. `) : chosen.kind === 'model' ? t(`${chosen.name} 直接按策略网络的最高分落子，不搜索。`, `${chosen.name} plays the policy network’s highest-scoring move, without search. `) : t(`${chosen.name} 是固定算法。`, `${chosen.name} is a fixed algorithm. `))}
          {t('对手的着法与评测中完全一致；悔棋会记录在对局中。', 'The opponent moves exactly as in the evaluations; moves taken back are recorded with the game.')}</p>
        <p><button className="go" disabled={state === 'starting' || opponent === undefined}>{state === 'starting' ? (seat === 2 ? t('对手思考第一手…', 'The opponent is thinking about its first move…') : t('开局中…', 'Starting…')) : t('开始对局', 'Start the game')}</button>
          {state !== 'idle' && state !== 'starting' && <span className="error"> {state}</span>}</p>
      </form> : <p>{t('没有可对战的选手：模型文件不在本机。', 'No player to play against: the model files are not on this machine.')}</p>}
      <h2>{t('最近对局', 'Recent games')}</h2>
      {recent.games.length ? <table className="games"><tbody>{recent.games.slice(0, 12).map(g => <tr key={g.id}>
        <td><Link to={`/games/${g.id}`}>{g.players.map(p => p.name).join(t(' 对 ', ' vs '))}</Link></td><td>{resultOf(g)} · {ENDING[g.ending] ?? g.ending}</td><td className="figure">{t(`${g.plies} 手`, `${g.plies} moves`)}</td><td>{time(g.played)}</td>
      </tr>)}</tbody></table> : <p className="muted">{t('还没有 10 手以上的对局。', 'No games of 10 moves or more yet.')}</p>}
      <p className="muted">{t('全部对局与评审见 ', 'All games and their reviews are under ')}<Link to="/games?people=true">{t('复盘', 'Review')}</Link>{t('。', '.')}</p>
    </Page>
  )
}
