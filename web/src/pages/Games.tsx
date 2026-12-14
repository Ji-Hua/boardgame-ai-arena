import { Link, useLoaderData, useSearchParams, type LoaderFunctionArgs } from 'react-router-dom'
import { get, type GameLine, type GameList, type GamePlayer, type PlayerLine } from '../api'
import { count, time } from '../text'
import { ENDING, resultOf } from '../ui/moves'
import { Page } from '../ui/parts'

const FILTERS = ['model', 'player', 'opponent', 'evaluation', 'result', 'page']

export async function loader({ request: { signal, url } }: LoaderFunctionArgs) {
  const asked = new URL(url).searchParams, people = asked.has('people'), query = new URLSearchParams(people ? { people: 'true' } : FILTERS.flatMap(k => (asked.get(k) ? [[k, asked.get(k)!]] : [])))
  const [list, players] = await Promise.all([get<GameList>(`games${query.size ? `?${query}` : ''}`, signal), get<PlayerLine[]>('players', signal)])
  return { list, players }
}

const GROUPS: [string, (p: PlayerLine) => boolean][] = [['固定对手', p => p.kind !== 'model'], ['模型 · 无搜索', p => p.kind === 'model' && !p.search], ['模型 · PUCT', p => p.search === 'puct'], ['模型 · Gumbel', p => p.search === 'gumbel']]

function Choice({ label, players, value, onChange }: { label: string; players: PlayerLine[]; value: string; onChange: (id: string) => void }) {
  return <label>{label} <select value={value} onChange={e => onChange(e.target.value)}><option value="">不限</option>
    {GROUPS.map(([name, test]) => <optgroup key={name} label={name}>{players.filter(test).map(p => <option key={p.id} value={p.id}>{p.name}{p.elo !== null ? `（Elo ${Math.round(p.elo)}）` : ''}</option>)}</optgroup>)}</select></label>
}

const OUTCOME = { win: '胜', draw: '和', loss: '负' } as const

export function Component() {
  const { list, players } = useLoaderData() as Awaited<ReturnType<typeof loader>>, [params, setParams] = useSearchParams(), people = params.has('people')
  const set = (changes: Record<string, string | null>) => setParams(p => { p.delete('page'); for (const [k, v] of Object.entries(changes)) if (v) p.set(k, v); else p.delete(k); return p })
  const model = params.get('model'), named = model && players.find(p => p.model?.startsWith(model) && !p.search)?.name || model?.slice(0, 8), relative = Boolean(model || params.get('player'))
  const all = Object.values(list.counts).reduce((a, b) => a + b, 0), evaluation = params.get('evaluation')
  return (
    <Page title="复盘" aside={<div className="bar switch" role="group" aria-label="对局来源"><button aria-pressed={!people} onClick={() => setParams({})}>评测对局</button><button aria-pressed={people} onClick={() => setParams({ people: '1' })}>对战页对局</button></div>}>
      <p className="about">逐手回放棋谱，并由评审模型评估全部局面：胜率曲线、失误位置及候选着法。</p>
      {!people && <>
        <div className="bar filters">
          {model ? <span className="pick">模型 {named}（全部推理方式）<button className="plain" onClick={() => set({ model: null, result: null })}>清除</button></span>
            : <Choice label="棋手" players={players} value={params.get('player') ?? ''} onChange={id => set({ player: id, ...(id ? {} : { result: null }) })} />}
          <Choice label="对手" players={players} value={params.get('opponent') ?? ''} onChange={id => set({ opponent: id })} />
          {evaluation && <span className="pick">评测 {list.games[0]?.evaluation?.name ?? evaluation} <button className="plain" onClick={() => set({ evaluation: null })}>清除</button></span>}
        </div>
        {relative && <div className="bar switch" role="group" aria-label="结果">{([['', '全部', all], ['win', '胜', list.counts.win ?? 0], ['loss', '负', list.counts.loss ?? 0], ['draw', '和', list.counts.draw ?? 0]] as const).map(([id, name, n]) =>
          <button key={id} aria-pressed={(params.get('result') ?? '') === id} onClick={() => set({ result: id || null })}>{name} {count(n)}</button>)}</div>}
      </>}
      {list.games.length ? <table className="games"><thead><tr><th>对局</th><th>先手</th><th>后手</th><th>结果</th><th>手数</th>{!people && <th>开局</th>}<th>{people ? '时间' : '评测'}</th><th>诊断</th></tr></thead>
        <tbody>{list.games.map(g => <Row key={g.id} game={g} people={people} />)}</tbody></table> : <p className="muted">没有符合条件的对局。</p>}
      {list.pages > 1 && <nav className="bar pages" aria-label="分页"><button disabled={list.page <= 1} onClick={() => set({ page: String(list.page - 1) })}>上一页</button><span className="figure">第 {list.page} / {count(list.pages)} 页，共 {count(list.total)} 局</span><button disabled={list.page >= list.pages} onClick={() => set({ page: String(list.page + 1) })}>下一页</button></nav>}
    </Page>
  )
}

const Name = ({ player, won, seat }: { player: GamePlayer; won: boolean; seat: 1 | 2 }) => {
  const [name, how] = player.name.split(' · ')
  return <td className={won ? 'won' : ''}><i className={`p${seat}`} />{name}{how && <small>{how}</small>}</td>
}

function Row({ game: g, people }: { game: GameLine; people: boolean }) {
  const path = `/games/${g.id}${g.worst !== null ? `?move=${g.worst + 1}` : ''}`
  return (
    <tr><td><Link to={path}>{people ? g.id.slice(5, 13) : `#${g.id}`}</Link></td><Name player={g.players[0]} won={g.winner === 1} seat={1} /><Name player={g.players[1]} won={g.winner === 2} seat={2} />
      <td className="whole">{g.outcome ? <span className={`outcome ${g.outcome}`}>{OUTCOME[g.outcome]}</span> : resultOf(g)}{g.ending !== 'goal' && <small>{ENDING[g.ending] ?? g.ending}</small>}</td>
      <td className="figure">{g.plies}</td>{!people && <td className="figure">{g.opening === null ? '—' : `#${g.opening}`}</td>}
      <td>{g.evaluation ? <Link to={`/games?evaluation=${encodeURIComponent(g.evaluation.id)}`}>{g.evaluation.name}</Link> : time(g.played)}</td>
      <td className="whole"><Link to={path}>{g.worst !== null ? `最大失误：第 ${g.worst + 1} 手` : g.reviewed ? '已分析' : '查看'}</Link></td></tr>
  )
}
