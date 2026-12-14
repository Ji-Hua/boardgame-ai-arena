import { Link, useLoaderData, useSearchParams, type LoaderFunctionArgs } from 'react-router-dom'
import { get, type GameLine, type GameList, type GamePlayer, type PlayerLine } from '../api'
import { count, time } from '../text'
import { ENDING, resultOf } from '../ui/moves'
import { Page } from '../ui/parts'
import { t } from '../lang'

const FILTERS = ['model', 'player', 'opponent', 'evaluation', 'result', 'page']

export async function loader({ request: { signal, url } }: LoaderFunctionArgs) {
  const asked = new URL(url).searchParams, people = asked.has('people'), query = new URLSearchParams(people ? { people: 'true' } : FILTERS.flatMap(k => (asked.get(k) ? [[k, asked.get(k)!]] : [])))
  const [list, players] = await Promise.all([get<GameList>(`games${query.size ? `?${query}` : ''}`, signal), get<PlayerLine[]>('players', signal)])
  return { list, players }
}

const GROUPS: [string, (p: PlayerLine) => boolean][] = [[t('固定对手', 'Fixed opponents'), p => p.kind !== 'model'], [t('模型 · 无搜索', 'Models · no search'), p => p.kind === 'model' && !p.search], [t('模型 · PUCT', 'Models · PUCT'), p => p.search === 'puct'], [t('模型 · Gumbel', 'Models · Gumbel'), p => p.search === 'gumbel']]

function Choice({ label, players, value, onChange }: { label: string; players: PlayerLine[]; value: string; onChange: (id: string) => void }) {
  return <label>{label} <select value={value} onChange={e => onChange(e.target.value)}><option value="">{t('不限', 'Any')}</option>
    {GROUPS.map(([name, test]) => <optgroup key={name} label={name}>{players.filter(test).map(p => <option key={p.id} value={p.id}>{p.name}{p.elo !== null ? t(`（Elo ${Math.round(p.elo)}）`, ` (Elo ${Math.round(p.elo)})`) : ''}</option>)}</optgroup>)}</select></label>
}

const OUTCOME = t({ win: '胜', draw: '和', loss: '负' }, { win: 'W', draw: 'D', loss: 'L' })

export function Component() {
  const { list, players } = useLoaderData() as Awaited<ReturnType<typeof loader>>, [params, setParams] = useSearchParams(), people = params.has('people')
  const set = (changes: Record<string, string | null>) => setParams(p => { p.delete('page'); for (const [k, v] of Object.entries(changes)) if (v) p.set(k, v); else p.delete(k); return p })
  const model = params.get('model'), named = model && players.find(p => p.model?.startsWith(model) && !p.search)?.name || model?.slice(0, 8), relative = Boolean(model || params.get('player'))
  const all = Object.values(list.counts).reduce((a, b) => a + b, 0), evaluation = params.get('evaluation')
  return (
    <Page title={t('复盘', 'Review')} aside={<div className="bar switch" role="group" aria-label={t('对局来源', 'Source of the games')}><button aria-pressed={!people} onClick={() => setParams({})}>{t('评测对局', 'Evaluation games')}</button><button aria-pressed={people} onClick={() => setParams({ people: '1' })}>{t('对战页对局', 'Games on the play page')}</button></div>}>
      <p className="about">{t('逐手回放棋谱，并由评审模型评估全部局面：胜率曲线、失误位置及候选着法。', 'Replay a game move by move, with every position assessed by the judge model: the chance-to-win curve, where the mistakes were, and the candidate moves.')}</p>
      {!people && <>
        <div className="bar filters">
          {model ? <span className="pick">{t(`模型 ${named}（全部推理方式）`, `Model ${named} (all ways of playing)`)}<button className="plain" onClick={() => set({ model: null, result: null })}>{t('清除', 'Clear')}</button></span>
            : <Choice label={t('棋手', 'Player')} players={players} value={params.get('player') ?? ''} onChange={id => set({ player: id, ...(id ? {} : { result: null }) })} />}
          <Choice label={t('对手', 'Opponent')} players={players} value={params.get('opponent') ?? ''} onChange={id => set({ opponent: id })} />
          {evaluation && <span className="pick">{t('评测', 'Evaluation')} {list.games[0]?.evaluation?.name ?? evaluation} <button className="plain" onClick={() => set({ evaluation: null })}>{t('清除', 'Clear')}</button></span>}
        </div>
        {relative && <div className="bar switch" role="group" aria-label={t('结果', 'Result')}>{([['', t('全部', 'All'), all], ['win', t('胜', 'Won'), list.counts.win ?? 0], ['loss', t('负', 'Lost'), list.counts.loss ?? 0], ['draw', t('和', 'Drawn'), list.counts.draw ?? 0]] as const).map(([id, name, n]) =>
          <button key={id} aria-pressed={(params.get('result') ?? '') === id} onClick={() => set({ result: id || null })}>{name} {count(n)}</button>)}</div>}
      </>}
      {list.games.length ? <table className="games"><thead><tr><th>{t('对局', 'Game')}</th><th>{t('先手', 'First player')}</th><th>{t('后手', 'Second player')}</th><th>{t('结果', 'Result')}</th><th>{t('手数', 'Moves')}</th>{!people && <th>{t('开局', 'Opening')}</th>}<th>{people ? t('时间', 'Time') : t('评测', 'Evaluation')}</th><th>{t('诊断', 'Diagnosis')}</th></tr></thead>
        <tbody>{list.games.map(g => <Row key={g.id} game={g} people={people} />)}</tbody></table> : <p className="muted">{t('没有符合条件的对局。', 'No games match.')}</p>}
      {list.pages > 1 && <nav className="bar pages" aria-label={t('分页', 'Pages')}><button disabled={list.page <= 1} onClick={() => set({ page: String(list.page - 1) })}>{t('上一页', 'Previous')}</button><span className="figure">{t(`第 ${list.page} / ${count(list.pages)} 页，共 ${count(list.total)} 局`, `Page ${list.page} of ${count(list.pages)}, ${count(list.total)} games`)}</span><button disabled={list.page >= list.pages} onClick={() => set({ page: String(list.page + 1) })}>{t('下一页', 'Next')}</button></nav>}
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
      <td className="whole"><Link to={path}>{g.worst !== null ? t(`最大失误：第 ${g.worst + 1} 手`, `Biggest mistake: move ${g.worst + 1}`) : g.reviewed ? t('已分析', 'Reviewed') : t('查看', 'Open')}</Link></td></tr>
  )
}
