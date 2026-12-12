import {Link, useSearchParams} from 'react-router-dom'
import {type Obj, enc, fmt, route, Tag, agentVersion, useData, ErrorBox} from './shared'
import {agentTitle, TIERS} from './Play'

/** Unified ladder (one rating per distinct Agent on one scale, grouped in strength tiers) and, for the record,
 * the per-season tables whose ratings are only comparable inside their season. */
export function Ladder({season,roster,seasons}:{season:string;roster:Obj;seasons:Obj[]}){
 const [params,setParams]=useSearchParams();const view=params.get('view')??'unified';const q=params.get('q')??''
 function update(k:string,v:string){const p=new URLSearchParams(params);p.set(k,v);setParams(p)}
 const tabs=<div className="aw-tabs" role="tablist" aria-label="天梯视图">{[['unified','统一天梯'],['season','历史评测批次']].map(([id,label])=><button key={id} role="tab" aria-selected={view===id} onClick={()=>update('view',id)}>{label}</button>)}</div>
 return <><div className="aw-toolbar"><h1>天梯榜</h1>{tabs}</div>{view==='unified'?<Unified q={q} update={update}/>:<Seasonal season={season} roster={roster} seasons={seasons} q={q} update={update}/>}</>
}

function Unified({q,update}:{q:string;update:(k:string,v:string)=>void}){
 const board=useData('/ladder')
 if(board.error)return <ErrorBox text={board.error}/>
 if(!board.data)return <p role="status">加载统一天梯…</p>
 const d=board.data,tiers:Obj[]=d.tiers?.length?d.tiers:TIERS
 const match=(a:Obj)=>!q||[agentTitle(a),a.name,...(a.aliases??[]),a.model?.detail??'',a.sha256??''].join(' ').toLowerCase().includes(q.toLowerCase())
 const groups:Obj[]=[...tiers.map(t=>({...t,rows:d.agents.filter((a:Obj)=>a.tier?.id===t.id&&match(a))})),{id:'unrated',label:'未评级（未与锚点对局）',min:null,rows:d.agents.filter((a:Obj)=>!a.tier&&match(a))}].filter(g=>g.rows.length)
 return <>
  <div className="aw-toolbar"><input aria-label="搜索 Agent" placeholder="模型 / 训练方案 / SHA" value={q} onChange={e=>update('q',e.target.value)}/><small>{d.mode==='calibrated'?'统一校准':'临时：旧评测合并'} · {d.agents.length} 个 Agent · {d.anchor?.name} = {d.anchor?.elo}</small></div>
  {d.mode!=='calibrated'&&<p className="aw-note">统一校准尚未完成：下表把所有旧评测批次的对局合并拟合，只作临时参考。</p>}
  <details className="aw-note"><summary>评分说明</summary><p>{d.rating}</p><p>{d.warning}</p></details>
  {groups.map(g=><section key={g.id} className={'pg-tier pg-tier-'+g.id}><h3>{g.label}<small>{g.min!=null?`Elo ≥ ${g.min}`:''}</small></h3>
   <div className="aw-table aw-ladder-table"><table><thead><tr><th>#</th><th>Agent</th><th>训练时间</th><th>Elo</th><th>胜 / 平 / 负</th><th></th></tr></thead><tbody>
    {g.rows.map((a:Obj)=><tr key={a.key}><td>{a.rank??'—'}</td>
     <td>{a.sha256?<Link to={'/models/'+a.sha256}>{agentTitle(a)}</Link>:agentTitle(a)}<small>{[a.name,...(a.aliases??[]).filter((x:string)=>x!==a.name)].join(' / ')}{a.sha256?' · '+a.sha256.slice(0,12):''}</small></td>
     <td>{a.model?.created_at?String(a.model.created_at).slice(0,10):'—'}</td>
     <td>{fmt(a.elo,0)}{typeof a.ci95==='number'&&<small>±{Math.round(a.ci95)}</small>}</td>
     <td>{a.games?`${a.wins} / ${a.draws} / ${a.losses}`:'—'}</td>
     <td>{a.playable&&<Link to={route('/play',a.season,{opponent:a.id,os:a.season})}>对战</Link>}</td></tr>)}
   </tbody></table></div></section>)}
  {!groups.length&&<p>没有匹配的 Agent</p>}
 </>
}

function Seasonal({season,roster,seasons,q,update}:{season:string;roster:Obj;seasons:Obj[];q:string;update:(k:string,v:string)=>void}){
 const [params,setParams]=useSearchParams();const type=params.get('type')??'all'
 const rows=[...roster.agents].sort((a,b)=>(a.ranking?.rank??Infinity)-(b.ranking?.rank??Infinity)).filter(a=>(type==='all'||a.kind===type)&&[a.name,a.id,a.sha256??''].join(' ').toLowerCase().includes(q.toLowerCase()))
 return <><div className="aw-toolbar"><label>评测批次<select aria-label="评测批次" value={season} onChange={e=>{const p=new URLSearchParams(params);p.set('season',e.target.value);setParams(p)}}>{seasons.map(s=><option key={s.id} value={s.id}>{s.id}{s.gate?` · 门槛 ${s.gate}`:''}</option>)}</select></label><Link to={route('/training',season)}>训练记录</Link><label>类型<select aria-label="Agent 类型" value={type} onChange={e=>update('type',e.target.value)}><option value="all">全部</option><option value="neural">神经网络</option><option value="heuristic">启发式</option><option value="random">随机</option></select></label><input aria-label="搜索 Agent" placeholder="名称 / SHA" value={q} onChange={e=>update('q',e.target.value)}/><small>{roster.protocol} · {rows.length} Agent</small></div>
 <p className="aw-note">历史记录：每个批次单独拟合 Elo、锚点各不相同，分数只能在同一批次内比较。</p>
 {roster.warning&&<details className="aw-note"><summary>排名适用范围</summary>{roster.warning}<p>{roster.rating}</p></details>}
 <div className="aw-table aw-ladder-table"><table><thead><tr><th>#</th><th>Agent / 版本</th><th>类型</th><th>批次内 Elo</th><th>胜 / 平 / 负</th><th></th></tr></thead><tbody>{rows.map(a=><tr key={a.id}><td>{a.ranking?.rank??'—'}</td><td><Link to={route('/agents/'+enc(a.id),season)}>{a.name}</Link><small>{agentVersion(a)}</small></td><td><Tag agent={a}/></td><td>{fmt(a.ranking?.elo,0)}</td><td>{a.ranking?`${a.ranking.wins} / ${a.ranking.draws} / ${a.ranking.losses}`:'—'}</td><td><Link to={route('/play',season,{opponent:a.id,os:season})}>对战</Link></td></tr>)}</tbody></table></div>{rows.length===0&&<p>没有匹配的 Agent</p>}</>
}
