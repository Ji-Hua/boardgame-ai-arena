import {useState} from 'react'
import {Link} from 'react-router-dom'
import {EvalReplayBoard} from '../../components/EvalReplayBoard'
import {positionBoard, type Position} from '../../lab'
import {type Obj, enc, fmt, pct, notation} from './shared'

const BUCKET_COLORS=['var(--good)','var(--accent)','var(--text-muted)','var(--warn)','var(--bad, #c0392b)']
const KIND:Record<string,string>={pawn:'参照走子',wall:'参照放墙',wall_gain_ge2:'参照放墙且路径收益 ≥ 2'}

function Bar({value,title}:{value:number|null|undefined;title?:string}){
 return <span className="pf-bar" title={title} aria-hidden="true"><i style={{width:`${Math.max(0,Math.min(100,100*(value??0))).toFixed(1)}%`}}/></span>
}
function RankStack({hist,buckets}:{hist:Record<string,number>;buckets:string[]}){
 const total=buckets.reduce((s,b)=>s+(hist[b]??0),0)||1
 return <span className="pd-stack" role="img" aria-label={'排名分布 '+buckets.map(b=>`${b}: ${hist[b]??0}`).join('，')}>{buckets.map((b,i)=><i key={b} title={`第 ${b} 名：${hist[b]??0}（${pct((hist[b]??0)/total)}）`} style={{width:`${(100*(hist[b]??0)/total).toFixed(2)}%`,background:BUCKET_COLORS[i]}}/>)}</span>
}

/** Rendered from play-diagnosis.json of a diagnose_play Job. */
export function PlayDiagnosis({report}:{report:Obj}){
 const reference:string=report.reference
 const agents:string[]=report.agents
 const usage:Obj[]=report.wall_usage??[]
 const [example,setExample]=useState(0)
 const ex:Obj|undefined=report.examples?.[example]
 const ordered=agents.flatMap(a=>usage.filter(u=>u.agent===a).sort((x,y)=>Number(x.is_reference)-Number(y.is_reference)))
 return <div className="pd">
  <p className="pf-prereq">参照对手 <b>{reference}</b> · 来源 {report.sources.map((s:Obj,i:number)=><span key={s.run}>{i?'、':''}<Link to={'/jobs/'+enc(s.run)}>{s.run}</Link></span>)} · 去重后局面：参照方 {report.positions.reference}，候选方 {report.positions.candidate}。所有局面都由 Rust 引擎按记录重放，路径长度来自引擎。</p>

  <h2>1. 放墙：频率、效果与剩余</h2>
  <p className="aw-note">路径收益 = 放墙后对手最短路径增加量 − 自己最短路径增加量。每组两行：候选自己，以及同一批对局里的 {reference}。</p>
  <div className="aw-table"><table><thead><tr><th>对局 · 执行方</th><th>局数</th><th>分胜负胜率</th><th>放墙比例</th>{report.phases.map((p:string)=><th key={p}>第 {p} 步</th>)}<th>平均路径收益</th><th>收益 ≥ 2</th><th>无效墙（≤ 0）</th><th>输时剩墙</th><th>赢时剩墙</th></tr></thead>
  <tbody>{ordered.map((u:Obj)=><tr key={u.agent+'|'+u.side} className={u.is_reference?'pd-ref':undefined}>
   <td>{u.is_reference?<><small>对 {u.agent}</small>{u.side}</>:<b>{u.side}</b>}</td><td>{u.games}</td><td>{pct(u.decisive_win_rate)}</td>
   <td>{pct(u.wall_rate)}<Bar value={u.wall_rate}/></td>
   {u.by_phase.map((p:Obj)=><td key={p.phase}>{pct(p.wall_rate)}<small>{p.actions} 步</small></td>)}
   <td>{fmt(u.wall_gain.mean)}<small>{u.wall_gain.walls} 堵墙</small></td><td>{pct(u.wall_gain.share_ge2)}</td><td>{pct(u.wall_gain.share_le0)}</td>
   <td>{fmt(u.walls_left_when_losing,1)}</td><td>{fmt(u.walls_left_when_winning,1)}</td></tr>)}</tbody></table></div>

  <h2>2. 网络先验把 {reference} 的实际走法排在第几</h2>
  <p className="aw-note">在 {reference} 实际面对的局面上，按各网络的合法动作概率排序。搜索只会深入先验靠前的少数走法，排名靠后的走法很难被搜到。</p>
  <div className="pd-legend">{report.rank_buckets.map((b:string,i:number)=><span key={b}><i style={{background:BUCKET_COLORS[i]}}/>第 {b} 名</span>)}</div>
  {report.prior.map((m:Obj)=><section key={m.model} className="pd-model"><h3>{m.model}{report.model_sha256?.[m.model]&&<Link to={'/models/'+report.model_sha256[m.model]}><small> {String(report.model_sha256[m.model]).slice(0,12)}</small></Link>}</h3>
   <div className="aw-table"><table><thead><tr><th>局面类型</th><th>局面</th><th>排第 1</th><th>前 3</th><th>中位排名</th><th>排名分布</th></tr></thead><tbody>
   {[{label:'全部',row:m},...m.by_kind.map((k:Obj)=>({label:KIND[k.kind]??k.kind,row:k})),...m.by_phase.map((p:Obj)=>({label:`第 ${p.phase} 步`,row:p}))].map(({label,row})=><tr key={label}>
    <td>{label}</td><td>{row.positions}</td><td>{pct(row.top1)}</td><td>{pct(row.top3)}</td><td>{row.median_rank??'—'}</td><td className="pd-stack-cell"><RankStack hist={row.rank_histogram} buckets={report.rank_buckets}/></td></tr>)}
   </tbody></table></div></section>)}

  <h2>3. 换成 {reference} 会怎么走</h2>
  <p className="aw-note">在候选自己行棋的局面上重算 {reference} 的选择（每个候选按记录顺序等间隔抽样）。「A→B」表示 {reference} 会走 A 类、候选实际走了 B 类。</p>
  <div className="aw-table"><table><thead><tr><th>候选</th><th>局面</th><th>完全一致</th><th>输局中一致</th><th>其他局一致</th><th>走子→走子</th><th>走子→放墙</th><th>放墙→走子</th><th>放墙→放墙</th><th>{reference} 建议墙的路径收益</th></tr></thead>
  <tbody>{report.choices.map((c:Obj)=><tr key={c.agent}><td>{c.agent}<small>每 {c.sampled_every} 个取 1</small></td><td>{c.positions}</td><td>{pct(c.agreement)}</td><td>{pct(c.agreement_in_lost_games)}</td><td>{pct(c.agreement_in_other_games)}</td>
   {['pawn->pawn','pawn->wall','wall->pawn','wall->wall'].map(k=><td key={k} className={k==='wall->pawn'?'pd-hot':undefined}>{c.confusion[k]}<small>{pct(c.confusion[k]/(c.positions||1))}</small></td>)}
   <td>{fmt(c.reference_wall_gain_mean)}</td></tr>)}</tbody></table></div>

  <h2>4. 样例：{reference} 放下的关键墙，网络排在第 10 名以后</h2>
  {ex?<div className="pd-example">
   <div className="aw-toolbar"><button disabled={example===0} onClick={()=>setExample(i=>i-1)}>上一个</button><span>{example+1} / {report.examples.length}</span><button disabled={example+1>=report.examples.length} onClick={()=>setExample(i=>i+1)}>下一个</button></div>
   <div className="aw-replay"><section><ExampleBoard ex={ex}/></section>
   <section className="aw-panel"><dl><dt>网络</dt><dd>{ex.model}</dd><dt>对局</dt><dd>{reference} 对 {ex.faced} · 第 {ex.ply+1} 手</dd><dt>{reference} 实际</dt><dd><b>{notation(ex.reference_action)}</b>（P{ex.reference_action.player}，图中高亮）</dd><dt>路径收益</dt><dd>+{ex.gain}</dd><dt>网络排名</dt><dd>第 {ex.rank} 名 · 概率 {pct(ex.probability)}</dd><dt>网络前三</dt><dd>{ex.model_top.map((a:Obj)=>notation(a)).join('、')}</dd></dl></section></div>
  </div>:<p>没有符合条件的样例</p>}
 </div>
}

function ExampleBoard({ex}:{ex:Obj}){
 const action=ex.reference_action
 const position:Position={...ex.position,walls:[...ex.position.walls,{x:action.target[0],y:action.target[1],orientation:action.type}]}
 const board={...positionBoard(position),wall_owners:{[`${action.type}:${action.target[0]}:${action.target[1]}`]:action.player}}
 return <EvalReplayBoard state={board} size={420} lastActionType={action.type==='horizontal'?'hwall':'vwall'} lastActionX={action.target[0]} lastActionY={action.target[1]} lastActionPlayer={action.player===1?'P1':'P2'}/>
}
