import {Link} from 'react-router-dom'
import {type Obj, enc, fmt, pct} from './shared'

function best(rows:Obj[],key:string,low=false){
 const values=rows.map(r=>r[key]).filter((v):v is number=>typeof v==='number')
 return values.length?(low?Math.min(...values):Math.max(...values)):null
}

export function PolicyHeldout({report}:{report:Obj}){
 const rows:Obj[]=report.models??[]
 const cols:[string,string,(v:any)=>string,boolean][]=[
  ['kl','KL',v=>fmt(v,3),true],['cross_entropy','交叉熵',v=>fmt(v,3),true],
  ['top1_agreement','Top-1',pct,false],['top3_agreement','Top-3',pct,false],['top5_agreement','Top-5',pct,false],
  ['wall_top1_agreement','老师放墙 · Top-1',pct,false],['wall_top5_agreement','老师放墙 · Top-5',pct,false]]
 const marks=Object.fromEntries(cols.map(([k,,,low])=>[k,best(rows,k,low)]))
 return <div className="pd">
  <p className="pf-prereq">来源 <Link to={'/jobs/'+enc(report.source)}>{report.source}</Link> 的留出对局（episode % 5 = 0）：{report.games} 局，{report.positions} 个局面{report.teacher?<>；老师 <Link to={'/models/'+report.teacher}>{String(report.teacher).slice(0,12)}</Link></>:null}。目标是老师搜索的访问分布，「老师首选」是访问最多的走法；Top-k 指老师首选落在模型先验前 k 名。粗体为每列最好。</p>
  <div className="aw-table"><table><thead><tr><th>模型</th><th>输入</th>{cols.map(([k,label])=><th key={k}>{label}</th>)}<th>放墙率（模型 / 老师）</th></tr></thead>
  <tbody>{rows.map(r=><tr key={r.name}><td><b>{r.name}</b><small><Link to={'/models/'+r.sha256}>{String(r.sha256).slice(0,12)}</Link></small></td>
   <td>{r.observation_version==='dqn_obs_cnn_v2'?'11 平面（距离图）':'7 平面'}</td>
   {cols.map(([k,,show])=><td key={k}>{r[k]!=null&&r[k]===marks[k]?<b>{show(r[k])}</b>:show(r[k])}</td>)}
   <td>{pct(r.student_wall_rate)} / {pct(r.teacher_wall_rate)}</td></tr>)}</tbody></table></div>
  <p className="aw-note">老师放墙的局面：{rows[0]?.teacher_wall_positions??'—'} 个。同一来源 Job 的学生用这些留出局挑选了最好的一轮，比其他模型略占便宜。</p>
 </div>
}
