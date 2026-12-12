import {useState} from 'react'
import {Link} from 'react-router-dom'
import {type Obj, useV1, request, enc, ErrorBox} from './shared'

export function Projects(){
 const data=useV1('/jobs/projects'),jobs=useV1('/jobs')
 const [id,setId]=useState(''),[title,setTitle]=useState(''),[question,setQuestion]=useState('')
 const [game,setGame]=useState('quoridor'),[token,setToken]=useState(''),[error,setError]=useState(''),[busy,setBusy]=useState(false)
 const games:Obj[]=data.data?.games??[]
 async function create(){
  setBusy(true);setError('')
  try{
   const selected=games.find(g=>g.ref.game_id===game)
   if(!selected)throw new Error('请选择已注册游戏')
   await request('/api/v1/jobs/projects',{method:'POST',headers:{'Content-Type':'application/json','X-Platform-Token':token},body:JSON.stringify({id,title,question,game_ref:selected.ref})})
   setId('');setTitle('');setQuestion('');data.retry()
  }catch(e){setError(String(e))}finally{setBusy(false)}
 }
 const all:Obj[]=jobs.data?.jobs??[]
 return <><div className="aw-toolbar"><h1>研究项目</h1><small>项目 → 实验 → 任务 → 模型：项目固定游戏规则，下面的实验、训练任务和产出模型都归属于它</small></div>
 <ErrorBox text={data.error} retry={data.retry}/>
 {!data.data&&!data.error&&<p role="status">加载项目…</p>}
 {data.data&&<><div className="pf-projects">
 {(data.data.projects as Obj[]).map(p=>{const own=all.filter(j=>j.project_id===p.id);const experiments=new Set(own.map(j=>j.experiment).filter(Boolean));const running=own.filter(j=>['running','queued','preparing'].includes(j.status)).length;const models=own.reduce((n,j)=>n+(j.registered?.length??0),0)
  return <section key={p.id} className="pf-project"><h2>{p.title}</h2><small>{p.id} · {games.find(g=>g.ref.game_id===p.game_ref.game_id)?.title??p.game_ref.game_id} · {p.game_ref.ruleset} v{p.game_ref.version}</small>
  <p>{p.question}</p>
  <div className="aw-metrics"><span>{experiments.size} 个实验</span><span>{own.length} 个任务{running?`（${running} 个进行中）`:''}</span><span>{models} 个注册模型</span></div>
  <div className="aw-toolbar"><Link to={'/jobs?project='+enc(p.id)}>查看任务</Link><Link to="/experiments">查看实验</Link><Link to="/models">查看模型</Link>{games.find(g=>g.ref.game_id===p.game_ref.game_id)?.training_backend?<Link className="button-link" to={'/jobs/new?project='+enc(p.id)}>新建任务</Link>:<small>训练后端尚未接入</small>}</div></section>})}
 </div>
 <details className="pf-new-project"><summary>新建项目</summary><div className="pf-form">
 <label>项目 ID<input aria-label="项目 ID" value={id} onChange={e=>setId(e.target.value)} placeholder="例如 quoridor-ppo-study"/></label>
 <label>标题<input aria-label="项目标题" value={title} onChange={e=>setTitle(e.target.value)}/></label>
 <label>研究问题<textarea aria-label="研究问题" value={question} onChange={e=>setQuestion(e.target.value)}/></label>
 <label>游戏<select aria-label="项目游戏" value={game} onChange={e=>setGame(e.target.value)}>{games.map(g=><option key={g.ref.game_id} value={g.ref.game_id}>{g.title} · {g.ref.ruleset} v{g.ref.version}</option>)}</select></label>
 <label>写入令牌<input aria-label="项目写入令牌" type="password" autoComplete="off" value={token} onChange={e=>setToken(e.target.value)}/></label>
 <ErrorBox text={error}/><button disabled={busy||!id||!title||!question} onClick={()=>void create()}>{busy?'创建中…':'创建项目'}</button>
 </div></details></>}</>
}
