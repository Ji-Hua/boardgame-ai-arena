import React from 'react'
import {afterEach,expect,it,vi} from 'vitest'
import {act,cleanup,fireEvent,render,screen,waitFor} from '@testing-library/react'
import {MemoryRouter,Route,Routes} from 'react-router-dom'
import {JobList,JobNew,JobDetail} from '../src/views/agent/Jobs'
import {JobCompare} from '../src/views/agent/JobCompare'

const commit='c'.repeat(40)
const job={id:'job-1',name:'smoke',entrypoint:'train_dqn',experiment:null,status:'running',created:1761900000,started:1761900000,finished:null,exit_code:null,error:null,cancel_requested:false,registered:[],spec:{entrypoint:'train_dqn',resources:{gpu:true,cpus:6,memory_gb:24,timeout_h:12},source:{ref:'feature/x',commit},image:'img'}}
const reply=(body:unknown,status=200)=>Promise.resolve(new Response(typeof body==='string'?body:JSON.stringify(body),{status}))
function mock(routes:Record<string,(init?:RequestInit)=>unknown>){
 const calls:{url:string;init?:RequestInit}[]=[]
 vi.spyOn(globalThis,'fetch').mockImplementation((input:RequestInfo|URL,init?:RequestInit)=>{const url=String(input);calls.push({url,init});const handler=routes[url];return handler?reply(handler(init) as any):reply({detail:'not mocked'},404)})
 return calls
}
afterEach(()=>{cleanup();vi.restoreAllMocks();vi.unstubAllGlobals();localStorage.clear()})
const at=(path:string)=>render(<MemoryRouter initialEntries={[path]}><Routes><Route path="/jobs" element={<JobList/>}/><Route path="/jobs/new" element={<JobNew/>}/><Route path="/jobs/compare" element={<JobCompare/>}/><Route path="/jobs/:id" element={<JobDetail/>}/></Routes></MemoryRouter>)

it('lists Jobs with status, pinned commit and GPU state',async()=>{
 mock({'/api/v1/jobs':()=>({jobs:[job],counts:{running:1}}),'/api/v1/jobs/system':()=>({gpu:{available:true,gpus:[{name:'RTX',memory_used_mib:100,memory_total_mib:12288,utilization:5}]},writes_enabled:true})})
 at('/jobs')
 expect(await screen.findByRole('link',{name:'smoke'})).toBeTruthy()
 expect(screen.getByText('运行中').className).toContain('running')
 expect(screen.getByText(/GPU · c{8}/)).toBeTruthy()
 expect(await screen.findByText(/RTX · 显存 100\/12288 MiB/)).toBeTruthy()
})

it('submits a templated training Job with the saved token and opens it',async()=>{
 const calls=mock({'/api/v1/jobs/entrypoints':()=>({source_ref:'feature/x',source_commit:commit,image:'img',entrypoints:{train_dqn:{title:'DQN',gpu:true,format:'yaml',templates:['smoke.yaml'],description:'d'},evaluate_checkpoints:{title:'Eval',gpu:false,format:'json',template:{checkpoints:[],opponents:[]},description:'e'}}}),
  '/api/v1/jobs/templates/train_dqn/smoke.yaml':()=>'episodes: 10\n','/api/v1/jobs':()=>({...job,status:'queued'}),'/api/v1/jobs/job-1':()=>({...job,events:[],run_id:'job-1',run_files:[]}),'/api/v1/jobs/job-1/metrics':()=>({metrics:[],evaluations:[]})})
 at('/jobs/new')
 fireEvent.change(await screen.findByLabelText('配置模板'),{target:{value:'smoke.yaml'}})
 await waitFor(()=>expect((screen.getByLabelText('任务配置') as HTMLTextAreaElement).value).toBe('episodes: 10\n'))
 fireEvent.change(screen.getByLabelText('写入令牌'),{target:{value:'secret'}})
 fireEvent.change(screen.getByLabelText('CPU'),{target:{value:'4'}})
 fireEvent.click(screen.getByRole('button',{name:'提交任务'}))
 expect(await screen.findByRole('heading',{name:'smoke'})).toBeTruthy()
 const post=calls.find(c=>c.url==='/api/v1/jobs'&&c.init?.method==='POST')!
 expect((post.init!.headers as Record<string,string>)['X-Platform-Token']).toBe('secret')
 expect(JSON.parse(post.init!.body as string)).toMatchObject({entrypoint:'train_dqn',config:'episodes: 10\n',resources:{cpus:4}})
 expect(localStorage.getItem('quoridor-platform-token')).toBe('secret')
})

it('prefills a gate Job and links a published season',async()=>{
 const sha='a'.repeat(64)
 mock({'/api/v1/jobs/entrypoints':()=>({source_ref:'feature/x',source_commit:commit,image:'img',entrypoints:{run_arena_matrix:{title:'Gate',kind:'evaluate',gpu:false,format:'json',template:{candidates:[],gate:'gate-v1'},description:'g'}}}),
  '/api/v1/jobs/job-2':()=>({...job,id:'job-2',status:'succeeded',events:[],run_id:'job-2',run_files:['arena'],season:'job-2',diagnoses:[]}),'/api/v1/jobs/job-2/metrics':()=>({metrics:[],evaluations:[]})})
 at('/jobs/new?entrypoint=run_arena_matrix&sha='+sha)
 await waitFor(()=>expect(JSON.parse((screen.getByLabelText('任务配置') as HTMLTextAreaElement).value).candidates).toEqual([sha]))
 expect(screen.queryByRole('checkbox')).toBeNull()
 cleanup()
 at('/jobs/job-2')
 expect((await screen.findByRole('link',{name:'天梯评测批次 job-2'})).getAttribute('href')).toBe('/ladder?view=season&season=job-2')
})

it('sends the chosen on_success steps for training Jobs',async()=>{
 const calls=mock({'/api/v1/jobs/entrypoints':()=>({source_ref:'feature/x',source_commit:commit,image:'img',entrypoints:{train_dqn:{title:'DQN',kind:'train',gpu:true,format:'yaml',templates:[],description:'d'}}}),'/api/v1/jobs':()=>({...job,status:'queued'})})
 at('/jobs/new')
 fireEvent.change(await screen.findByLabelText('任务配置'),{target:{value:'episodes: 1\n'}})
 fireEvent.click(screen.getByRole('checkbox',{name:/固定对手评测/}))
 fireEvent.click(screen.getByRole('checkbox',{name:/门槛评测 gate-v1/}))
 fireEvent.click(screen.getByRole('checkbox',{name:/门槛评测 gate-v2/}))
 fireEvent.click(screen.getByRole('button',{name:'提交任务'}))
 await waitFor(()=>expect(calls.some(c=>c.init?.method==='POST')).toBe(true))
 const body=JSON.parse(calls.find(c=>c.init?.method==='POST')!.init!.body as string)
 expect(body.on_success).toEqual(['arena:gate-v2','arena:gate-v1','evaluate'])
 expect(body.follow_up).toBeUndefined()
 expect(body.calibrate).toBeUndefined()  // calibration is on by default; only an opt-out is sent
})

it('lets a training Job opt out of calibration and shows the queued calibration',async()=>{
 const calls=mock({'/api/v1/jobs/entrypoints':()=>({source_ref:'feature/x',source_commit:commit,image:'img',entrypoints:{train_dqn:{title:'DQN',kind:'train',gpu:true,format:'yaml',templates:[],description:'d'}}}),'/api/v1/jobs':()=>({...job,status:'queued'}),
  '/api/v1/jobs/job-1':()=>({...job,status:'succeeded',events:[],run_id:'job-1',run_files:[],checkpoints:[],diagnoses:[],spec:{...job.spec,calibrate:true},follow_ups:[{step:'calibrate',id:'job-3'}]}),
  '/api/v1/jobs/job-1/metrics':()=>({status:'succeeded',metrics:[],alerts:[]})})
 at('/jobs/new')
 fireEvent.change(await screen.findByLabelText('任务配置'),{target:{value:'episodes: 1\n'}})
 const box=screen.getByRole('checkbox',{name:/统一校准 calib-v1/}) as HTMLInputElement
 expect(box.checked).toBe(true)
 fireEvent.click(box)
 fireEvent.click(screen.getByRole('button',{name:'提交任务'}))
 await waitFor(()=>expect(calls.some(c=>c.init?.method==='POST')).toBe(true))
 expect(JSON.parse(calls.find(c=>c.init?.method==='POST')!.init!.body as string).calibrate).toBe(false)
 cleanup();at('/jobs/job-1')
 expect((await screen.findByRole('link',{name:'统一校准 calib-v1'})).getAttribute('href')).toBe('/jobs/job-3')
})

it('links the Jobs queued on success and the parent of a step',async()=>{
 const detail=(over:object)=>({...job,status:'succeeded',events:[],run_id:'job-1',run_files:[],checkpoints:[],diagnoses:[],...over})
 mock({'/api/v1/jobs/job-1':()=>detail({spec:{...job.spec,on_success:['diagnose','arena:gate-v1']},follow_ups:[{step:'diagnose',id:'job-2'},{step:'arena:gate-v1',error:'commit gone'}]}),
  '/api/v1/jobs/job-2':()=>detail({id:'job-2',name:'smoke-diagnose',entrypoint:'diagnose_checkpoint',spec:{...job.spec,parent:{id:'job-1',step:'diagnose'}}}),
  '/api/v1/jobs/job-1/metrics':()=>({status:'succeeded',metrics:[],alerts:[]}),'/api/v1/jobs/job-2/metrics':()=>({status:'succeeded',metrics:[],alerts:[]})})
 at('/jobs/job-1')
 expect((await screen.findByRole('link',{name:'诊断'})).getAttribute('href')).toBe('/jobs/job-2')
 expect(screen.getByText(/门槛评测 gate-v1（未提交：commit gone）/)).toBeTruthy()
 cleanup();at('/jobs/job-2')
 expect((await screen.findByRole('link',{name:'job-1'})).getAttribute('href')).toBe('/jobs/job-1')
 expect(screen.getByText(/成功后自动提交（诊断）/)).toBeTruthy()
})

it('shows the holdout dataset of a collection Job',async()=>{
 const dataset={path:'/data/jobs/runs/job-1/heldout/heldout.pt',sha256:'e'.repeat(64),training_state_keys:{path:'/data/keys.json',sha256:'f'.repeat(64)},
  metadata:{source_game_family:'heldout-11',validation_positions:812,validation_symmetry_groups:812,episodes:200,teacher_depth:2,training_symmetry_groups_excluded:68714,isolation:'fresh source-game family'}}
 mock({'/api/v1/jobs/job-1':()=>({...job,entrypoint:'collect_holdout',status:'succeeded',events:[],run_id:'job-1',run_files:[],checkpoints:[],diagnoses:[],dataset}),
  '/api/v1/jobs/job-1/metrics':()=>({status:'succeeded',metrics:[],alerts:[]})})
 at('/jobs/job-1')
 expect(await screen.findByText(/heldout-11 · 812 个局面/)).toBeTruthy()
 expect(screen.getByText(dataset.path)).toBeTruthy()
 expect(screen.getByText(/已排除训练对称组 68714 个/)).toBeTruthy()
})

it('says which checkpoints a cancelled Job registered',async()=>{
 mock({'/api/v1/jobs/job-1':()=>({...job,status:'cancelled',error:'cancelled',events:[],run_id:'job-1',run_files:[],checkpoints:[],diagnoses:[],registered:['b'.repeat(64)]}),
  '/api/v1/jobs/job-1/metrics':()=>({status:'cancelled',metrics:[],alerts:[]})})
 at('/jobs/job-1')
 expect(await screen.findByText(/取消前已保存的 1 个 checkpoint 已登记/)).toBeTruthy()
 expect(screen.getByRole('link',{name:/模型 bbbbbb/})).toBeTruthy()
})

it('shows holdout agreement, dataset reuse and prefills a holdout evaluation',async()=>{
 const sha='b'.repeat(64),ds='/data/jobs/runs/job-c/heldout/heldout.pt'
 const row={sha256:sha,dataset:ds,dataset_sha256:'e'.repeat(64),positions:400,output_semantics:'policy_logits',strict_action_agreement:0.5612,equivalent_optimal_action_rate:0.7,d1_agreement:0.4,immediate_win_available:20,immediate_win_taken:19,cross_entropy:1.2,source_game_family:'heldout-11'}
 mock({'/api/v1/jobs/job-1':()=>({...job,entrypoint:'evaluate_holdout',status:'succeeded',events:[],run_id:'job-1',run_files:[],checkpoints:[],diagnoses:[],holdout:[row],holdout_uses:['job-1','job-9']}),
  '/api/v1/jobs/job-1/metrics':()=>({status:'succeeded',metrics:[],alerts:[]})})
 at('/jobs/job-1')
 expect(await screen.findByText('56.1%')).toBeTruthy()
 expect(screen.getByText('19 / 20')).toBeTruthy()
 expect(screen.getByText(/已被 2 个评测任务使用/)).toBeTruthy()
 cleanup();vi.restoreAllMocks()
 mock({'/api/v1/jobs/entrypoints':()=>({source_ref:'feature/x',source_commit:commit,image:'img',entrypoints:{evaluate_holdout:{title:'H',kind:'evaluate',gpu:false,format:'json',template:{checkpoints:[],dataset:'',dataset_sha256:null},description:'h'}}})})
 at('/jobs/new?'+new URLSearchParams({entrypoint:'evaluate_holdout',sha,dataset:ds,dataset_sha256:'e'.repeat(64)}))
 await waitFor(()=>expect(JSON.parse((screen.getByLabelText('任务配置') as HTMLTextAreaElement).value)).toEqual({checkpoints:[sha],dataset:ds,dataset_sha256:'e'.repeat(64)}))
})

it('adds a holdout step from a succeeded collection',async()=>{
 const calls=mock({'/api/v1/jobs/entrypoints':()=>({source_ref:'feature/x',source_commit:commit,image:'img',entrypoints:{train_dqn:{title:'DQN',kind:'train',gpu:true,format:'yaml',templates:[],description:'d'}}}),
  '/api/v1/jobs':()=>({jobs:[{...job,id:'job-c',name:'ho',entrypoint:'collect_holdout',status:'succeeded'},{...job,id:'job-r',entrypoint:'collect_holdout',status:'running'}],counts:{}})})
 at('/jobs/new')
 fireEvent.change(await screen.findByLabelText('任务配置'),{target:{value:'episodes: 1\n'}})
 await waitFor(()=>expect(screen.getAllByRole('option',{name:/ho · job-c/}).length).toBeGreaterThan(0))
 expect([...(screen.getByLabelText('成功后留出集评测') as HTMLSelectElement).options].map(o=>o.value)).toEqual(['','job-c'])
 fireEvent.change(screen.getByLabelText('成功后留出集评测'),{target:{value:'job-c'}})
 fireEvent.click(screen.getByRole('button',{name:'提交任务'}))
 await waitFor(()=>expect(calls.some(c=>c.init?.method==='POST')).toBe(true))
 expect(JSON.parse(calls.find(c=>c.init?.method==='POST')!.init!.body as string).on_success).toEqual(['holdout:job-c'])
})

it('prefills an evaluation Job with the model SHA',async()=>{
 const sha='a'.repeat(64)
 mock({'/api/v1/jobs/entrypoints':()=>({source_ref:'feature/x',source_commit:commit,image:'img',entrypoints:{evaluate_checkpoints:{title:'Eval',gpu:false,format:'json',template:{checkpoints:[],opponents:[]},description:'e'}}})})
 at('/jobs/new?entrypoint=evaluate_checkpoints&sha='+sha)
 await waitFor(()=>expect(JSON.parse((screen.getByLabelText('任务配置') as HTMLTextAreaElement).value).checkpoints).toEqual([sha]))
})

it('shows research metrics source and per-checkpoint diagnoses',async()=>{
 mock({'/api/v1/jobs/job-1':()=>({...job,status:'succeeded',finished:1761900100,events:[],run_id:'job-1',run_files:['experiment'],diagnoses:[{model_id:'arm_ep01024',sha256:'d'.repeat(64),games:50,unique_openings:24,counts:{wins:38,losses:12,missed_immediate_win:0,immediate_win_available:38},tactical_wins:18,tactical_count:18,repetition_rate:0,mean_decision_ms:0.73,output_semantics:'policy_logits'}]}),
  '/api/v1/jobs/job-1/metrics':()=>({metrics:[{episode:32,'totals.learner_wins':6,imitation_ce:1.38}],metric_source:'experiment/research-metrics.jsonl',evaluations:[]})})
 at('/jobs/job-1?tab=diagnosis')
 expect(await screen.findByRole('link',{name:'arm_ep01024'})).toBeTruthy()
 expect(screen.getByText('18 / 18')).toBeTruthy()
 expect(screen.getByText('38 / 12')).toBeTruthy()
 fireEvent.click(screen.getByRole('tab',{name:'训练曲线'}))
 expect(await screen.findByText(/experiment\/research-metrics.jsonl/)).toBeTruthy()
})

it('shows live curves, registered models and cancels with the token',async()=>{
 localStorage.setItem('quoridor-platform-token','secret')
 const calls=mock({'/api/v1/jobs/job-1':()=>({...job,events:[{event:'started',time:1761900000}],run_id:'job-1',run_files:['metrics.jsonl'],registered:['b'.repeat(64)]}),
  '/api/v1/jobs/job-1/metrics':()=>({metrics:[{type:'train',episode:10,step:100,loss:0.5},{type:'train',episode:20,step:200,loss:0.3}],evaluations:[]}),
  '/api/v1/jobs/job-1/cancel':()=>({...job,cancel_requested:true})})
 at('/jobs/job-1')
 expect(await screen.findByText(/2 个记录点/)).toBeTruthy()
 expect(screen.getByRole('link',{name:'在训练工作区查看'}).getAttribute('href')).toBe('/training?run=job-1')
 expect(screen.getByRole('link',{name:/模型 bbbbbb/}).getAttribute('href')).toBe('/models/'+'b'.repeat(64))
 fireEvent.click(screen.getByRole('button',{name:'取消任务'}))
 await waitFor(()=>expect(calls.some(c=>c.url==='/api/v1/jobs/job-1/cancel'&&(c.init?.headers as Record<string,string>)['X-Platform-Token']==='secret')).toBe(true))
})

it('streams metrics into dashboard panels with health alerts',async()=>{
 class FakeSource{static last:FakeSource;static CLOSED=2;readyState=1;onerror:null|(()=>void)=null;listeners:Record<string,(e:{data:string})=>void>={}
  constructor(public url:string){FakeSource.last=this}
  addEventListener(type:string,fn:(e:{data:string})=>void){this.listeners[type]=fn}
  close(){this.readyState=2}
  emit(type:string,data:unknown){this.listeners[type]?.({data:JSON.stringify(data)})}}
 vi.stubGlobal('EventSource',FakeSource)
 mock({'/api/v1/jobs/job-1':()=>({...job,events:[],run_id:'job-1',run_files:['metrics.jsonl']})})
 at('/jobs/job-1')
 await waitFor(()=>expect(FakeSource.last?.url).toBe('/api/v1/jobs/job-1/stream'))
 act(()=>FakeSource.last.emit('update',{status:'running',offset:0,total:1,metric_source:'metrics.jsonl',evaluations:[],
  metrics:[{type:'train',episode:5,step:50,loss:0.5,win_rate:0.2,truncation_rate:0.6}],
  alerts:[{level:'warning',code:'truncation',message:'最近 60% 的对局达到步数上限，可能在绕圈',episode:5}]}))
 expect(await screen.findByText(/可能在绕圈/)).toBeTruthy()
 act(()=>FakeSource.last.emit('update',{status:'running',offset:1,total:2,metric_source:'metrics.jsonl',evaluations:[],alerts:[],
  metrics:[{type:'train',episode:10,step:100,loss:0.4,win_rate:0.4,truncation_rate:0.2}]}))
 expect(await screen.findByText(/2 个记录点 · metrics.jsonl · 实时/)).toBeTruthy()
 expect(screen.queryByText(/可能在绕圈/)).toBeNull()
 expect(screen.getByRole('region',{name:'对局结果（最近窗口）'})).toBeTruthy()
 expect(screen.getByRole('region',{name:'损失'})).toBeTruthy()
 expect(screen.getByText('40%')).toBeTruthy()
 // A reconnect starts from offset 0 and replaces the rows instead of duplicating them.
 act(()=>FakeSource.last.emit('update',{status:'running',offset:0,total:2,metric_source:'metrics.jsonl',evaluations:[],alerts:[],
  metrics:[{type:'train',episode:5,loss:0.5},{type:'train',episode:10,loss:0.4}]}))
 expect(await screen.findByText(/2 个记录点/)).toBeTruthy()
})

it('lists checkpoints with evaluations, sample games and next steps',async()=>{
 const sha='e'.repeat(64)
 mock({'/api/v1/jobs/job-1':()=>({...job,status:'succeeded',events:[],run_id:'job-1',run_files:['metrics.jsonl'],registered:[sha],diagnoses:[],
   checkpoints:[{file:'checkpoints/ep00050_step400.pt',name:'ep00050_step400.pt',sha256:null,episode:50,step:400},{file:'checkpoints/ep00100_step900.pt',name:'ep00100_step900.pt',sha256:sha,episode:100,step:900}]}),
  '/api/v1/jobs/job-1/metrics':()=>({metrics:[],evaluations:[{type:'eval',episode:50,opponent_name:'greedy',wins:1,draws:0,losses:3,win_rate:0.25},{type:'eval',episode:100,opponent_name:'greedy',wins:3,draws:0,losses:1,win_rate:0.75}],
   replays:[{episode:100,checkpoint:'ep00100_step900.pt',opponent_name:'greedy',result_from_dqn_perspective:'win',game_length:42,replay_path:'replays/eval_ep00100_greedy_game0000.json'}],alerts:[]})})
 at('/jobs/job-1?tab=checkpoints')
 const sample=await screen.findByRole('link',{name:'greedy · 胜 · 42 步'})
 expect(sample.getAttribute('href')).toBe('/replays/job-1?replay=replays%2Feval_ep00100_greedy_game0000.json&ply=0')
 expect(screen.getByText('对 greedy')).toBeTruthy()
 expect(screen.getByText('75%')).toBeTruthy()
 expect(screen.getByRole('link',{name:'门槛评测'}).getAttribute('href')).toBe('/jobs/new?entrypoint=run_arena_matrix&sha='+sha)
 expect(screen.getByRole('link',{name:sha.slice(0,12)}).getAttribute('href')).toBe('/models/'+sha)
 expect(screen.getByText('任务结束后登记')).toBeTruthy()
})

it('selects Jobs in the list and overlays them on the compare page',async()=>{
 const other={...job,id:'job-2',name:'wider'}
 const metricsOf=(win:number)=>({metrics:[{type:'train',episode:10,win_rate:win/2,loss:0.2},{type:'train',episode:20,win_rate:win,loss:0.1,buffer_size:9}],
  evaluations:[{episode:20,opponent_name:'greedy',win_rate:win}],alerts:[]})
 mock({'/api/v1/jobs':()=>({jobs:[job,other],counts:{running:2}}),'/api/v1/jobs/system':()=>({gpu:{gpus:[]},writes_enabled:true}),
  '/api/v1/jobs/job-1':()=>({...job,events:[]}),'/api/v1/jobs/job-2':()=>({...other,events:[]}),
  '/api/v1/jobs/job-1/metrics':()=>metricsOf(0.4),'/api/v1/jobs/job-2/metrics':()=>metricsOf(0.8)})
 at('/jobs')
 fireEvent.click(await screen.findByLabelText('选择 smoke'))
 expect(screen.queryByRole('link',{name:/对比所选/})).toBeNull()
 fireEvent.click(screen.getByLabelText('选择 wider'))
 expect(screen.getByRole('link',{name:'对比所选（2）'}).getAttribute('href')).toBe('/jobs/compare?ids=job-1,job-2')
 cleanup()
 at('/jobs/compare?ids=job-1,job-2')
 expect(await screen.findByRole('link',{name:'wider'})).toBeTruthy()
 expect(screen.getAllByText('80%')).toHaveLength(2)  // latest window win rate and best evaluation
 expect(screen.getByRole('region',{name:'胜率（最近窗口）'})).toBeTruthy()
 expect(screen.getByRole('region',{name:'评测胜率对比'})).toBeTruthy()
 expect((screen.getByLabelText('对比指标') as HTMLSelectElement).value).toBe('buffer_size')
 fireEvent.click(screen.getByRole('button',{name:'移除 smoke'}))
 expect(await screen.findByText(/请在/)).toBeTruthy()
})

it('shows versioned probe suites in diagnoses',async()=>{
 mock({'/api/v1/jobs/job-1':()=>({...job,status:'succeeded',events:[],run_id:'job-1',run_files:[],diagnoses:[{model_id:'m',sha256:'d'.repeat(64),games:2,counts:{wins:1,losses:1},tactical_wins:18,tactical_count:18,
   probe_suites:[{name:'immediate-win',version:'v1',sha256:'a'.repeat(64),passed:18,count:18},{name:'must-block',version:'v1',sha256:'b'.repeat(64),passed:11,count:18}]}]}),
  '/api/v1/jobs/job-1/metrics':()=>({metrics:[],evaluations:[],alerts:[]})})
 at('/jobs/job-1?tab=diagnosis')
 expect(await screen.findByText('11 / 18')).toBeTruthy()
 expect(screen.getByTitle('must-block/v1 · sha256 '+'b'.repeat(64))).toBeTruthy()
})

it('shows priority and unfinished prerequisites in the list',async()=>{
 mock({'/api/v1/jobs':()=>({jobs:[{...job,id:'job-2',name:'gate',status:'queued',priority:3,spec:{...job.spec,after:['job-1']},waiting_on:[{id:'job-1',status:'running'}]},{...job,priority:0,waiting_on:[]}],counts:{queued:1,running:1}}),'/api/v1/jobs/system':()=>({gpu:{available:false},writes_enabled:true})})
 at('/jobs')
 expect(await screen.findByText(/job-2 · 优先级 \+3/)).toBeTruthy()
 expect(screen.getByText(/等待前置任务/).textContent).toBe('等待前置任务：job-1（运行中）')
 expect(screen.queryByText(/job-1 · 优先级/)).toBeNull()
})

it('submits priority and prerequisites, offering only Jobs that can still succeed',async()=>{
 const calls=mock({'/api/v1/jobs/entrypoints':()=>({source_ref:'feature/x',source_commit:commit,image:'img',entrypoints:{evaluate_checkpoints:{title:'Eval',gpu:false,format:'json',template:{checkpoints:[],opponents:[]},description:'e'}}}),
  '/api/v1/jobs':(init?:RequestInit)=>init?.method==='POST'?{...job,status:'queued'}:{jobs:[job,{...job,id:'job-3',name:'broken',status:'failed'},{...job,id:'job-4',name:'done',status:'succeeded'}],counts:{}}})
 at('/jobs/new?entrypoint=evaluate_checkpoints&after=job-1')
 const select=await screen.findByLabelText('前置任务') as HTMLSelectElement
 await waitFor(()=>expect([...select.options].map(o=>o.value)).toEqual(['job-1','job-4']))
 expect([...select.selectedOptions].map(o=>o.value)).toEqual(['job-1'])
 select.options[1].selected=true
 fireEvent.change(select)
 fireEvent.change(screen.getByLabelText('优先级'),{target:{value:'3'}})
 fireEvent.click(screen.getByRole('button',{name:'提交任务'}))
 await waitFor(()=>expect(calls.some(c=>c.init?.method==='POST')).toBe(true))
 expect(JSON.parse(calls.find(c=>c.init?.method==='POST')!.init!.body as string)).toMatchObject({priority:3,after:['job-1','job-4']})
})

it('reprioritises a queued Job and links its prerequisites and a follow-up',async()=>{
 localStorage.setItem('quoridor-platform-token','secret')
 const queued={...job,id:'job-5',status:'queued',started:null,experiment:'exp',priority:0,spec:{...job.spec,after:['job-1']},waiting_on:[{id:'job-1',status:'running'}],events:[],run_id:'job-5',run_files:[]}
 const calls=mock({'/api/v1/jobs/job-5':()=>queued,'/api/v1/jobs/job-5/metrics':()=>({metrics:[],evaluations:[]}),'/api/v1/jobs/job-5/priority':()=>({...queued,priority:4})})
 at('/jobs/job-5')
 const prereq=await screen.findByText(/前置任务：/)
 expect(prereq.textContent).toBe('前置任务：job-1（运行中，等待中）')
 expect(prereq.querySelector('a')!.getAttribute('href')).toBe('/jobs/job-1')
 expect(screen.getByRole('link',{name:'新建后续任务'}).getAttribute('href')).toBe('/jobs/new?after=job-5&experiment=exp')
 const save=screen.getByRole('button',{name:'保存'}) as HTMLButtonElement
 expect(save.disabled).toBe(true)
 fireEvent.change(screen.getByLabelText('任务优先级'),{target:{value:'4'}})
 fireEvent.click(save)
 await waitFor(()=>expect(calls.some(c=>c.url==='/api/v1/jobs/job-5/priority')).toBe(true))
 const post=calls.find(c=>c.url==='/api/v1/jobs/job-5/priority')!
 expect(JSON.parse(post.init!.body as string)).toEqual({priority:4})
 expect((post.init!.headers as Record<string,string>)['X-Platform-Token']).toBe('secret')
})

it('renders a play diagnosis with wall usage, prior ranks, choices and examples',async()=>{
 const hist={'1':5,'2-3':2,'4-10':2,'11-30':1,'31+':0}
 const prior={positions:10,top1:.5,top3:.7,median_rank:1.5,mean_probability:.4,rank_histogram:hist}
 const row=(agent:string,side:string,wall:number)=>({agent,side,is_reference:side==='minimax_d2',games:400,decisive:300,decisive_win_rate:side==='minimax_d2'?.9:.1,actions:1000,wall_rate:wall,
  by_phase:['0-9','10-19','20-39','40+'].map(phase=>({phase,actions:250,wall_rate:wall})),wall_gain:{walls:100,mean:side==='minimax_d2'?2.19:1.03,share_ge2:.6,share_le0:.05},walls_left_when_losing:3.6,walls_left_when_winning:1.4})
 const report={version:1,reference:'minimax_d2',agents:['A-argmax'],sources:[{run:'job-g',agents:['A-argmax']}],phases:['0-9','10-19','20-39','40+'],rank_buckets:['1','2-3','4-10','11-30','31+'],
  positions:{reference:10,candidate:12},model_sha256:{A:'a'.repeat(64)},wall_usage:[row('A-argmax','minimax_d2',.35),row('A-argmax','A-argmax',.22)],
  prior:[{model:'A',...prior,by_phase:['0-9','10-19','20-39','40+'].map(phase=>({phase,...prior})),by_kind:['pawn','wall','wall_gain_ge2'].map(kind=>({kind,...prior}))}],
  choices:[{agent:'A-argmax',positions:12,sampled_every:1,agreement:.4,agreement_in_lost_games:.38,agreement_in_other_games:.5,confusion:{'pawn->pawn':6,'pawn->wall':1,'wall->pawn':4,'wall->wall':1},reference_wall_gain_mean:2.1}],
  examples:[1,2].map(i=>({model:'A',faced:'A-argmax',ply:20+i,gain:3+i,rank:17,probability:.006,reference_action:{player:1,type:'vertical',target:[4,2]},
   model_top:[{player:1,type:'pawn',target:[4,3]},{player:1,type:'horizontal',target:[3,5]},{player:1,type:'pawn',target:[5,2]}],position:{pawns:[[4,2],[4,6]],walls_remaining:[5,4],walls:[{x:1,y:1,orientation:'horizontal'}],turn:1}}))}
 mock({'/api/v1/jobs/job-1':()=>({...job,entrypoint:'diagnose_play',status:'succeeded',events:[],run_id:'job-1',run_files:[],checkpoints:[],diagnoses:[],play_diagnosis:report}),'/api/v1/jobs/job-1/metrics':()=>({metrics:[],evaluations:[]})})
 at('/jobs/job-1')
 expect(await screen.findByRole('tab',{name:'对局诊断',selected:true})).toBeTruthy()
 expect(screen.getByRole('link',{name:'job-g'}).getAttribute('href')).toBe('/jobs/job-g')
 expect(screen.getByText('2.19')).toBeTruthy()
 expect(screen.getAllByRole('img',{name:/排名分布 1: 5/})).toHaveLength(8)
 expect(screen.getByText('参照放墙且路径收益 ≥ 2')).toBeTruthy()
 expect(screen.getByText('e3 V')).toBeTruthy()
 expect(screen.getByText('e4、d6 H、f3')).toBeTruthy()
 expect(screen.getByText('+4')).toBeTruthy()
 fireEvent.click(screen.getByRole('button',{name:'下一个'}))
 expect(await screen.findByText('+5')).toBeTruthy()
 expect(screen.getByText('2 / 2')).toBeTruthy()
})

it('a policy held-out Job compares models on the teacher\'s held-out games',async()=>{
 const row=(name:string,version:string,kl:number,top1:number)=>({name,sha256:name.padEnd(64,'0'),observation_version:version,kl,cross_entropy:kl+1,
  top1_agreement:top1,top3_agreement:.9,top5_agreement:.95,wall_top1_agreement:.4,wall_top5_agreement:.7,student_wall_rate:.14,teacher_wall_rate:.18,teacher_wall_positions:812})
 const report={version:1,source:'job-d',teacher:'t'.repeat(64),games:819,positions:65000,
  models:[row('board','dqn_obs_cnn_v1',.229,.756),row('dist','dqn_obs_cnn_v2',.192,.788)]}
 mock({'/api/v1/jobs/job-1':()=>({...job,entrypoint:'evaluate_policy_heldout',status:'succeeded',events:[],run_id:'job-1',run_files:[],checkpoints:[],diagnoses:[],policy_heldout:report}),'/api/v1/jobs/job-1/metrics':()=>({metrics:[],evaluations:[]})})
 at('/jobs/job-1')
 expect(await screen.findByRole('tab',{name:'策略留出评测',selected:true})).toBeTruthy()
 expect(screen.getByRole('link',{name:'job-d'}).getAttribute('href')).toBe('/jobs/job-d')
 expect(screen.getByText('11 平面（距离图）')).toBeTruthy()
 // The best value of each column is bold: the lower KL, the higher top-1.
 expect(screen.getByText('0.192').tagName).toBe('B')
 expect(screen.getByText('0.229').tagName).toBe('TD')
 expect(screen.getByText('78.8%').tagName).toBe('B')
 expect(screen.getByText(/老师放墙的局面：812/)).toBeTruthy()
})

