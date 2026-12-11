import React from 'react'
import {afterEach,expect,it,vi} from 'vitest'
import {cleanup,fireEvent,render,screen,waitFor,within} from '@testing-library/react'
import {MemoryRouter} from 'react-router-dom'
import AgentWorkspace,{StepAnalysis} from '../src/views/AgentWorkspace'
import * as lab from '../src/lab'
const agents=[{id:'greedy',name:'Greedy',kind:'heuristic',spec:{algo:{type:'greedy'},policy:{type:'top_k',k:1}},ranking:{rank:1,elo:1500,wins:4,draws:0,losses:1}},{id:'cnn',name:'CNN',sha256:'a'.repeat(64),kind:'neural',spec:{algo:{type:'dqn',params:{}},policy:{type:'top_k',k:1}},ranking:null}]
afterEach(()=>{cleanup();vi.unstubAllGlobals()})
it('keeps Ladder and Play independent and uses reported ratings only',async()=>{
 vi.stubGlobal('fetch',vi.fn(async(url:string)=>({ok:true,json:async()=>url.endsWith('/seasons')?{seasons:[{id:'s'}]}:{agents,matrix:{},protocol:'paired'}})))
 render(<MemoryRouter initialEntries={['/ladder?view=season&season=s']}><AgentWorkspace/></MemoryRouter>)
 expect(await screen.findByRole('heading',{name:'天梯榜'})).toBeTruthy()
 expect(screen.getByText('1500')).toBeTruthy()
 fireEvent.click(within(screen.getByRole('navigation',{name:'主要入口'})).getByRole('link',{name:'对战'}))
 expect(await screen.findByRole('heading',{name:'人机对战'})).toBeTruthy()
 fireEvent.click(screen.getByRole('radio',{name:'AI 对 AI'}))
 expect(screen.getByLabelText('P1 对战方')).toBeTruthy()
 expect(screen.getByLabelText('P2 对战方')).toBeTruthy()
})
it('shows the unified ladder by default, grouped by strength tier, with model descriptions',async()=>{
 const board={mode:'provisional',anchor:{name:'Minimax D2',elo:2716},rating:'pooled',warning:'books differ',tiers:[{id:'master',label:'大师',min:2850},{id:'intermediate',label:'中级',min:2600}],
  agents:[{key:'k1',id:'Ig1e4-puct400',season:'s',name:'Ig1e4-puct400',aliases:['Ig1e4-puct400'],sha256:'a'.repeat(64),algo:'mcts',search:'puct',simulations:400,elo:2918,ci95:27,rank:1,
   tier:{id:'master',label:'大师'},model:{label:'Model-aaaa',scheme:'AlphaZero-lite 专家迭代',created_at:'2026-12-11T10:00:00'},games:800,wins:500,draws:0,losses:300,playable:true},
   {key:'k2',id:'minimax_d2',season:'s',name:'Minimax D2',aliases:['Minimax D2'],sha256:null,algo:'minimax',depth:2,elo:2716,ci95:5,rank:2,tier:{id:'intermediate',label:'中级'},model:null,games:9000,wins:4000,draws:0,losses:5000,playable:true}]}
 vi.stubGlobal('fetch',vi.fn(async(url:string)=>({ok:true,json:async()=>url.endsWith('/ladder')?board:url.endsWith('/seasons')?{seasons:[{id:'s'}]}:{agents,matrix:{},protocol:'paired'}})))
 render(<MemoryRouter initialEntries={['/ladder']}><AgentWorkspace/></MemoryRouter>)
 const link=await screen.findByRole('link',{name:'Model-aaaa：AlphaZero-lite 专家迭代 · PUCT 400'})
 expect(link.getAttribute('href')).toBe('/models/'+'a'.repeat(64))
 expect(screen.getByRole('heading',{name:/大师/})).toBeTruthy()
 expect(screen.getByRole('heading',{name:/中级/})).toBeTruthy()
 expect(screen.getByText('2026-12-11')).toBeTruthy()
 expect(screen.getByText(/统一校准尚未完成/)).toBeTruthy()
 fireEvent.click(screen.getByRole('tab',{name:'历史评测批次'}))
 expect(await screen.findByText('批次内 Elo')).toBeTruthy()
})
it('defaults to the newest non-gate season and labels gate seasons',async()=>{
 const urls:string[]=[]
 vi.stubGlobal('fetch',vi.fn(async(url:string)=>{urls.push(url);return {ok:true,json:async()=>url.endsWith('/seasons')?{seasons:[{id:'gate-job',gate:'gate-v1'},{id:'full'}]}:{agents,matrix:{},protocol:'paired'}}}))
 render(<MemoryRouter initialEntries={['/ladder?view=season']}><AgentWorkspace/></MemoryRouter>)
 expect(await screen.findByRole('heading',{name:'天梯榜'})).toBeTruthy()
 expect(urls).toContain('/api/v1/seasons/full')
 expect(urls).not.toContain('/api/v1/seasons/gate-job')
 expect(screen.getByRole('option',{name:'gate-job · 门槛 gate-v1'})).toBeTruthy()
})
it('invalidates old analysis when Agent changes and never auto-runs',async()=>{
 let resolve:(v:any)=>void=()=>{}
 const request=vi.spyOn(lab,'labRequest').mockImplementation(()=>new Promise(r=>{resolve=r}))
 render(<StepAnalysis position={lab.opening} actor={agents[0]} roster={{agents}} onBranch={()=>{}}/>)
 expect(request).not.toHaveBeenCalled()
 fireEvent.click(screen.getByRole('button',{name:'运行分析'}))
 fireEvent.click(screen.getByRole('button',{name:'对照分析'}))
 fireEvent.change(screen.getByLabelText('分析 Agent'),{target:{value:'cnn'}})
 resolve({candidates:[{id:'stale',label:'STALE',value:999}]})
 await waitFor(()=>expect(screen.queryByText('STALE')).toBeNull())
 expect(screen.getByRole('button',{name:'运行分析'}).hasAttribute('disabled')).toBe(false)
})
