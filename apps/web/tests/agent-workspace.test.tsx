import React from 'react'
import {afterEach,expect,it,vi} from 'vitest'
import {cleanup,fireEvent,render,screen,waitFor,within} from '@testing-library/react'
import {MemoryRouter} from 'react-router-dom'
import AgentWorkspace,{StepAnalysis} from '../src/views/AgentWorkspace'
import * as lab from '../src/lab'
const agents=[{id:'greedy',name:'Greedy',kind:'heuristic',spec:{algo:{type:'greedy'},policy:{type:'top_k',k:1}},ranking:{rank:1,elo:1500,wins:4,draws:0,losses:1}},{id:'cnn',name:'CNN',sha256:'a'.repeat(64),kind:'neural',spec:{algo:{type:'dqn',params:{}},policy:{type:'top_k',k:1}},ranking:null}]
afterEach(()=>{cleanup();vi.unstubAllGlobals()})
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
