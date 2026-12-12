import React from 'react'
import {afterEach,expect,it,vi} from 'vitest'
import {cleanup,fireEvent,render,screen,within} from '@testing-library/react'
import {MemoryRouter} from 'react-router-dom'
import {ModelList} from '../src/views/agent/Models'
import {ExperimentList} from '../src/views/agent/Experiments'

afterEach(()=>{cleanup();vi.restoreAllMocks()})
const response=(body:unknown)=>Promise.resolve(new Response(JSON.stringify(body),{status:200}))
const row=(c:string,elo:number|null,created:string)=>({sha256:c.repeat(64),id:c.repeat(64),aliases:['m-'+c],architecture:'cnn',output_semantics:'policy_logits',
 metadata:{created_at:created},run_refs:[],reasons:{},best:elo==null?null:{elo,name:'a-'+c,tier:{label:'高级'}},description:{label:'Model-'+c.repeat(4),scheme:'S'+c}})
const names=()=>within(screen.getAllByRole('rowgroup')[1]).getAllByRole('link').map(a=>a.textContent)

it('sorts models by unified Elo by default, toggles direction, and sorts by training time with unrated last',async()=>{
 vi.spyOn(globalThis,'fetch').mockImplementation(()=>response({models:[row('a',2700,'2026-12-01'),row('b',null,'2026-12-09'),row('c',2860,'2026-10-01')],summary:{total:3},warnings:[]}))
 render(<MemoryRouter><ModelList season="s"/></MemoryRouter>)
 await screen.findByText('Model-cccc：Sc')
 expect(names()).toEqual(['Model-cccc：Sc','Model-aaaa：Sa','Model-bbbb：Sb'])
 expect(screen.getByRole('columnheader',{name:/统一 Elo/}).getAttribute('aria-sort')).toBe('descending')
 fireEvent.click(screen.getByRole('button',{name:/统一 Elo/}))
 expect(names()).toEqual(['Model-aaaa：Sa','Model-cccc：Sc','Model-bbbb：Sb'])
 fireEvent.click(screen.getByRole('button',{name:/训练时间/}))
 expect(names()).toEqual(['Model-bbbb：Sb','Model-aaaa：Sa','Model-cccc：Sc'])
})

it('sorts and searches experiments, newest first by default',async()=>{
 vi.spyOn(globalThis,'fetch').mockImplementation(url=>response(String(url).endsWith('/experiments')?
  {experiments:[{id:'old',modified:100,arms:['x'],reports:[],has_assessment:false},{id:'new',modified:300,arms:[],reports:[{path:'r.md'}],has_assessment:true}],warnings:[]}:
  {jobs:[{id:'j1',name:'train az',experiment:'jobs-only',created:200,status:'running',registered:[]}]}))
 render(<MemoryRouter><ExperimentList/></MemoryRouter>)
 await screen.findByRole('link',{name:'jobs-only'})
 expect(names()).toEqual(['new','jobs-only','old'])
 fireEvent.click(screen.getByRole('button',{name:/^实验/}))
 expect(names()).toEqual(['old','new','jobs-only'])
 fireEvent.change(screen.getByLabelText('搜索实验'),{target:{value:'jobs'}})
 expect(names()).toEqual(['jobs-only'])
})
