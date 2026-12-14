import React from 'react'
import {afterEach,expect,it,vi} from 'vitest'
import {cleanup,fireEvent,render,screen,waitFor} from '@testing-library/react'
import {MemoryRouter} from 'react-router-dom'
import {JobList,JobNew} from '../src/views/agent/Jobs'

afterEach(()=>{cleanup();vi.restoreAllMocks();localStorage.clear()})
const game={game_id:'quoridor',ruleset:'standard-9x9',version:1}
const response=(body:unknown,status=200)=>Promise.resolve(new Response(JSON.stringify(body),{status}))
it('filters jobs on the server and keeps project on the create link',async()=>{
 const urls:string[]=[]
 vi.spyOn(globalThis,'fetch').mockImplementation(url=>{
  urls.push(String(url))
  return response(String(url).includes('/system')?{}:{jobs:[],counts:{}})
 })
 render(<MemoryRouter initialEntries={['/jobs?project=study']}><JobList/></MemoryRouter>)
 await waitFor(()=>expect(urls).toContain('/api/v1/jobs?project_id=study'))
 expect(screen.getByRole('link',{name:'新建任务'}).getAttribute('href')).toBe('/jobs/new?project=study')
})
it('submits an explicitly selected project',async()=>{
 const calls:{url:string;init?:RequestInit}[]=[]
 vi.spyOn(globalThis,'fetch').mockImplementation((url,init)=>{
  calls.push({url:String(url),init})
  if(init?.method==='POST')return response({id:'job-a'})
  return response({source_ref:'test',source_commit:'c'.repeat(40),image:'test',entrypoints:{evaluate_checkpoints:{title:'Eval',format:'json',template:{checkpoints:[]},gpu:false}}})
 })
 render(<MemoryRouter initialEntries={['/jobs/new?project=study&entrypoint=evaluate_checkpoints']}><JobNew/></MemoryRouter>)
 fireEvent.click(await screen.findByRole('button',{name:'提交任务'}))
 await waitFor(()=>expect(calls.some(c=>c.init?.method==='POST')).toBe(true))
 expect(JSON.parse(String(calls.find(c=>c.init?.method==='POST')!.init?.body)).project_id).toBe('study')
})
