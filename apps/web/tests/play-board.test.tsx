import React from 'react'
import {afterEach,expect,it,vi} from 'vitest'
import {cleanup,fireEvent,render,screen} from '@testing-library/react'
import {MemoryRouter} from 'react-router-dom'
import {PlayBoard, PLAY_BOARD_SIZE} from '../src/components/PlayBoard'
import {Play} from '../src/views/agent/Play'

afterEach(()=>{cleanup();vi.restoreAllMocks();sessionStorage.clear();localStorage.clear()})
const position={pawns:[[4,0],[4,8]] as [[number,number],[number,number]],walls_remaining:[10,10] as [number,number],walls:[],turn:1 as const}

function svgAt(svg:Element){vi.spyOn(svg,'getBoundingClientRect').mockReturnValue({left:0,top:0,width:PLAY_BOARD_SIZE,height:PLAY_BOARD_SIZE,right:PLAY_BOARD_SIZE,bottom:PLAY_BOARD_SIZE,x:0,y:0,toJSON(){}} as DOMRect)}

it('plays a legal pawn move by clicking its square',()=>{
 const onAction=vi.fn()
 render(<PlayBoard position={position} legal={[{player:1,type:'pawn',target:[4,1]}]} onAction={onAction}/>)
 fireEvent.click(screen.getByRole('button',{name:'移动到 e2'}))
 expect(onAction).toHaveBeenCalledWith({player:1,type:'pawn',target:[4,1]})
})

it('previews and places only legal walls from the groove under the pointer',()=>{
 const onAction=vi.fn()
 const {container}=render(<PlayBoard position={position} legal={[{player:1,type:'horizontal',target:[0,7]},{player:1,type:'pawn',target:[4,1]}]} onAction={onAction}/>)
 const svg=container.querySelector('svg')!;svgAt(svg)
 // Groove under the top row, between columns a and b: horizontal wall head (0, 7).
 fireEvent.mouseMove(svg,{clientX:24+48+5,clientY:24+48+5})
 expect(container.querySelector('.pb-ghost-p1')).toBeTruthy()
 fireEvent.click(svg,{clientX:24+48+5,clientY:24+48+5})
 expect(onAction).toHaveBeenCalledWith({player:1,type:'horizontal',target:[0,7]})
 // The vertical groove right of column a is not legal here: red preview, no action.
 onAction.mockClear()
 fireEvent.mouseMove(svg,{clientX:24+48+5,clientY:24+58*4+20})
 expect(container.querySelector('.pb-ghost-bad')).toBeTruthy()
 fireEvent.click(svg,{clientX:24+48+5,clientY:24+58*4+20})
 expect(onAction).not.toHaveBeenCalled()
})

it('flips the board for P2 and stays read only without legal actions',()=>{
 const {container}=render(<PlayBoard position={position} flipped/>)
 expect(container.querySelector('.pb-interactive')).toBeNull()
 // P1 pawn at e1 is drawn in the top row when flipped.
 const pawns=[...container.querySelectorAll('.pb-pawn circle:last-of-type')].map(c=>Number(c.getAttribute('cy')))
 expect(pawns[0]).toBeLessThan(pawns[1])
})

it('groups opponents by strength tier with model descriptions and creates a game with the opponent season',async()=>{
 const calls:{url:string,init?:RequestInit}[]=[]
 vi.spyOn(globalThis,'fetch').mockImplementation((input:RequestInfo|URL,init?:RequestInit)=>{const url=String(input);calls.push({url,init})
  const body=url==='/api/v1/play/agents'?{mode:'calibrated',tiers:[{id:'master',label:'大师',min:2850},{id:'advanced',label:'高级',min:2750}],agents:[
   {id:'Ig1e4-puct400',name:'Ig1e4-puct400',kind:'neural',algo:'mcts',simulations:400,search:'puct',season:'job-2',elo:2950,ci95:20,tier:{id:'master',label:'大师'},
    model:{label:'Model-8db9',scheme:'AlphaZero-lite 专家迭代',created_at:'2026-12-11T10:02:36+00:00'}},
   {id:'minimax_d3',name:'Minimax D3',kind:'heuristic',algo:'minimax',depth:3,season:'job-2',elo:2810,ci95:5,tier:{id:'advanced',label:'高级'}}]}:url==='/api/v1/play'&&!init?{games:[]}:{detail:'missing'}
  return Promise.resolve(new Response(JSON.stringify(body),{status:body.detail?404:200}))})
 render(<MemoryRouter initialEntries={['/play?side=p2']}><Play season="s" roster={{agents:[]}}/></MemoryRouter>)
 const card=await screen.findByRole('button',{name:/Model-8db9：AlphaZero-lite 专家迭代 · PUCT 400/})
 expect(card.getAttribute('aria-pressed')).toBe('true')
 expect(screen.getByText('训练于 2026-12-11')).toBeTruthy()
 expect(screen.getByText('Elo 2950 ±20')).toBeTruthy()
 expect(screen.getByRole('heading',{name:/大师/})).toBeTruthy()
 expect(screen.getByRole('heading',{name:/高级/})).toBeTruthy()
 expect(screen.getByRole('button',{name:/Minimax D3/}).textContent).toContain('Minimax 深度 3')
 fireEvent.click(screen.getByRole('button',{name:'开始对局'}))
 await vi.waitFor(()=>expect(calls.some(c=>c.init?.method==='POST')).toBe(true))
 const post=calls.find(c=>c.init?.method==='POST')!
 expect(JSON.parse(String(post.init?.body))).toEqual({season:'job-2',p1:'Ig1e4-puct400',p2:'human',p1_season:'job-2'})
})
