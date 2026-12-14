import { isRouteErrorResponse, Link, NavLink, Outlet, useNavigation, useRouteError, type RouteObject } from 'react-router-dom'
import { ApiError } from './api'
import * as experiment from './pages/Experiment'
import * as experiments from './pages/Experiments'
import * as game from './pages/Game'
import * as games from './pages/Games'
import * as home from './pages/Home'
import * as model from './pages/Model'
import * as models from './pages/Models'
import * as run from './pages/Run'

/** Until its replacement exists, playing opens the old website. */
const OLD = 'http://192.168.68.102:8790'

function Frame() {
  const busy = useNavigation().state !== 'idle'
  return (
    <>
      <nav className="site" aria-label="主导航">
        <Link className="brand" to="/">QUORIDOR<i>LAB</i></Link><NavLink to="/" end>首页</NavLink><NavLink to="/experiments">实验</NavLink><NavLink to="/models">模型</NavLink>
        <NavLink to="/games">复盘</NavLink><a href={`${OLD}/play`} target="_blank" rel="noreferrer">对战（旧站）</a>
        <span className={busy ? 'busy on' : 'busy'} role="status">{busy ? '加载中…' : ''}</span>
      </nav>
      <Outlet />
    </>
  )
}

function Problem() {
  const error = useRouteError()
  const missing = (error instanceof ApiError || isRouteErrorResponse(error)) && error.status === 404
  return (
    <main><h1>{missing ? '页面不存在' : '数据读取失败'}</h1>
      <p>{missing ? '地址有误，或该记录尚未同步。' : `服务响应异常：${error instanceof Error ? error.message : '原因未知'}。请刷新重试。`}</p>
      <p><Link to="/">返回首页</Link></p></main>
  )
}

/** Every page is a module with a `loader` (its data) and a `Component`; the address holds all of its state. */
export const routes: RouteObject[] = [{
  element: <Frame />, errorElement: <Problem />, hydrateFallbackElement: <p className="first">加载中…</p>,
  children: [{
    errorElement: <Problem />,
    children: [
      { index: true, ...home }, { path: 'models', ...models }, { path: 'models/:sha', ...model },
      { path: 'experiments', ...experiments }, { path: 'experiments/:id', ...experiment }, { path: 'runs/*', ...run },
      { path: 'games', ...games }, { path: 'games/:id', ...game },
      { path: '*', loader: () => { throw new Response('', { status: 404 }) } },
    ],
  }],
}]
