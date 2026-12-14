import { isRouteErrorResponse, Link, NavLink, Outlet, useNavigation, useRouteError, type RouteObject } from 'react-router-dom'
import { ApiError } from './api'
import * as experiment from './pages/Experiment'
import * as experiments from './pages/Experiments'
import * as home from './pages/Home'
import * as model from './pages/Model'
import * as models from './pages/Models'
import * as run from './pages/Run'

/** Until their replacements exist, these two open the old website. */
const OLD = 'http://192.168.68.102:8790'

function Frame() {
  const busy = useNavigation().state !== 'idle'
  return (
    <>
      <nav className="site" aria-label="主导航">
        <NavLink to="/" end>首页</NavLink><NavLink to="/experiments">实验</NavLink><NavLink to="/models">模型</NavLink>
        <a href={`${OLD}/matches`} target="_blank" rel="noreferrer">复盘（旧站）</a><a href={`${OLD}/play`} target="_blank" rel="noreferrer">对战（旧站）</a>
        <span className={busy ? 'busy on' : 'busy'} role="status">{busy ? '正在读取…' : ''}</span>
      </nav>
      <Outlet />
    </>
  )
}

function Problem() {
  const error = useRouteError()
  const missing = (error instanceof ApiError || isRouteErrorResponse(error)) && error.status === 404
  return (
    <main><h1>{missing ? '没有找到这一页' : '没能读取数据'}</h1>
      <p>{missing ? '地址可能写错了，或者这条记录还没有同步过来。' : `服务没有正常回答：${error instanceof Error ? error.message : '原因未知'}。刷新页面再试一次。`}</p>
      <p><Link to="/">回到首页</Link></p></main>
  )
}

/** Every page is a module with a `loader` (its data) and a `Component`; the address holds all of its state. */
export const routes: RouteObject[] = [{
  element: <Frame />, errorElement: <Problem />, hydrateFallbackElement: <p className="first">正在读取…</p>,
  children: [{
    errorElement: <Problem />,
    children: [
      { index: true, ...home }, { path: 'models', ...models }, { path: 'models/:sha', ...model },
      { path: 'experiments', ...experiments }, { path: 'experiments/:id', ...experiment }, { path: 'runs/*', ...run },
      { path: '*', loader: () => { throw new Response('', { status: 404 }) } },
    ],
  }],
}]
