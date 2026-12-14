import { isRouteErrorResponse, Link, NavLink, Outlet, useNavigation, useRouteError, type RouteObject } from 'react-router-dom'
import { ApiError } from './api'
import { switchLanguage, t } from './lang'
import * as experiment from './pages/Experiment'
import * as experiments from './pages/Experiments'
import * as game from './pages/Game'
import * as games from './pages/Games'
import * as home from './pages/Home'
import * as match from './pages/Match'
import * as model from './pages/Model'
import * as models from './pages/Models'
import * as play from './pages/Play'
import * as roadmap from './pages/Roadmap'
import * as run from './pages/Run'

function Frame() {
  const busy = useNavigation().state !== 'idle'
  return (
    <>
      <nav className="site" aria-label={t('主导航', 'Main navigation')}>
        <Link className="brand" to="/">QUORIDOR<i>LAB</i></Link><NavLink to="/" end>{t('首页', 'Home')}</NavLink><NavLink to="/roadmap">{t('路线图', 'Roadmap')}</NavLink><NavLink to="/experiments">{t('实验', 'Experiments')}</NavLink><NavLink to="/models">{t('模型', 'Models')}</NavLink>
        <NavLink to="/games">{t('复盘', 'Review')}</NavLink><NavLink to="/play">{t('对战', 'Play')}</NavLink>
        <span className={busy ? 'busy on' : 'busy'} role="status">{busy ? t('加载中…', 'Loading…') : ''}</span>
        <button className="language" onClick={switchLanguage} lang={t('en', 'zh-CN')} aria-label={t('Switch to English', '切换到中文')}>{t('English', '中文')}</button>
      </nav>
      <Outlet />
    </>
  )
}

function Problem() {
  const error = useRouteError()
  const missing = (error instanceof ApiError || isRouteErrorResponse(error)) && error.status === 404
  return (
    <main><h1>{missing ? t('页面不存在', 'Page not found') : t('数据读取失败', 'Could not load the data')}</h1>
      <p>{missing ? t('地址有误，或该记录尚未同步。', 'The address is wrong, or the record has not been synced yet.') : t(`服务响应异常：${error instanceof Error ? error.message : '原因未知'}。请刷新重试。`, `The service answered with an error: ${error instanceof Error ? error.message : 'unknown cause'}. Please reload and try again.`)}</p>
      <p><Link to="/">{t('返回首页', 'Back to home')}</Link></p></main>
  )
}

/** Every page is a module with a `loader` (its data) and a `Component`; the address holds all of its state. */
export const routes: RouteObject[] = [{
  element: <Frame />, errorElement: <Problem />, hydrateFallbackElement: <p className="first">{t('加载中…', 'Loading…')}</p>,
  children: [{
    errorElement: <Problem />,
    children: [
      { index: true, ...home }, { path: 'roadmap', ...roadmap }, { path: 'models', ...models }, { path: 'models/:sha', ...model },
      { path: 'experiments', ...experiments }, { path: 'experiments/:id', ...experiment }, { path: 'runs/*', ...run },
      { path: 'games', ...games }, { path: 'games/:id', ...game }, { path: 'play', ...play }, { path: 'play/:id', ...match },
      { path: '*', loader: () => { throw new Response('', { status: 404 }) } },
    ],
  }],
}]
