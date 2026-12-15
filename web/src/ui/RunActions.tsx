import { useState } from 'react'
import { Link, useRevalidator } from 'react-router-dom'
import { get, post, type JobLog, type JobStarted, type RunLine } from '../api'
import { t } from '../lang'
import { ACTIVE } from '../text'
import { readToken, Token } from './token'

/** Only the runs that the Job controller started can be started again or stopped through it. */
export const fromController = (run: RunLine) => run.id.startsWith('job-')

/** Start it again with a change; stop it while it is queued or running. */
export function RunActions({ run }: { run: RunLine }) {
  const { revalidate } = useRevalidator()
  const [asking, setAsking] = useState(false), [token, setToken] = useState(readToken), [state, setState] = useState<'idle' | 'stopping' | string>('idle')
  if (!fromController(run)) return null
  async function stop() {
    setState('stopping')
    try { await post<JobStarted>(`jobs/${encodeURIComponent(run.id)}/cancel`, { token }); setAsking(false); setState('idle'); void revalidate() }
    catch (error) { setState(t(`取消失败：${error instanceof Error ? error.message : '原因未知'}`, `Could not stop the run: ${error instanceof Error ? error.message : 'unknown cause'}`)) }
  }
  return <div className="line actions">
    <Link to={`/runs/new?from=${encodeURIComponent(run.id)}`}>{t('复制并修改', 'Run again with changes')}</Link>
    {ACTIVE.has(run.status) && !asking && <button className="link" onClick={() => setAsking(true)}>{t('取消运行', 'Stop the run')}</button>}
    {asking && <form className="card setup stop" onSubmit={e => { e.preventDefault(); void stop() }}>
      <Token value={token} onChange={setToken} />
      <p><button className="go" disabled={state === 'stopping' || !token}>{state === 'stopping' ? t('取消中…', 'Stopping…') : t('确认取消运行', 'Stop the run now')}</button> <button type="button" className="link" onClick={() => setAsking(false)}>{t('不取消', 'Keep it running')}</button>
        {state !== 'idle' && state !== 'stopping' && <span className="error"> {state}</span>}</p>
      <p className="muted">{t('已保存的检查点会保留并登记；运行状态记为已取消。', 'Checkpoints saved so far are kept and registered; the run is recorded as cancelled.')}</p>
    </form>}
  </div>
}

/** The last lines the run printed, read when asked for. */
export function Output({ run }: { run: RunLine }) {
  const [text, setText] = useState<string | null>(null), [problem, setProblem] = useState('')
  if (!fromController(run)) return null
  const load = () => get<JobLog>(`jobs/${encodeURIComponent(run.id)}/log?lines=400`).then(l => { setText(l.text); setProblem('') }, e => setProblem(e instanceof Error ? e.message : String(e)))
  return <details className="output" onToggle={e => { if ((e.target as HTMLDetailsElement).open && text === null) void load() }}>
    <summary>{t('输出日志（最后 400 行）', 'Output (last 400 lines)')}</summary>
    {problem && <p className="error">{t(`读取失败：${problem}`, `Could not read it: ${problem}`)}</p>}
    {text !== null && (text.trim() ? <pre className="code">{text}</pre> : <p className="muted">{t('暂无输出。', 'No output yet.')}</p>)}
    {text !== null && <button className="link" onClick={() => void load()}>{t('刷新', 'Reload')}</button>}
  </details>
}
