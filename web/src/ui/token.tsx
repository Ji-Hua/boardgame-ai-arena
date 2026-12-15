import { t } from '../lang'

/** Starting and stopping runs needs the platform token. It is kept in this browser only and sent with each such request. */
const KEY = 'platform-token'
export const readToken = () => { try { return localStorage.getItem(KEY) ?? '' } catch { return '' } }
const keep = (token: string) => { try { if (token) localStorage.setItem(KEY, token); else localStorage.removeItem(KEY) } catch { /* the token then lasts for this page only */ } }

export function Token({ value, onChange }: { value: string; onChange: (token: string) => void }) {
  return <label>{t('写入令牌', 'Write token')} <input type="password" value={value} autoComplete="off" onChange={e => { keep(e.target.value); onChange(e.target.value) }} />
    <span className="muted">{t('提交和取消运行需要平台令牌；仅保存在本浏览器。', 'Starting and stopping runs needs the platform token; it is kept in this browser only.')}</span></label>
}
