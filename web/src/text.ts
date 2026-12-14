/** How values are written everywhere on the website. */
export const percent = (x: number) => (100 * x).toFixed(1)
export const signed = (x: number) => `${x > 0 ? '+' : x < 0 ? '−' : ''}${Math.abs(100 * x).toFixed(1)}`
export const count = (n: number) => n.toLocaleString('zh-CN')
export const millions = (n: number) => (n >= 1e4 ? `${count(Math.round(n / 1e4))} 万` : count(n))
export const bytes = (n: number) => (n >= 1 << 20 ? `${(n / (1 << 20)).toFixed(1)} MB` : `${Math.ceil(n / 1024)} KB`)

export function time(seconds: number | null | undefined) {
  if (!seconds) return '时间未知'
  const d = new Date(seconds * 1000), now = new Date()
  const clock = d.toLocaleTimeString('zh-CN', { hour: '2-digit', minute: '2-digit', hour12: false })
  const day = `${d.getMonth() + 1}月${d.getDate()}日`
  if (d.toDateString() === now.toDateString()) return `今天 ${clock}`
  return d.getFullYear() === now.getFullYear() ? `${day} ${clock}` : `${d.getFullYear()}年${day}`
}

export function duration(from: number | null | undefined, to: number | null | undefined) {
  if (!from || !to || to < from) return null
  const minutes = Math.round((to - from) / 60)
  return minutes < 1 ? '不到 1 分钟' : minutes < 60 ? `${minutes} 分钟` : `${Math.floor(minutes / 60)} 小时 ${minutes % 60} 分`
}

/** A length of time as people say it. */
export const seconds = (s: number) => (s < 1 ? `${Number((s * 1000).toPrecision(2))} 毫秒` : s < 90 ? `${Number(s.toPrecision(2))} 秒` : s < 5400 ? `${Math.round(s / 60)} 分钟` : `${Number((s / 3600).toPrecision(2))} 小时`)

export const STATUS: Record<string, string> = {
  succeeded: '完成', failed: '失败', cancelled: '已取消', running: '运行中', queued: '排队中', preparing: '准备中', interrupted: '中断', unknown: '状态未知',
}
export const KIND: Record<string, string> = { training: '训练', evaluation: '评测', diagnosis: '诊断' }
export const PURPOSE: Record<string, string> = { daily: '日常开局', acceptance: '验收开局', retired: '旧开局' }
export const ACTIVE = new Set(['running', 'queued', 'preparing'])

export function how(s: { search: string | null; simulations: number | null; settings?: Record<string, unknown> }) {
  const base = s.search ? `${s.search === 'puct' ? '搜索' : 'Gumbel 搜索'} ${s.simulations} 次` : '不搜索'
  const extra = Object.entries(s.settings ?? {}).map(([k, v]) =>
    k === 'mirror' ? '镜像平均' : k === 'value_model' ? '价值来自另一个模型' : `${k}=${typeof v === 'object' ? JSON.stringify(v) : v}`)
  return [base, ...extra].join('，')
}

const METRICS: Record<string, string> = {
  kl: '和老师的差距', loss: '损失', cross_entropy: '交叉熵', top1: '和老师选同一步', top1_agreement: '和老师选同一步', sym_top1_agreement: '镜像平均后和老师选同一步', mse: '价值误差', vmse: '价值误差', win_rate: '胜率',
}
/** A recorded metric in words, and with the name it has in the record. */
export const metricName = (m: string) => METRICS[m] ?? m
export const metricTitle = (m: string) => (METRICS[m] ? `${METRICS[m]}（${m}）` : m)
