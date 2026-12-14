/** How values are written everywhere on the website. */
export const percent = (x: number) => (100 * x).toFixed(1)
export const signed = (x: number) => `${x > 0 ? '+' : x < 0 ? '−' : ''}${Math.abs(100 * x).toFixed(1)}`
/** A difference as its 95 % interval, in points. */
export const interval = (d: { difference: number; error: number }) => `[${signed(d.difference - d.error)}, ${signed(d.difference + d.error)}]`
export const count = (n: number) => n.toLocaleString('zh-CN')
export const millions = (n: number) => (n >= 1e4 ? `${count(Math.round(n / 1e4))} 万` : count(n))
/** A number with its unit: 570 万参数, 4,128 参数. */
export const many = (n: number, unit: string) => (n >= 1e4 ? `${millions(n)}${unit}` : `${count(n)} ${unit}`)
export const bytes = (n: number) => (n >= 1 << 20 ? `${(n / (1 << 20)).toFixed(1)} MB` : `${Math.ceil(n / 1024)} KB`)

export function time(seconds: number | null | undefined) {
  if (!seconds) return '时间未记录'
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
  running: '运行中', preparing: '准备中', queued: '排队中', succeeded: '已完成', failed: '失败', interrupted: '已中断', cancelled: '已取消', unknown: '状态未知',
}
export const KIND: Record<string, string> = { training: '训练', evaluation: '评测', diagnosis: '诊断' }
export const PURPOSE: Record<string, string> = { daily: '开发开局集', acceptance: '验收开局集', retired: '历史开局集' }
export const ACTIVE = new Set(['running', 'queued', 'preparing'])

export function how(s: { search: string | null; simulations: number | null; settings?: Record<string, unknown> }) {
  const base = s.search ? `${s.search === 'puct' ? 'PUCT' : 'Gumbel'} ${s.simulations}` : '无搜索'
  const extra = Object.entries(s.settings ?? {}).map(([k, v]) =>
    k === 'mirror' ? '镜像集成' : k === 'value_model' ? '外部价值网络' : `${k}=${typeof v === 'object' ? JSON.stringify(v) : v}`)
  return [base, ...extra].join(' + ')
}

const METRICS: Record<string, string> = {
  kl: 'KL 散度', loss: '损失', cross_entropy: '交叉熵', top1: 'Top-1 一致率', top1_agreement: 'Top-1 一致率', top3_agreement: 'Top-3 命中率', top5_agreement: 'Top-5 命中率', sym_top1_agreement: 'Top-1 一致率 · 镜像集成', mse: '价值 MSE', vmse: '价值 MSE', win_rate: '胜率',
  min: '训练耗时（分钟）', wall_top1_agreement: 'Top-1 一致率 · 放墙', avg_loss: '平均损失', policy_loss: '策略损失', value_loss: '价值损失', entropy: '策略熵', policy_cross_entropy: '策略交叉熵', training_batch_accuracy: '教师动作一致率', validation_expert_accuracy: '教师动作一致率',
}
/** R3.kl: measured on the part of the data set R3 that was held out; train_kl: on the training data. */
const parts = (m: string) => { const [, set, train, name] = /^(?:([A-Z]\d+)\.)?(train_)?(.+)$/.exec(m)!; return { set, train: !!train, name } }
/** A recorded metric in words, and with the name it has in the record. */
export const metricName = (m: string) => { const { set, name } = parts(m); return METRICS[name] ? `${METRICS[name]}${set ? ` · ${set}` : ''}` : m }
export const metricTitle = (m: string) => (metricName(m) === m ? m : `${metricName(m)}（${m}）`)
/** What a curve was measured on, as the training programs write it. */
export function split(metric: string, axis: string) {
  const { set, train, name } = parts(metric)
  if (name === 'min' || name === 'seconds') return ''
  if (axis === 'episode') return name === 'win_rate' || name === 'game_length' ? '训练期间对弈评测' : '训练过程统计'
  if (axis === 'update') return name.startsWith('validation_') ? '验证集' : '训练批次'
  return train || name === 'loss' ? '训练集' : set ? `验证集：${set} 留出对局` : '验证集：留出对局'
}
