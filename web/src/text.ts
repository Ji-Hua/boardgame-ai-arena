import { lang, t } from './lang'

/** How values are written everywhere on the website. */
export const percent = (x: number) => (100 * x).toFixed(1)
export const signed = (x: number) => `${x > 0 ? '+' : x < 0 ? '−' : ''}${Math.abs(100 * x).toFixed(1)}`
/** A difference as its 95 % interval, in points. */
export const interval = (d: { difference: number; error: number }) => `[${signed(d.difference - d.error)}, ${signed(d.difference + d.error)}]`
export const count = (n: number) => n.toLocaleString(t('zh-CN', 'en-US'))
/** Large numbers: 570 万 in Chinese, 5.7M in English. */
export const millions = (n: number) => (lang === 'en' ? (n >= 1e6 ? `${Number((n / 1e6).toFixed(1))}M` : n >= 1e4 ? `${Math.round(n / 1e3)}k` : count(n)) : n >= 1e4 ? `${count(Math.round(n / 1e4))} 万` : count(n))
/** A number with its unit: 570 万参数, 4,128 参数; 5.7M parameters, 4,128 parameters. */
export const many = (n: number, unit: string) => (n >= 1e4 && lang === 'zh' ? `${millions(n)}${unit}` : `${millions(n)} ${unit}`)
export const bytes = (n: number) => (n >= 1 << 20 ? `${(n / (1 << 20)).toFixed(1)} MB` : `${Math.ceil(n / 1024)} KB`)

export function time(seconds: number | null | undefined) {
  if (!seconds) return t('时间未记录', 'time not recorded')
  const d = new Date(seconds * 1000), now = new Date()
  const clock = d.toLocaleTimeString(t('zh-CN', 'en-GB'), { hour: '2-digit', minute: '2-digit', hour12: false })
  const day = t(`${d.getMonth() + 1}月${d.getDate()}日`, d.toLocaleDateString('en-US', { month: 'short', day: 'numeric' }))
  if (d.toDateString() === now.toDateString()) return t(`今天 ${clock}`, `today ${clock}`)
  return d.getFullYear() === now.getFullYear() ? `${day} ${clock}` : t(`${d.getFullYear()}年${day}`, `${day}, ${d.getFullYear()}`)
}

export function duration(from: number | null | undefined, to: number | null | undefined) {
  if (!from || !to || to < from) return null
  const minutes = Math.round((to - from) / 60)
  return minutes < 1 ? t('不到 1 分钟', 'under 1 min') : minutes < 60 ? t(`${minutes} 分钟`, `${minutes} min`) : t(`${Math.floor(minutes / 60)} 小时 ${minutes % 60} 分`, `${Math.floor(minutes / 60)} h ${minutes % 60} min`)
}

/** A length of time as people say it. */
export const seconds = (s: number) => (s < 1 ? `${Number((s * 1000).toPrecision(2))} ${t('毫秒', 'ms')}` : s < 90 ? `${Number(s.toPrecision(2))} ${t('秒', 's')}` : s < 5400 ? `${Math.round(s / 60)} ${t('分钟', 'min')}` : `${Number((s / 3600).toPrecision(2))} ${t('小时', 'h')}`)

export const STATUS: Record<string, string> = t({
  running: '运行中', preparing: '准备中', queued: '排队中', succeeded: '已完成', failed: '失败', interrupted: '已中断', cancelled: '已取消', unknown: '状态未知',
}, {
  running: 'running', preparing: 'preparing', queued: 'queued', succeeded: 'succeeded', failed: 'failed', interrupted: 'interrupted', cancelled: 'cancelled', unknown: 'status unknown',
})
export const KIND: Record<string, string> = t({ training: '训练', evaluation: '评测', diagnosis: '诊断' }, { training: 'training', evaluation: 'evaluation', diagnosis: 'diagnosis' })
export const PURPOSE: Record<string, string> = t({ daily: '开发开局集', acceptance: '验收开局集', retired: '历史开局集' }, { daily: 'development openings', acceptance: 'acceptance openings', retired: 'retired openings' })
export const ACTIVE = new Set(['running', 'queued', 'preparing'])

export function how(s: { search: string | null; simulations: number | null; settings?: Record<string, unknown> }) {
  const base = s.search ? `${s.search === 'puct' ? 'PUCT' : 'Gumbel'} ${s.simulations}` : t('无搜索', 'no search')
  const extra = Object.entries(s.settings ?? {}).map(([k, v]) =>
    k === 'mirror' ? t('镜像集成', 'mirror ensemble') : k === 'value_model' ? t('外部价值网络', 'external value network') : `${k}=${typeof v === 'object' ? JSON.stringify(v) : v}`)
  return [base, ...extra].join(' + ')
}

const METRICS: Record<string, string> = t({
  kl: 'KL 散度', loss: '损失', cross_entropy: '交叉熵', top1: 'Top-1 一致率', top1_agreement: 'Top-1 一致率', top3_agreement: 'Top-3 命中率', top5_agreement: 'Top-5 命中率', sym_top1_agreement: 'Top-1 一致率 · 镜像集成', mse: '价值 MSE', vmse: '价值 MSE', win_rate: '胜率',
  min: '训练耗时（分钟）', wall_top1_agreement: 'Top-1 一致率 · 放墙', avg_loss: '平均损失', policy_loss: '策略损失', value_loss: '价值损失', entropy: '策略熵', policy_cross_entropy: '策略交叉熵', training_batch_accuracy: '教师动作一致率', validation_expert_accuracy: '教师动作一致率',
}, {
  kl: 'KL divergence', loss: 'loss', cross_entropy: 'cross-entropy', top1: 'top-1 agreement', top1_agreement: 'top-1 agreement', top3_agreement: 'top-3 accuracy', top5_agreement: 'top-5 accuracy', sym_top1_agreement: 'top-1 agreement · mirror ensemble', mse: 'value MSE', vmse: 'value MSE', win_rate: 'win rate',
  min: 'training time (minutes)', wall_top1_agreement: 'top-1 agreement · walls', avg_loss: 'mean loss', policy_loss: 'policy loss', value_loss: 'value loss', entropy: 'policy entropy', policy_cross_entropy: 'policy cross-entropy', training_batch_accuracy: 'teacher-move agreement', validation_expert_accuracy: 'teacher-move agreement',
})
/** R3.kl: measured on the part of the data set R3 that was held out; train_kl: on the training data. */
const parts = (m: string) => { const [, set, train, name] = /^(?:([A-Z]\d+)\.)?(train_)?(.+)$/.exec(m)!; return { set, train: !!train, name } }
/** A recorded metric in words, and with the name it has in the record. */
export const metricName = (m: string) => { const { set, name } = parts(m); return METRICS[name] ? `${METRICS[name]}${set ? ` · ${set}` : ''}` : m }
export const metricTitle = (m: string) => (metricName(m) === m ? m : t(`${metricName(m)}（${m}）`, `${metricName(m)} (${m})`))
/** What a curve was measured on, as the training programs write it. */
export function split(metric: string, axis: string) {
  const { set, train, name } = parts(metric)
  if (name === 'min' || name === 'seconds') return ''
  if (axis === 'episode') return name === 'win_rate' || name === 'game_length' ? t('训练期间对弈评测', 'games played during training') : t('训练过程统计', 'training statistics')
  if (axis === 'update') return name.startsWith('validation_') ? t('验证集', 'validation set') : t('训练批次', 'training batches')
  return train || name === 'loss' ? t('训练集', 'training set') : set ? t(`验证集：${set} 留出对局`, `validation set: held-out games of ${set}`) : t('验证集：留出对局', 'validation set: held-out games')
}
