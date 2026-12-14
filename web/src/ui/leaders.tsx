import { Link } from 'react-router-dom'
import type { RankedPlayer } from '../api'
import { t } from '../lang'
import { how, percent } from '../text'
import { Coverage, modelPath } from './parts'
/** The best models of the ranking, used by its list. */
export function Leaders({ players, stick, title }: { players: RankedPlayer[]; stick: 'd2' | 'd3'; title: string }) {
  const top = players.filter(p => p.leading), best = top[0]?.[stick]
  return (
    <section className="card"><h2>{title}</h2>
      {best ? <>
        <p className="big">{top.slice(0, 2).map((p, i) => <span key={p.player}>{i > 0 && t('、', ', ')}<Link to={modelPath(p.model.sha256)}>{p.model.name}</Link></span>)}{top.length > 2 && t(` 等 ${top.length} 个`, ` and others, ${top.length} in all`)}</p>
        <p>{how(top[0])} · {t(`对 Minimax ${stick.toUpperCase()} 胜率`, `win rate vs Minimax ${stick.toUpperCase()}`)} {percent(best.rate)}%{best.error !== null && ` ±${percent(best.error)}`}{top.length > 1 && t(' · 上述模型之间的差异证据不足', ' · not enough evidence of a difference between these models')}</p>
        <Coverage sets={top[0].sets} label={t(`${top[0].model.name} 评测覆盖`, `Evaluation coverage of ${top[0].model.name}`)} />
      </> : <p>{t('评测样本不足', 'Not enough evaluation games')}</p>}
    </section>
  )
}
