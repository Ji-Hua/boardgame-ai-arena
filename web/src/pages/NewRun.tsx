import { useMemo, useState } from 'react'
import { Link, useLoaderData, useNavigate, useSearchParams, type LoaderFunctionArgs } from 'react-router-dom'
import { get, post, type ExperimentLine, type JobDraft, type JobOptions, type JobStarted } from '../api'
import { t } from '../lang'
import { changes, flatten } from '../ui/config'
import { experimentPath, Page, runPath } from '../ui/parts'
import { readToken, Token } from '../ui/token'

/** What the form starts from is part of the address: an earlier run (from), a model to rate (model), or a kind of run (kind, file). */
export async function loader({ request: { signal, url } }: LoaderFunctionArgs) {
  const asked = new URL(url).searchParams, from = asked.get('from'), model = asked.get('model'), file = asked.get('file')
  const [options, experiments] = await Promise.all([get<JobOptions>('jobs/options', signal), get<ExperimentLine[]>('experiments', signal)])
  const kind = asked.get('kind') ?? options.entries[0]?.id
  const query = from ? `run=${encodeURIComponent(from)}` : model ? `model=${encodeURIComponent(model)}` : `entry=${encodeURIComponent(kind)}${file ? `&template=${encodeURIComponent(file)}` : ''}`
  return { options, experiments, draft: await get<JobDraft>(`jobs/draft?${query}`, signal), from, model, file }
}

const KINDS: Record<string, string> = t({ train: '训练', evaluate: '评测', collect: '数据采集' }, { train: 'Training', evaluate: 'Evaluation', collect: 'Data collection' })
const RESOURCES = [['cpus', t('CPU 核数', 'CPU cores')], ['memory_gb', t('内存（GB）', 'Memory (GB)')], ['timeout_h', t('时限（小时）', 'Time limit (hours)')]] as const

export function Component() {
  const { options, experiments, draft: first, from, model, file } = useLoaderData() as Awaited<ReturnType<typeof loader>>
  // The loader gives a new draft whenever the address changes; the form is then built again (the key below).
  return <Form key={JSON.stringify([from, model, file, first.entry])} options={options} experiments={experiments} first={first} from={from} model={model} file={file} />
}

function Form({ options, experiments, first, from, model, file }: { options: JobOptions; experiments: ExperimentLine[]; first: JobDraft; from: string | null; model: string | null; file: string | null }) {
  const navigate = useNavigate(), [, setParams] = useSearchParams()
  const [draft, setDraft] = useState(first), [token, setToken] = useState(readToken), [state, setState] = useState<'idle' | 'starting' | string>('idle'), [started, setStarted] = useState<string | null>(null)
  const entry = options.entries.find(e => e.id === draft.entry), set = (change: Partial<JobDraft>) => setDraft(d => ({ ...d, ...change }))
  const broken = useMemo(() => {
    if (draft.format !== 'json') return draft.config.trim() ? null : t('配置不能为空。', 'The configuration must not be empty.')
    try { const value: unknown = JSON.parse(draft.config); return value !== null && typeof value === 'object' && !Array.isArray(value) ? null : t('配置必须是一个 JSON 对象。', 'The configuration must be a JSON object.') } catch (error) { return t(`JSON 格式有误：${(error as Error).message}`, `Not valid JSON: ${(error as Error).message}`) }
  }, [draft.config, draft.format])
  const changed = useMemo(() => (from && !broken ? changes(flatten(first.config), flatten(draft.config)) : []), [from, broken, first.config, draft.config])
  const steps = draft.on_success.join('\n')

  async function start() {
    setState('starting')
    try {
      const answer = await post<JobStarted>('jobs', { ...draft, experiment: draft.experiment || null, token })
      if (answer.known) navigate(runPath(answer.id)); else { setStarted(answer.id); setState('idle') }
    } catch (error) { setState(t(`提交失败：${error instanceof Error ? error.message : '原因未知'}`, `Could not start the run: ${error instanceof Error ? error.message : 'unknown cause'}`)) }
  }

  return (
    <Page title={from ? t('复制运行并修改', 'Run again with changes') : model ? t('天梯评测', 'Rate on the ladder') : t('新建运行', 'New run')}>
      {from && <p className="muted">{t('以 ', 'Starts from the settings of ')}<Link to={runPath(from)} className="code">{from}</Link>{t(' 的设置为起点；修改后作为新的运行提交，原运行不受影响。', '; it is started as a new run, and the earlier run stays as it is.')}</p>}
      {!options.writes && <p className="error">{t('Job 控制器当前不接受提交。', 'The Job controller does not accept submissions at the moment.')}</p>}
      <form className="card setup job" onSubmit={e => { e.preventDefault(); void start() }}>
        <label>{t('运行类型', 'Kind of run')} <select value={draft.entry} disabled={!!from || !!model} onChange={e => setParams({ kind: e.target.value })}>
          {Object.entries(KINDS).map(([kind, title]) => <optgroup key={kind} label={title}>{options.entries.filter(e => e.kind === kind).map(e => <option key={e.id} value={e.id}>{e.title}</option>)}</optgroup>)}
        </select></label>
        {entry?.about && <details className="muted"><summary>{t('配置说明（来自 Job 控制器）', 'About the configuration (from the Job controller)')}</summary><p>{entry.about}</p></details>}
        {!from && !model && entry && entry.templates.length > 0 && <label>{t('配置模板', 'Configuration file')} <select value={file ?? ''} onChange={e => setParams(e.target.value ? { kind: draft.entry, file: e.target.value } : { kind: draft.entry })}>
          <option value="">{draft.format === 'yaml' ? t('请选择', 'choose one') : t('空白示例', 'blank example')}</option>{entry.templates.map(f => <option key={f} value={f}>{f}</option>)}</select></label>}
        <div className="pair">
          <label>{t('名称', 'Name')} <input value={draft.name} maxLength={80} pattern="[A-Za-z0-9][A-Za-z0-9._\-]*" placeholder={draft.entry} onChange={e => set({ name: e.target.value })} /></label>
          <label>{t('所属实验', 'Experiment')} <input value={draft.experiment ?? ''} maxLength={80} list="experiments" pattern="[A-Za-z0-9][A-Za-z0-9._\-]*" onChange={e => set({ experiment: e.target.value })} />
            <datalist id="experiments">{experiments.map(e => <option key={e.id} value={e.id}>{e.title}</option>)}</datalist></label>
        </div>
        <label>{t(`配置（${draft.format.toUpperCase()}）`, `Configuration (${draft.format.toUpperCase()})`)}
          <textarea className="code" rows={Math.min(28, Math.max(8, draft.config.split('\n').length + 1))} spellCheck={false} value={draft.config} aria-invalid={!!broken} onChange={e => set({ config: e.target.value })} /></label>
        {broken && <p className="error">{broken}</p>}
        {from && !broken && (changed.length ? <table className="changes"><caption>{t(`与原运行相比修改了 ${changed.length} 项`, `${changed.length} settings changed from the earlier run`)}</caption>
          <thead><tr><th>{t('参数', 'Setting')}</th><th>{t('原运行', 'Earlier run')}</th><th>{t('新运行', 'New run')}</th></tr></thead>
          <tbody>{changed.map(c => <tr key={c.key}><td className="code">{c.key}</td><td className="code">{c.before ?? '—'}</td><td className="code">{c.after ?? '—'}</td></tr>)}</tbody></table>
          : <p className="muted">{t('配置与原运行完全一致。', 'The configuration is identical to the earlier run.')}</p>)}
        <div className="pair three">
          {RESOURCES.map(([key, title]) => <label key={key}>{title} <input type="number" required step="any" min={options.ranges[key]?.low} max={options.ranges[key]?.high} value={draft[key]} onChange={e => set({ [key]: Number(e.target.value) } as Partial<JobDraft>)} /></label>)}
          <label>{t('优先级（−10 到 10）', 'Priority (−10 to 10)')} <input type="number" required step={1} min={-10} max={10} value={draft.priority} onChange={e => set({ priority: Number(e.target.value) })} /></label>
        </div>
        <p className="muted">{entry?.gpu ? t(`占用 GPU${options.gpu ? `（${options.gpu}）` : ''}：同一时间只运行一个 GPU 任务，其余排队。`, `Uses the GPU${options.gpu ? ` (${options.gpu})` : ''}: one GPU run at a time, the others wait in the queue.`) : t(`不占用 GPU：最多同时运行 ${options.cpu_runs ?? '若干'} 个。`, `Does not use the GPU: at most ${options.cpu_runs ?? 'a few'} run at once.`)}
          {options.source && <>{t(' 代码版本 ', ' Code version ')}<span className="code">{options.source.slice(0, 12)}</span>{t('。', '.')}</>}</p>
        {entry?.follow_ups && <label>{t('成功后的后续步骤（每行一个，可留空）', 'Steps after a success (one per line, may be empty)')}
          <textarea className="code" rows={2} spellCheck={false} value={steps} placeholder={'arena:calib-v1\ndiagnose'} onChange={e => set({ on_success: e.target.value.split('\n').map(s => s.trim()).filter(Boolean) })} />
          <span className="muted">{t('可用：arena:<评测协议>、diagnose、evaluate、holdout:<数据采集运行 ID>。训练成功后默认会自动做天梯定级。', 'Possible: arena:<gate protocol>, diagnose, evaluate, holdout:<id of a collection run>. A training that succeeds is rated on the ladder by default.')}</span></label>}
        <Token value={token} onChange={setToken} />
        <p><button className="go" disabled={state === 'starting' || !!broken || !token || !options.writes}>{state === 'starting' ? t('提交中…', 'Starting…') : t('提交运行', 'Start the run')}</button>
          {state !== 'idle' && state !== 'starting' && <span className="error"> {state}</span>}</p>
        {started && <p role="status">{t('已提交，运行 ID ', 'Started as ')}<span className="code">{started}</span>{t('。记录同步后（最多 10 分钟）可在', '. Once the records are copied (at most 10 minutes) it is listed under ')}{draft.experiment ? <Link to={experimentPath(draft.experiment)}>{t('所属实验', 'its experiment')}</Link> : <Link to="/experiments">{t('实验', 'Experiments')}</Link>}{t('中查看。', '.')}</p>}
      </form>
    </Page>
  )
}
