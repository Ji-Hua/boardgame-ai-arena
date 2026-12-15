import type { components } from './api-types'
import { lang } from './lang'

/** The shapes the service answers with. Generated: change server/shapes.py, never these. */
type S = components['schemas']
export type Rate = S['Rate']
export type Strength = S['Strength']
export type Difference = S['Difference']
export type Change = S['Change']
export type ModelLine = S['ModelLine']
export type RankedPlayer = S['RankedPlayer']
export type Ranking = S['Ranking']
export type Goal = S['Goal']
export type Roadmap = S['Roadmap']
export type MapModel = S['MapModel']
export type MapDirection = S['MapDirection']
export type Sheet = S['Sheet']
export type Section = S['Section']
export type Table = S['Table']
export type Entry = S['Entry']
export type Choice = S['Choice']
export type Fact = S['Fact']
export type Stage = S['Stage']
export type Level = S['Level']
export type Chart = S['Chart']
export type Bar = S['Bar']
export type GoalHit = S['GoalHit']
export type ModelDetail = S['ModelDetail']
export type TrainedModel = S['TrainedModel']
export type ExperimentLine = S['ExperimentLine']
export type ExperimentDetail = S['ExperimentDetail']
export type ExperimentEdit = S['ExperimentEdit']
export type ExperimentRun = S['ExperimentRun']
export type RunLine = S['RunLine']
export type RunDetail = S['RunDetail']
export type ResultLine = S['ResultLine']
export type Series = S['Series']
export type Status = S['Status']
export type Tree = S['Tree']
export type TreeCard = S['TreeCard']
export type CardEdit = S['CardEdit']
export type SetRate = S['SetRate']
export type Changed = S['Changed']
export type Comparison = S['Comparison']
export type Protocol = S['Protocol']
export type Branch = S['Branch']
export type BranchEdit = S['BranchEdit']
export type Evidence = S['Evidence']
export type TreeResult = S['TreeResult']
export type Points = S['Points']
export type Point = S['Point']
export type Training = S['Training']
export type Dataset = S['Dataset']
export type DataRecipe = S['DataRecipe']
export type TrainingRecipe = S['TrainingRecipe']
export type Who = S['Who']
export type Search = S['Search']
export type Test = S['Test']
export type Network = S['Network']
export type NetworkUse = S['NetworkUse']
export type Progress = S['Progress']
export type Machine = S['Machine']
export type PlayerLine = S['PlayerLine']
export type GamePlayer = S['GamePlayer']
export type GameLine = S['GameLine']
export type GameList = S['GameList']
export type GameDetail = S['GameDetail']
export type Position = S['Position']
export type Review = S['Review']
export type Candidate = S['Candidate']
export type Thoughts = S['Thoughts']
export type Opponent = S['Opponent']
export type Match = S['Match']
export type JobOptions = S['JobOptions']
export type JobEntry = S['JobEntry']
export type JobDraft = S['JobDraft']
export type JobStarted = S['JobStarted']
export type JobLog = S['JobLog']

export class ApiError extends Error {
  constructor(readonly status: number, message: string) { super(message) }
}

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  // The service answers with the texts of the records in the language of the page.
  const answer = await fetch(`/api/${path}`, { ...init, headers: { ...(init?.headers as Record<string, string>), 'X-Lang': lang } })
  if (!answer.ok) {
    const detail = await answer.json().then(b => b?.detail, () => null)
    throw new ApiError(answer.status, typeof detail === 'string' ? detail : answer.statusText)
  }
  return answer.json() as Promise<T>
}

export const get = <T,>(path: string, signal?: AbortSignal) => call<T>(path, { signal })
export const post = <T,>(path: string, body?: unknown) =>
  call<T>(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: body === undefined ? undefined : JSON.stringify(body) })
export const patch = <T,>(path: string, body: unknown) =>
  call<T>(path, { method: 'PATCH', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })

export const curvesOf = (runs: string[], signal?: AbortSignal) =>
  get<Record<string, Series[]>>(`curves?${runs.map(r => `run=${encodeURIComponent(r)}`).join('&')}`, signal)
