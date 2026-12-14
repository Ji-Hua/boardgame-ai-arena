import { expect, test } from 'vitest'
import { changes, flatten } from '../src/ui/config'

test('nested JSON and the old YAML text become comparable lines', () => {
  expect([...flatten('{"a": {"b": 1, "c": []}, "d": "x"}')]).toEqual([['a.b', '1'], ['a.c', '[]'], ['d', 'x']])
  expect([...flatten('lr: 0.1  # fast\n\ngames: 5')]).toEqual([['lr', '0.1'], ['games', '5']])
  expect(flatten(null).size).toBe(0)
})

test('only differences remain, in either direction', () => {
  expect(changes(new Map([['a', '1'], ['b', '2']]), new Map([['a', '1'], ['c', '3']]))).toEqual([{ key: 'b', before: '2', after: undefined }, { key: 'c', before: undefined, after: '3' }])
})
