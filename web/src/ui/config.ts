/** Configurations are nested JSON, or text for the oldest runs. Both become 'a.b.c' → value, so two can be compared line by line. */
export function flatten(text: string | null): Map<string, string> {
  const out = new Map<string, string>()
  if (!text) return out
  let value: unknown
  try { value = JSON.parse(text) } catch {
    for (const line of text.split('\n')) { const m = line.match(/^(\s*[\w.-]+):\s*(.+?)\s*(#.*)?$/); if (m) out.set(m[1].trim(), m[2]) }
    return out
  }
  const walk = (v: unknown, path: string) => {
    if (v !== null && typeof v === 'object' && Object.keys(v).length) for (const [k, inner] of Object.entries(v)) walk(inner, path ? `${path}.${k}` : k)
    else out.set(path, typeof v === 'string' ? v : JSON.stringify(v))
  }
  walk(value, '')
  return out
}

export function changes(before: Map<string, string>, after: Map<string, string>) {
  return [...new Set([...before.keys(), ...after.keys()])].filter(k => before.get(k) !== after.get(k)).map(key => ({ key, before: before.get(key), after: after.get(key) }))
}
