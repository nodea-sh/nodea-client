import { useCallback, useEffect, useState } from 'react'
import { invoke } from '@tauri-apps/api/core'
import { isDemoMode, mockInvoke } from '@/lib/mockTauri'

/* Mirrors ai4all_tauri::local_api::LocalApiView (US-071). */
export interface LocalApiView {
  enabled: boolean
  /** Set while the port is open. */
  url: string | null
  port: number | null
  /** Set while it is on. */
  token: string | null
  served_last_hour: number
  /** Why it is not serving although on. */
  error: string | null
  /** The organization's "Direct only" (P2P project 2 §5.2). */
  private_mode: boolean
  /** Requests refused with private_route_unavailable in the last hour. */
  private_refusals_last_hour: number
}

const POLL_MS = 10000

const inv = <T,>(command: string, args?: Record<string, unknown>) =>
  (isDemoMode() ? mockInvoke : invoke)<T>(command, args)

/** The Local API's state, polled; null until the first answer. */
export function useLocalApi() {
  const [view, setView] = useState<LocalApiView | null>(null)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    let cancelled = false
    const refresh = () =>
      inv<LocalApiView>('get_local_api')
        .then((v) => !cancelled && setView(v))
        .catch(console.error)
    refresh()
    const interval = setInterval(refresh, POLL_MS)
    return () => {
      cancelled = true
      clearInterval(interval)
    }
  }, [])

  const run = useCallback(async (command: string, args?: Record<string, unknown>) => {
    setError(null)
    try {
      setView(await inv<LocalApiView>(command, args))
    } catch (err) {
      setError(String(err))
      inv<LocalApiView>('get_local_api').then(setView).catch(console.error)
    }
  }, [])

  return {
    view,
    error,
    setEnabled: (enabled: boolean) => run('set_local_api_enabled', { enabled }),
    regenerate: () => run('regenerate_local_token'),
  }
}

/** `nodea_local_…3f9a` */
export function maskToken(token: string): string {
  return `nodea_local_…${token.slice(-4)}`
}

export type SnippetKind = 'python' | 'javascript' | 'env' | 'curl'

export const SNIPPET_LABELS: Record<SnippetKind, string> = {
  python: 'Python',
  javascript: 'JavaScript',
  env: 'Environment',
  curl: 'curl',
}

/** Ready to paste, with the URL and the token filled in. */
export function snippet(kind: SnippetKind, url: string, token: string, model: string): string {
  switch (kind) {
    case 'python':
      return `from openai import OpenAI

client = OpenAI(base_url="${url}", api_key="${token}")
reply = client.chat.completions.create(
    model="${model}",
    messages=[{"role": "user", "content": "Hello"}],
)
print(reply.choices[0].message.content)`
    case 'javascript':
      return `import OpenAI from "openai";

const client = new OpenAI({ baseURL: "${url}", apiKey: "${token}" });
const reply = await client.chat.completions.create({
  model: "${model}",
  messages: [{ role: "user", content: "Hello" }],
});
console.log(reply.choices[0].message.content);`
    case 'env':
      return `export OPENAI_BASE_URL="${url}"
export OPENAI_API_KEY="${token}"`
    case 'curl':
      return `curl ${url}/chat/completions \\
  -H "Authorization: Bearer ${token}" \\
  -H "Content-Type: application/json" \\
  -d '{"model": "${model}", "messages": [{"role": "user", "content": "Hello"}]}'`
  }
}
