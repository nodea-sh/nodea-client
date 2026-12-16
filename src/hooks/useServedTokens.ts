import { useEffect, useState } from 'react'
import { apiClient } from '@/lib/api'
import { useDeviceId } from '@/hooks/useDeviceId'

const POLL_MS = 30_000

/** Tokens this device served, hourly over the last day (oldest first); null
 * until read. */
export function useServedTokens(): number[] | null {
  const deviceId = useDeviceId()
  const [values, setValues] = useState<number[] | null>(null)
  useEffect(() => {
    if (!deviceId) return
    let cancelled = false
    const refresh = () =>
      apiClient.getGeneratedTokens('1d', deviceId)
        .then((s) => !cancelled && setValues(s.map((x) => x.value)))
        .catch(console.error)
    refresh()
    const t = setInterval(refresh, POLL_MS)
    return () => { cancelled = true; clearInterval(t) }
  }, [deviceId])
  return values
}
