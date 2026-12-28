import { useEffect, useState } from 'react'
import { apiClient, deviceApiClient } from '@/lib/api'
import { useAuth } from '@/contexts/AuthContext'
import { useDeviceId } from '@/hooks/useDeviceId'

const POLL_MS = 30_000

/** Tokens this device served, hourly over the last day (oldest first); null
 * until read. A managed device reads them with its own token. */
export function useServedTokens(): number[] | null {
  const deviceId = useDeviceId()
  const { isManaged, managedStatus } = useAuth()
  // The device API answers only an active managed device.
  const blocked = isManaged && managedStatus?.state !== 'active'
  const [values, setValues] = useState<number[] | null>(null)
  useEffect(() => {
    if (!deviceId || blocked) return
    let cancelled = false
    const read = () => (isManaged ? deviceApiClient.getTokens('1d') : apiClient.getGeneratedTokens('1d', deviceId))
    const refresh = () =>
      read()
        .then((s) => !cancelled && setValues(s.map((x) => x.value)))
        .catch(console.error)
    refresh()
    const t = setInterval(refresh, POLL_MS)
    return () => { cancelled = true; clearInterval(t) }
  }, [deviceId, isManaged, blocked])
  return values
}
