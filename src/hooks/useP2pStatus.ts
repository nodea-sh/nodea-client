import { useEffect, useState } from 'react'
import { invoke } from '@tauri-apps/api/core'
import { isDemoMode, mockInvoke } from '@/lib/mockTauri'

/* Mirrors nodea_node::p2p::P2pStatus: whether direct device links run, and
 * whether the OS blocks them (macOS Local Network privacy). */
export interface P2pStatus {
  active: boolean
  connected_peers: number
  os_denied: boolean
}

const POLL_MS = 10000

/** Polls the direct-link status; null until the first answer. */
export function useP2pStatus(): P2pStatus | null {
  const [status, setStatus] = useState<P2pStatus | null>(null)

  useEffect(() => {
    const inv = isDemoMode() ? mockInvoke : invoke
    let cancelled = false
    const refresh = async () => {
      try {
        const next = await inv<P2pStatus>('get_p2p_status')
        if (!cancelled) setStatus(next)
      } catch (err) {
        console.error(err)
      }
    }
    refresh()
    const interval = setInterval(refresh, POLL_MS)
    return () => {
      cancelled = true
      clearInterval(interval)
    }
  }, [])

  return status
}
