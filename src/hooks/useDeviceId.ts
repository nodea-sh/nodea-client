import { useEffect, useState } from 'react'
import { invoke } from '@tauri-apps/api/core'
import { isDemoMode, mockInvoke } from '@/lib/mockTauri'

/** This device's id (the node's, as the backend knows it); null until read. */
export function useDeviceId(): string | null {
  const [id, setId] = useState<string | null>(null)
  useEffect(() => {
    let cancelled = false
    ;(isDemoMode() ? mockInvoke : invoke)<string>('get_device_id')
      .then((d) => !cancelled && setId(d))
      .catch(console.error)
    return () => { cancelled = true }
  }, [])
  return id
}
