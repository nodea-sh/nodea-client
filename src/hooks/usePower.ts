import { useCallback, useEffect, useState } from 'react'
import { invoke } from '@tauri-apps/api/core'
import { listen } from '@tauri-apps/api/event'
import { isDemoMode, mockInvoke, mockListen } from '@/lib/mockTauri'

/* Mirrors ai4all_tauri::power::PowerView (src-tauri/src/power.rs): Settings ›
 * Only while plugged in, and whether sharing is paused for the battery. */
export interface PowerView {
  /** False on a desktop: the setting has nothing to act on. */
  has_battery: boolean
  on_battery: boolean
  plugged_in_only: boolean
  paused_for_battery: boolean
}

const inv = <T,>(command: string, args?: Record<string, unknown>) =>
  (isDemoMode() ? mockInvoke : invoke)<T>(command, args)

/** The power state, kept current by the node's `power-changed` event; `view`
 * is null until the first answer. */
export function usePower() {
  const [view, setView] = useState<PowerView | null>(null)
  // Answered, or failed (web mode has no node): either way nothing to wait for.
  const [known, setKnown] = useState(false)

  useEffect(() => {
    let cancelled = false
    inv<PowerView>('get_power_state')
      .then((v) => !cancelled && setView(v))
      .catch(console.error)
      .finally(() => !cancelled && setKnown(true))
    const off = (isDemoMode() ? mockListen : listen)<PowerView>('power-changed', (e) => setView(e.payload))
    return () => {
      cancelled = true
      off.then((f) => f())
    }
  }, [])

  const setPluggedInOnly = useCallback((on: boolean) => {
    setView((v) => (v ? { ...v, plugged_in_only: on } : v))
    inv<PowerView>('set_plugged_in_only', { on }).then(setView).catch(console.error)
  }, [])

  return { view, known, setPluggedInOnly }
}
