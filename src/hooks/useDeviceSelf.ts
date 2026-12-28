import { useEffect, useSyncExternalStore } from 'react'
import { deviceApiClient, type DeviceSelf } from '@/lib/api'

const POLL_MS = 15_000

/* GET /device/v1/self, read once for every screen that needs it: re-read
 * every 15s and when the window regains focus while anything is mounted.
 * Null until read, and after a failed read (unknown rather than stale). */
let current: DeviceSelf | null = null
const listeners = new Set<() => void>()
let users = 0
let stop: (() => void) | null = null

const set = (value: DeviceSelf | null) => {
  current = value
  listeners.forEach((l) => l())
}

function start() {
  let stopped = false
  const check = () => {
    deviceApiClient.getSelf()
      .then((s) => { if (!stopped) set(s) })
      .catch((e) => {
        console.warn('[DeviceSelf] read failed:', (e as { code?: string }).code ?? (e as Error).message)
        if (!stopped) set(null)
      })
  }
  check()
  const interval = setInterval(check, POLL_MS)
  window.addEventListener('focus', check)
  return () => {
    stopped = true
    clearInterval(interval)
    window.removeEventListener('focus', check)
  }
}

const subscribe = (listener: () => void) => {
  listeners.add(listener)
  return () => listeners.delete(listener)
}

/** This managed device as the backend knows it; null until read, or when
 * `enabled` is false (user mode, or a device not active yet). */
export function useDeviceSelf(enabled: boolean): DeviceSelf | null {
  const value = useSyncExternalStore(subscribe, () => current)
  useEffect(() => {
    if (!enabled) return
    if (users++ === 0) stop = start()
    return () => {
      if (--users === 0) {
        stop?.()
        stop = null
      }
    }
  }, [enabled])
  return enabled ? value : null
}
