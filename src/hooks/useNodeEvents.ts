import { useEffect, useRef, useSyncExternalStore } from 'react'
import { emit as emitToWindows, listen } from '@tauri-apps/api/event'
import type { NodePhase, NodeState } from '@/hooks/useNodePhase'
import type { P2pStatus } from '@/hooks/useP2pStatus'
import type { LocalApiView } from '@/hooks/useLocalApi'
import type { Tone } from '@/lib/nodeHealth'
import { isDemoMode } from '@/lib/mockTauri'
import { formatDuration } from '@/lib/utils'
import { isTauriApp } from '@/lib/platform'

/* A client-side log of what the node did while the app was open: phase
 * changes, sharing, direct links, the local API. Nothing here is invented:
 * every entry is a transition the app itself saw. (A log that survives
 * restarts needs the backend to keep one.) Demo mode seeds a short history
 * so the prototype isn't empty. */

export interface NodeEvent {
  at: number
  text: string
  tone: Tone
}

const MAX = 200
const SETTLE_MS = 1500
let events: NodeEvent[] = []
let servingSince: number | null = null
const listeners = new Set<() => void>()
const emit = () => listeners.forEach((l) => l())

/* The main window keeps the log; the tray popover, a second window with its
 * own copy of this module, shows the one it is sent. */
const SNAPSHOT_EVENT = 'node-events'
const SNAPSHOT_REQUEST = 'node-events-request'
interface Snapshot { events: NodeEvent[]; servingSince: number | null }

const broadcast = () => {
  if (isTauriApp()) emitToWindows<Snapshot>(SNAPSHOT_EVENT, { events, servingSince }).catch(console.error)
}

function push(text: string, tone: Tone, at = Date.now()) {
  events = [{ at, text, tone }, ...events].slice(0, MAX)
  emit()
  broadcast()
}

function setServingSince(at: number | null) {
  if (servingSince === at) return
  servingSince = at
  emit()
  broadcast()
}

if (isDemoMode()) {
  const m = 60_000
  const now = Date.now()
  events = [
    { at: now - 7 * m, text: 'Reconnected to Nodea after 8s', tone: 'ok' },
    { at: now - 8 * m, text: 'Lost the connection to Nodea', tone: 'warn' },
    { at: now - 52 * m, text: 'Local API turned on', tone: 'ok' },
    { at: now - 121 * m, text: 'Model loaded in 12.4s', tone: 'ok' },
    { at: now - 122 * m, text: 'Download finished · 4.0 GB', tone: 'busy' },
  ]
  servingSince = now - 121 * m
}

const subscribe = (l: () => void) => {
  listeners.add(l)
  return () => listeners.delete(l)
}

export function useNodeEvents(): { events: NodeEvent[]; servingSince: number | null } {
  const list = useSyncExternalStore(subscribe, () => events)
  const since = useSyncExternalStore(subscribe, () => servingSince)
  return { events: list, servingSince: since }
}

const PHASE_EVENT: Partial<Record<NodePhase, [string, Tone]>> = {
  connecting: ['Connecting to Nodea', 'busy'],
  downloading: ['Started downloading the model', 'busy'],
  loading: ['Loading the model into memory', 'busy'],
  paused: ['Sharing paused', 'idle'],
  stalled: ['The model stopped', 'bad'],
  offline: ['Lost the connection to Nodea', 'warn'],
  refused: ['Nodea refused this account', 'bad'],
  'no-models': ['Waiting for a model', 'idle'],
  'pool-waiting': ['Waiting for the pool', 'busy'],
  'pool-degraded': ['A device left the pool', 'warn'],
}

/** Call once per window, where the node state lives. The main window keeps
 * the log; `mirror` (the tray popover) shows the main window's instead. */
export function useRecordNodeEvents(node: NodeState, p2p: P2pStatus | null, api: LocalApiView | null,
                                    { mirror = false }: { mirror?: boolean } = {}) {
  useEffect(() => {
    if (!isTauriApp()) return
    if (!mirror) {
      const off = listen(SNAPSHOT_REQUEST, broadcast)
      return () => { off.then((f) => f()) }
    }
    const off = listen<Snapshot>(SNAPSHOT_EVENT, (e) => {
      events = e.payload.events
      servingSince = e.payload.servingSince
      emit()
    })
    off.then(() => emitToWindows(SNAPSHOT_REQUEST)).catch(console.error)
    return () => { off.then((f) => f()) }
  }, [mirror])

  const prev = useRef<{ phase?: NodePhase; offlineAt?: number; battery?: boolean; denied?: boolean; peers?: number; api?: boolean }>({})

  const mountedAt = useRef(Date.now())

  useEffect(() => {
    const p = prev.current
    if (mirror || p.phase === node.phase) return
    // Where the app starts is not a change: the hook begins at `connecting`
    // until the first status arrives, which takes a moment.
    const settling = Date.now() - mountedAt.current < SETTLE_MS
    if (settling) {
      if (node.phase === 'serving' && servingSince === null) setServingSince(Date.now())
      p.phase = node.phase
      return
    }
    {
      if (node.phase === 'serving') {
        if (p.phase === 'offline' && p.offlineAt) push(`Reconnected to Nodea after ${formatDuration(Date.now() - p.offlineAt)}`, 'ok')
        else if (p.phase === 'paused' && p.battery) push('Plugged in · sharing resumed', 'ok')
        else if (p.phase === 'paused') push('Sharing resumed', 'ok')
        else if (p.phase === 'loading' && node.loadMs !== undefined) push(`Model loaded in ${formatDuration(node.loadMs)}`, 'ok')
        else push('Serving', 'ok')
      } else if (node.phase === 'paused' && node.pausedForBattery) {
        push('On battery · sharing paused', 'idle')
      } else {
        const e = PHASE_EVENT[node.phase]
        if (e) push(e[0], e[1])
      }
    }
    if (node.phase === 'serving' && servingSince === null) setServingSince(Date.now())
    if (node.phase !== 'serving') setServingSince(null)
    p.offlineAt = node.phase === 'offline' ? Date.now() : undefined
    p.battery = node.pausedForBattery
    p.phase = node.phase
  }, [node.phase, node.loadMs])

  useEffect(() => {
    if (mirror || !p2p) return
    const p = prev.current
    if (p.denied === false && p2p.os_denied) push('macOS blocked local network access', 'warn')
    if (p.peers !== undefined && p.peers !== p2p.connected_peers) {
      push(p2p.connected_peers > p.peers
        ? `Linked directly to ${p2p.connected_peers} ${p2p.connected_peers === 1 ? 'peer' : 'peers'}`
        : `${p2p.connected_peers} direct ${p2p.connected_peers === 1 ? 'peer' : 'peers'} left`, 'idle')
    }
    p.denied = p2p.os_denied
    p.peers = p2p.connected_peers
  }, [p2p])

  useEffect(() => {
    if (mirror || !api) return
    const p = prev.current
    if (p.api !== undefined && p.api !== api.enabled) push(api.enabled ? 'Local API turned on' : 'Local API turned off', api.enabled ? 'ok' : 'idle')
    p.api = api.enabled
  }, [api])
}
