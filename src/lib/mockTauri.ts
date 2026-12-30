// Mock Tauri API for demo mode
// This simulates the status indicator behavior without a real backend

import type { PoolView } from './api'
import { demoSearch } from '@/lib/demoSearch'
import { demoManagedStatus } from '@/lib/managed'

interface ConnectionStatus {
  type: 'Disconnected' | 'Connecting' | 'Connected' | 'Error' | 'Refused'
  message?: string
}

interface ModelStatus {
  type: 'NoModel' | 'Downloading' | 'Loading' | 'Ready' | 'Error'
  model_name?: string
  progress?: number
  message?: string
  downloaded_bytes?: number
  total_bytes?: number
  bytes_per_sec?: number
  started_at_ms?: number
  load_ms?: number | null
}

interface PoolPlacement {
  pool_id: string
  model_ref: string
  part: number
  of: number
  first_layer: number
  last_layer: number
  n_layer: number
}

export interface StatusSnapshot {
  connection: ConnectionStatus
  model: ModelStatus
  pool_placement?: PoolPlacement | null
}

// Event listener management
type EventCallback = (event: { payload: any }) => void
const eventListeners = new Map<string, Set<EventCallback>>()

// Current mock state
let currentConnectionStatus: ConnectionStatus = { type: 'Disconnected' }
let currentModelStatus: ModelStatus = { type: 'NoModel' }
let currentPoolPlacement: PoolPlacement | null = null

/** The commands the app invoked, for e2e assertions (tests/node-pool.spec.ts). */
const invoked: string[] = []
;(window as unknown as { __mockTauriInvoked: string[] }).__mockTauriInvoked = invoked

// Helper to emit events
const emitEvent = (eventName: string, payload: any) => {
  const listeners = eventListeners.get(eventName)
  if (listeners) {
    listeners.forEach(callback => {
      callback({ payload })
    })
  }
}

/** A click on the tray's Sharing item while sharing, as main.rs handles it
 * (tray_toggle_action): a pool member asks the app to confirm (US-066), any
 * other device disconnects right away. For e2e (tests/tray-settings-pause.spec.ts). */
;(window as unknown as { __mockTrayPause: () => void }).__mockTrayPause = () => {
  if (currentPoolPlacement) {
    emitEvent('pause-requested', null)
  } else {
    invoked.push('disconnect_grpc')
    emitEvent('sharing-changed', false)
  }
}

/** A check for updates the host answers on its own, as the tray's update
 * item does (app_updater::tray_clicked): the outcome arrives as an event.
 * For e2e (tests/managed.spec.ts). */
;(window as unknown as { __mockHostUpdateCheck: () => void }).__mockHostUpdateCheck = () => {
  mockInvoke('check_for_updates').then((outcome) => emitEvent('update://check-result', outcome))
}

// Simulate connection lifecycle
const simulateConnectionLifecycle = () => {
  // Start disconnected
  currentConnectionStatus = { type: 'Disconnected' }
  emitEvent('connection-status-changed', currentConnectionStatus)

  // After 2 seconds, start connecting
  setTimeout(() => {
    currentConnectionStatus = { type: 'Connecting' }
    emitEvent('connection-status-changed', currentConnectionStatus)

    // After 3 seconds, connect successfully
    setTimeout(() => {
      currentConnectionStatus = { type: 'Connected' }
      emitEvent('connection-status-changed', currentConnectionStatus)

      // Start model lifecycle AFTER connection is established
      // This simulates the real behavior where models only load when connected
      setTimeout(() => {
        simulateModelLifecycle()
      }, 2000)

      // Optionally simulate an error after 30 seconds
      setTimeout(() => {
        currentConnectionStatus = {
          type: 'Error',
          message: 'Demo: Simulated connection error'
        }
        emitEvent('connection-status-changed', currentConnectionStatus)

        // Reconnect after 5 seconds
        setTimeout(() => {
          currentConnectionStatus = { type: 'Connecting' }
          emitEvent('connection-status-changed', currentConnectionStatus)

          setTimeout(() => {
            currentConnectionStatus = { type: 'Connected' }
            emitEvent('connection-status-changed', currentConnectionStatus)
          }, 2000)
        }, 5000)
      }, 30000)
    }, 3000)
  }, 2000)
}

// Simulate model download and load
const simulateModelLifecycle = () => {
  // Start with no model
  currentModelStatus = { type: 'NoModel' }
  emitEvent('model-status-changed', currentModelStatus)

  // After 5 seconds, start downloading
  setTimeout(() => {
    const modelName = 'llama-3.2-1b'
    const totalBytes = Math.round(0.8 * 1024 ** 3)
    const downloading = (progress: number) => ({
      type: 'Downloading' as const,
      model_name: modelName,
      progress,
      downloaded_bytes: Math.round((totalBytes * progress) / 100),
      total_bytes: totalBytes,
      bytes_per_sec: progress > 0 ? Math.round(totalBytes * 0.12) : 0, // ~12%/s, the simulated pace
    })
    currentModelStatus = downloading(0)
    emitEvent('model-status-changed', currentModelStatus)

    // Simulate incremental download progress
    let progress = 0
    const progressInterval = setInterval(() => {
      progress += Math.floor(Math.random() * 15) + 5 // 5-20% increment
      if (progress >= 100) {
        progress = 100
        clearInterval(progressInterval)

        // Download complete, emit final 100%
        currentModelStatus = downloading(100)
        emitEvent('model-status-changed', currentModelStatus)

        // Start loading after download
        setTimeout(() => {
          currentModelStatus = {
            type: 'Loading',
            model_name: modelName,
            started_at_ms: Date.now()
          }
          emitEvent('model-status-changed', currentModelStatus)

          // Model ready after loading
          setTimeout(() => {
            currentModelStatus = {
              type: 'Ready',
              model_name: modelName,
              load_ms: 3000
            }
            emitEvent('model-status-changed', currentModelStatus)
          }, 3000)
        }, 500)
      } else {
        currentModelStatus = downloading(progress)
        emitEvent('model-status-changed', currentModelStatus)
      }
    }, 1000) // Update every second
  }, 5000)
}

const power = { plugged_in_only: true, paused_for_battery: false }

function powerView() {
  const params = new URLSearchParams(demoSearch())
  const hasBattery = params.get('battery') !== 'none'
  const onBattery = hasBattery && params.get('power') === 'battery'
  return {
    has_battery: hasBattery,
    on_battery: onBattery,
    plugged_in_only: power.plugged_in_only,
    paused_for_battery: power.paused_for_battery || (onBattery && power.plugged_in_only && params.get('phase') === 'paused'),
  }
}

// Mock Tauri invoke
export const mockInvoke = async <T>(command: string, args?: any): Promise<T> => {
  console.log(`[Mock Tauri] Invoking command: ${command}`, args)
  invoked.push(command)

  switch (command) {
    case 'get_all_status':
      return {
        connection: currentConnectionStatus,
        model: currentModelStatus,
        pool_placement: currentPoolPlacement,
      } as T

    case 'connect_grpc':
      // Don't restart lifecycle if already started, or if a phase is pinned via ?phase=
      if (currentConnectionStatus.type === 'Disconnected' && !getForcedPhase()) {
        simulateConnectionLifecycle()
      }
      return Promise.resolve() as T

    case 'disconnect_grpc':
      return Promise.resolve() as T

    case 'drain_and_disconnect_grpc':
      // The real command reports draining, waits for requests in progress,
      // then leaves the pool (src-tauri/src/main.rs).
      currentPoolPlacement = null
      emitEvent('pool-placement-changed', null)
      return Promise.resolve() as T

    case 'load_model_auto':
      // Don't restart lifecycle if already started
      if (currentModelStatus.type === 'NoModel') {
        simulateModelLifecycle()
      }
      return Promise.resolve('Model loading started' as any) as T

    case 'get_inference_backend':
      return 'Metal' as unknown as T

    case 'get_system_memory':
      // A 16 GB Apple Silicon Mac: Metal's working set is about two thirds.
      return { total_memory_mb: 16384, available_memory_mb: 9000, accelerator_memory_mb: 10923 } as unknown as T

    case 'get_device_id':
      return 'device-001' as unknown as T

    case 'get_p2p_status':
      return getForcedP2p() as unknown as T

    case 'nodea_usage':
      return getForcedUsage() as unknown as T

    case 'get_local_api':
      return localApiView() as unknown as T

    case 'set_local_api_enabled':
      localApi.enabled = Boolean((args as { enabled?: boolean } | undefined)?.enabled)
      return localApiView() as unknown as T

    case 'regenerate_local_token':
      localApi.token = nextLocalToken()
      return localApiView() as unknown as T

    case 'reveal_model_cache':
      console.log('[Mock Tauri] reveal_model_cache')
      return undefined as unknown as T

    case 'get_update_state':
      return getForcedUpdate() as unknown as T

    case 'check_for_updates': {
      // As the host: a managed policy can turn self-update off.
      if (demoManagedStatus().policy?.disable_self_update) return { outcome: 'disabled' } as unknown as T
      const update = getForcedUpdate()
      return (update.state === 'ready'
        ? { outcome: 'ready', version: update.version }
        : { outcome: 'up_to_date' }) as unknown as T
    }

    case 'restart_to_update':
      console.log('[Mock Tauri] restart_to_update')
      return undefined as unknown as T

    // Settings › Only while plugged in. ?power=battery puts the demo laptop on
    // battery; ?battery=none makes it a desktop.
    case 'get_power_state':
      return powerView() as unknown as T

    case 'set_plugged_in_only':
      power.plugged_in_only = Boolean((args as { on?: boolean } | undefined)?.on)
      if (!power.plugged_in_only) power.paused_for_battery = false
      emitEvent('power-changed', powerView())
      return powerView() as unknown as T

    case 'hold_sharing_for_battery':
      power.paused_for_battery = true
      emitEvent('power-changed', powerView())
      return undefined as unknown as T

    case 'clear_battery_pause':
      power.paused_for_battery = false
      emitEvent('power-changed', powerView())
      return undefined as unknown as T

    case 'open_main_window':
    case 'hide_tray_popover':
    case 'quit_app':
      console.log(`[Mock Tauri] ${command}`)
      return undefined as unknown as T

    // Managed mode via ?managed=<state> (src/lib/managed.ts).
    case 'managed_status':
      return demoManagedStatus() as unknown as T

    case 'device_access_token':
      return (demoManagedStatus().mode === 'managed' ? 'demo-device-token' : null) as unknown as T

    case 'get_model_cache_info':
      return {
        path: '~/Library/Application Support/Nodea/models',
        size_bytes: Math.round(4.9 * 1024 ** 3),
      } as unknown as T

    default:
      console.warn(`[Mock Tauri] Unknown command: ${command}`)
      return Promise.reject(`Unknown command: ${command}`)
  }
}

// Mock Tauri listen
export const mockListen = async <T>(
  eventName: string,
  callback: (event: { payload: T }) => void
): Promise<() => void> => {
  console.log(`[Mock Tauri] Listening to event: ${eventName}`)

  if (!eventListeners.has(eventName)) {
    eventListeners.set(eventName, new Set())
  }

  const listeners = eventListeners.get(eventName)!
  listeners.add(callback as EventCallback)

  // Return unlisten function
  return () => {
    listeners.delete(callback as EventCallback)
    console.log(`[Mock Tauri] Stopped listening to event: ${eventName}`)
  }
}

/**
 * Force a specific node phase via ?phase=<name> (with ?demo=true), so each
 * visual state (connecting/downloading/loading/serving/paused/stalled) can be
 * reached directly instead of waiting through the timed simulation. Used by
 * tests/node.spec.ts.
 */
const FORCED_MODEL_NAME = 'Llama 3.1 8B Instruct'
// Figures the forced phases report; tests/node.spec.ts asserts their rendering.
const FORCED_TOTAL_BYTES = 4 * 1024 ** 3
const FORCED_BYTES_PER_SEC = 32 * 1024 ** 2
const FORCED_LOAD_MS = 12_400

const getForcedPhase = (): string | null => {
  return new URLSearchParams(demoSearch()).get('phase')
}

/**
 * A pool this device is part 1 of 2 of, pinned with ?phase=part-downloading |
 * part-loading | pool-waiting | pool-serving | pool-degraded. The placement is
 * the Tauri status's; the pool (members, status) is what /v1/models reports,
 * served by mockApi.getOrgModels via demoPool().
 */
const DEMO_POOL_ID = 'pool-demo-1'
const DEMO_POOL_MODEL = 'bartowski/Llama-3.3-70B-Instruct-GGUF:Q4_K_M'
const DEMO_PART_BYTES = Math.round(19.8 * 1024 ** 3)
const DEMO_PLACEMENT: PoolPlacement = {
  pool_id: DEMO_POOL_ID,
  model_ref: DEMO_POOL_MODEL,
  part: 1,
  of: 2,
  first_layer: 0,
  last_layer: 39,
  n_layer: 80,
}

export const demoPool = (): { model_ref: string; pool: PoolView } | null => {
  const phase = getForcedPhase()
  if (!phase?.startsWith('pool-') && !phase?.startsWith('part-')) return null
  const officePc = {
    'part-downloading': 'downloading',
    'part-loading': 'loading',
    'pool-waiting': 'loading',
    'pool-serving': 'ready',
    'pool-degraded': 'failed',
  }[phase] ?? 'ready'
  const status = phase === 'pool-serving' ? 'ready' : phase === 'pool-degraded' ? 'degraded' : 'forming'
  const self = phase === 'part-downloading' ? 'downloading' : phase === 'part-loading' ? 'loading' : 'ready'
  // ?link=relay: the hops are down and the pool goes through Nodea (US-069).
  const relayed = new URLSearchParams(demoSearch()).get('link') === 'relay'
  const hop = (from: number, to: number) => relayed
    ? { from_position: from, to_position: to, link: 'down', medium: null, rtt_us: null, reason: 'unreachable' }
    : { from_position: from, to_position: to, link: 'up', medium: 'ethernet', rtt_us: 300, reason: null }
  return {
    model_ref: DEMO_POOL_MODEL,
    pool: {
      id: DEMO_POOL_ID,
      status,
      tokens_per_second: null,
      members: [
        { device_id: 'device-001', owner_id: 'demo-user', name: 'Demo MacBook', position: 0, role: 'head',
          layers: { first: 0, last: 39 }, status: self },
        { device_id: 'device-002', owner_id: 'demo-user-2', name: 'Office PC', position: 1, role: 'tail',
          layers: { first: 40, last: 79 }, status: officePc },
      ],
      link_mode: phase === 'pool-serving' && !relayed ? 'direct' : 'relay',
      link_pinned: false,
      hops: [hop(0, 1), hop(1, 0)],
    },
  }
}

/**
 * The updater's state via ?update=<downloading|ready|installing> (with
 * ?demo=true); idle otherwise. Used by tests/updates.spec.ts.
 */
const MOCK_UPDATE_VERSION = '26.11.3'

const getForcedUpdate = () => {
  switch (new URLSearchParams(demoSearch()).get('update')) {
    case 'downloading':
      return { state: 'downloading', version: MOCK_UPDATE_VERSION, progress: 40 }
    case 'ready':
      return { state: 'ready', version: MOCK_UPDATE_VERSION }
    case 'installing':
      return { state: 'installing', version: MOCK_UPDATE_VERSION, finishing_requests: true }
    default:
      return { state: 'idle' }
  }
}

/**
 * Nodea's usage via ?usage=<0-100|none>[&usageSource=cpu] (with ?demo=true);
 * an idle GPU otherwise. Used by tests/node.spec.ts.
 */
const getForcedUsage = () => {
  const params = new URLSearchParams(demoSearch())
  const raw = params.get('usage')
  // No ?usage= (or ?usage=live): a value that moves, so the demo looks alive.
  const live = 34 + 18 * Math.sin(Date.now() / 5000) + Math.random() * 10
  const percent = raw === 'none' ? null : raw === null || raw === 'live' ? live : Number(raw)
  return { source: params.get('usageSource') === 'cpu' ? 'cpu' : 'gpu', percent }
}

/**
 * Direct device links via ?p2p=<on|os_denied> (with ?demo=true); off
 * otherwise. Used by tests/node.spec.ts.
 */
const getForcedP2p = () => {
  const p2p = new URLSearchParams(demoSearch()).get('p2p')
  const peers = Number(new URLSearchParams(demoSearch()).get('peers') ?? (p2p === null ? 0 : 2))
  return { active: p2p !== null, connected_peers: peers, os_denied: p2p === 'os_denied' }
}

/**
 * Settings › Local API (US-071): off until switched on, or on from the start
 * with ?localApi=on; ?localApi=private puts it on in "Direct only" with three
 * requests refused in the last hour (P2P project 2 §10.5). Used by
 * tests/local-api.spec.ts.
 */
let localTokens = 0
const nextLocalToken = () => `nodea_local_demo${String(++localTokens).padStart(4, '0')}token${localTokens}f9a`
const localApiParam = new URLSearchParams(demoSearch()).get('localApi')
const localApi = {
  enabled: localApiParam === 'on' || localApiParam === 'private',
  token: nextLocalToken(),
}
const localApiView = () => ({
  enabled: localApi.enabled,
  url: localApi.enabled ? 'http://127.0.0.1:47615/openai/v1' : null,
  port: localApi.enabled ? 47615 : null,
  token: localApi.enabled ? localApi.token : null,
  served_last_hour: localApi.enabled ? 12 : 0,
  error: null,
  private_mode: localApiParam === 'private',
  private_refusals_last_hour: localApiParam === 'private' ? 3 : 0,
})

const applyForcedPhase = (phase: string) => {
  switch (phase) {
    case 'connecting':
      currentConnectionStatus = { type: 'Connecting' }
      currentModelStatus = { type: 'NoModel' }
      break
    case 'downloading':
      currentConnectionStatus = { type: 'Connected' }
      currentModelStatus = {
        type: 'Downloading',
        model_name: FORCED_MODEL_NAME,
        progress: 62,
        downloaded_bytes: Math.round(FORCED_TOTAL_BYTES * 0.62),
        total_bytes: FORCED_TOTAL_BYTES,
        bytes_per_sec: FORCED_BYTES_PER_SEC,
      }
      break
    case 'loading':
      currentConnectionStatus = { type: 'Connected' }
      currentModelStatus = { type: 'Loading', model_name: FORCED_MODEL_NAME, started_at_ms: Date.now() - 7_000 }
      break
    case 'serving':
      currentConnectionStatus = { type: 'Connected' }
      currentModelStatus = { type: 'Ready', model_name: FORCED_MODEL_NAME, load_ms: FORCED_LOAD_MS }
      localStorage.setItem('nodea.sharing', 'true')
      break
    case 'paused':
      currentConnectionStatus = { type: 'Connected' }
      currentModelStatus = { type: 'Ready', model_name: FORCED_MODEL_NAME, load_ms: FORCED_LOAD_MS }
      localStorage.setItem('nodea.sharing', 'false')
      break
    case 'stalled':
      currentConnectionStatus = { type: 'Connected' }
      currentModelStatus = { type: 'Error', model_name: FORCED_MODEL_NAME, message: 'Demo: the download failed' }
      break
    case 'offline':
      // The model is fine; only the coordinator is out of reach.
      currentConnectionStatus = { type: 'Error', message: 'Demo: no connection' }
      currentModelStatus = { type: 'Ready', model_name: FORCED_MODEL_NAME, load_ms: FORCED_LOAD_MS }
      break
    case 'refused':
      currentConnectionStatus = { type: 'Refused', message: 'Account is inactive' }
      currentModelStatus = { type: 'Ready', model_name: FORCED_MODEL_NAME, load_ms: FORCED_LOAD_MS }
      break
    case 'part-downloading':
      currentConnectionStatus = { type: 'Connected' }
      currentPoolPlacement = DEMO_PLACEMENT
      currentModelStatus = {
        type: 'Downloading',
        model_name: 'Llama-3.3-70B-Instruct-Q4_K_M.layers-0-39-of-80.gguf',
        progress: 25,
        downloaded_bytes: Math.round(DEMO_PART_BYTES * 0.25),
        total_bytes: DEMO_PART_BYTES,
        bytes_per_sec: FORCED_BYTES_PER_SEC,
      }
      break
    case 'part-loading':
      currentConnectionStatus = { type: 'Connected' }
      currentPoolPlacement = DEMO_PLACEMENT
      currentModelStatus = {
        type: 'Loading',
        model_name: 'Llama-3.3-70B-Instruct-Q4_K_M.layers-0-39-of-80.gguf',
        started_at_ms: Date.now() - 7_000,
      }
      break
    case 'pool-waiting':
    case 'pool-serving':
    case 'pool-degraded':
      currentConnectionStatus = { type: 'Connected' }
      currentPoolPlacement = DEMO_PLACEMENT
      currentModelStatus = {
        type: 'Ready',
        model_name: 'Llama-3.3-70B-Instruct-Q4_K_M.layers-0-39-of-80.gguf',
        load_ms: FORCED_LOAD_MS,
      }
      localStorage.setItem('nodea.sharing', 'true')
      break
    default:
      console.warn(`[Mock Tauri] Unknown forced phase: ${phase}`)
      return
  }
  emitEvent('connection-status-changed', currentConnectionStatus)
  emitEvent('model-status-changed', currentModelStatus)
  emitEvent('pool-placement-changed', currentPoolPlacement)
}

// Auto-start simulation when demo mode is enabled
export const initMockTauri = () => {
  const forced = getForcedPhase()
  if (forced) {
    console.log(`[Mock Tauri] Pinning phase: ${forced}`)
    applyForcedPhase(forced)
    return
  }

  console.log('[Mock Tauri] Initializing demo mode simulations')

  // Start connection lifecycle which will trigger model lifecycle when connected
  setTimeout(() => {
    simulateConnectionLifecycle()
  }, 1000)
}

export { isDemoMode } from './demoMode'
