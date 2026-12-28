import { useEffect, useState } from 'react'
import { invoke } from '@tauri-apps/api/core'
import { emit, listen } from '@tauri-apps/api/event'
import { isDemoMode, mockInvoke, mockListen, initMockTauri } from '@/lib/mockTauri'
import { useAuth } from '@/contexts/AuthContext'
import { apiClient, type OrgModel } from '@/lib/api'
import { modelDisplayName } from '@/lib/recommendedModels'
import { poolLinkCopy } from '@/lib/pooling'
import { usePower } from '@/hooks/usePower'
import { demoSearch } from '@/lib/demoSearch'
import { initialSharing, isManaged } from '@/lib/managed'
import { useDeviceSelf } from '@/hooks/useDeviceSelf'

/* Existing backend shapes — see src-tauri/src/status.rs */
export interface ConnectionStatus {
  type: 'Disconnected' | 'Connecting' | 'Connected' | 'Error' | 'DeviceLimitReached' | 'Refused'
  message?: string
}
export interface ModelStatus {
  type: 'NoModel' | 'Downloading' | 'Loading' | 'Ready' | 'Error'
  model_name?: string
  progress?: number
  message?: string
  /** Downloading: 0 until the response gives a size */
  downloaded_bytes?: number
  total_bytes?: number
  bytes_per_sec?: number
  /** Loading: Unix ms */
  started_at_ms?: number
  /** Ready: null when nothing was loaded (already resident) */
  load_ms?: number | null
}
/** This device's part of a pool, from the Tauri status (src-tauri/src/status.rs
 * PoolPlacementView); null while it serves a whole model. */
export interface PoolPlacement {
  pool_id: string
  model_ref: string
  part: number
  of: number
  first_layer: number
  last_layer: number
  n_layer: number
}
/** A whole model resident on this device (src-tauri status.rs LoadedModelView). */
export interface LoadedModel {
  model_key: string
  model_name: string
  n_ctx?: number | null
  memory_mb?: number | null
}
interface StatusSnapshot {
  connection: ConnectionStatus
  model: ModelStatus
  pool_placement?: PoolPlacement | null
  /** Every whole model resident, oldest first; absent from an older app */
  loaded_models?: LoadedModel[]
}

/* This device's pool as the Node page shows it (spec §17.1): the placement is
 * the node's own; the other members and the pool's status are the backend's
 * (/v1/models `pooling.pools`, matched by pool id), unknown until read. */
export interface PoolInfo {
  part: number
  of: number
  firstLayer: number
  lastLayer: number
  modelName: string
  /** forming | ready | degraded | draining | dissolved; undefined until known */
  status?: string
  /** The other members' names, in pipeline order */
  others: string[]
  /** The other members that are not ready yet */
  waitingFor: string[]
  /** How this part's output reaches the next one (US-069); undefined until known */
  link?: string
}

export function poolInfo(placement: PoolPlacement | null | undefined, models: OrgModel[] | null): PoolInfo | undefined {
  if (!placement) return undefined
  const model = models?.find((m) => m.pooling?.pools.some((p) => p.id === placement.pool_id))
  const pool = model?.pooling?.pools.find((p) => p.id === placement.pool_id)
  const others = (pool?.members ?? [])
    .filter((m) => m.position !== placement.part - 1)
    .sort((a, b) => a.position - b.position)
  const name = (m: { name: string | null }) => m.name ?? 'another device'
  return {
    part: placement.part,
    of: placement.of,
    firstLayer: placement.first_layer,
    lastLayer: placement.last_layer,
    modelName: modelDisplayName(model?.ref ?? placement.model_ref),
    status: pool?.status,
    others: others.map(name),
    waitingFor: others.filter((m) => m.status !== 'ready').map(name),
    link: (pool && poolLinkCopy(pool, placement.part - 1)) ?? undefined,
  }
}

/* The phases the UI renders. Derived, never stored.
 *
 * `stalled` is the model failing (download or load). Connection problems are
 * their own phases: `offline` (can't reach the coordinator; retries on its
 * own) and `refused` (the server refused this account - deleted or
 * deactivated). Mapping every connection Error to `stalled` is how a leave in
 * the web console read as "The download stopped". */
export type NodePhase =
  | 'connecting'
  | 'downloading'
  | 'loading'
  | 'serving'
  | 'paused'
  | 'stalled'
  | 'offline'
  | 'refused'
  | 'no-models'
  /* A pool member whose part is loaded: waiting for the others to be ready,
   * or the pool lost a member and waits to be repaired (spec §17.1). */
  | 'pool-waiting'
  | 'pool-degraded'

/** The model is loaded and the Sharing toggle applies. */
export const isReadyPhase = (phase: NodePhase): boolean =>
  phase === 'serving' || phase === 'paused' || phase === 'pool-waiting' || phase === 'pool-degraded'

export interface NodeState {
  phase: NodePhase
  /** The model the backend assigned; undefined until a LoadModel names one */
  modelName?: string
  /** 0-100, only meaningful while downloading */
  downloadProgress: number
  /** Downloading only; 0 until known */
  downloadedBytes: number
  totalBytes: number
  bytesPerSec: number
  /** Whole seconds since loading started; undefined unless loading */
  loadElapsedS?: number
  /** How long the last load took; undefined when not timed */
  loadMs?: number
  /** What llama.cpp runs on: 'Metal' | 'Vulkan' | 'CPU'; undefined until known */
  backend?: string
  message?: string
  sharing: boolean
  setSharing: (on: boolean) => void
  /** Pause from any entry point (widget, Settings, tray): a pool member asks
   * for confirmation first (US-066), anything else pauses right away. */
  requestPause: () => void
  /** The pool pause confirmation is open */
  confirmingPause: boolean
  /** Close the confirmation: confirm drains then leaves, cancel changes nothing */
  resolvePause: (confirmed: boolean) => void
  retry: () => void
  /** Null while unknown; see derivePhase. */
  orgHasModels: boolean | null
  /** An enabled model of the organization, for the API examples. */
  orgModelRef: string | null
  /** Set while this device holds a part of a pooled model */
  pool?: PoolInfo
  /** Every whole model this device holds, oldest first */
  loadedModels: LoadedModel[]
  /** Paused by Settings › Only while plugged in; plugging in resumes. */
  pausedForBattery: boolean
}

const SHARING_KEY = 'nodea.sharing'

/* The organization the current connection was opened for. The backend binds
 * a node's session - and its device registration - to the organization at
 * connect time, and leaving an organization deletes that registration. So
 * joining or creating another one needs a fresh connection, even when the
 * old one still looks connected from here. Module-level so it survives the
 * layout unmounting during onboarding. */
let sessionOrganization: string | null = null

/* `orgHasModels` is false only once the organization's model list has been
 * read and has nothing enabled: the backend has nothing to send this node, so
 * "Connecting" would spin forever. Null while unknown. */
export function derivePhase(
  connection: ConnectionStatus | undefined,
  model: ModelStatus | undefined,
  sharing: boolean,
  accountInactive: boolean,
  orgHasModels: boolean | null = null,
  pool?: PoolInfo
): NodePhase {
  if (accountInactive || connection?.type === 'Refused') return 'refused'
  if (model?.type === 'Error') return 'stalled'
  if (connection?.type === 'Error') return 'offline'
  if (model?.type === 'Downloading') return 'downloading'
  if (model?.type === 'Loading') return 'loading'
  if (model?.type === 'Ready' && connection?.type === 'Connected') {
    if (!sharing) return 'paused'
    if (pool?.status === 'degraded') return 'pool-degraded'
    if (pool && (pool.status === 'forming' || pool.waitingFor.length > 0)) return 'pool-waiting'
    return 'serving'
  }
  if (!sharing) return 'paused'
  if (orgHasModels === false) return 'no-models'
  return 'connecting'
}

/** `passive`: a second window (the tray popover) reads and controls the node
 * but leaves the connection to the main window - it must not open one of its
 * own on mount, nor answer the tray's pool pause request. */
export function useNodePhase({ passive = false }: { passive?: boolean } = {}): NodeState {
  const demo = isDemoMode()
  const power = usePower()
  const { accountInactive, organization, managedStatus } = useAuth()
  // A managed device reads its organization's models with its own token
  // (GET /device/v1/self), and the host opens its connection.
  const managed = isManaged(managedStatus)
  const deviceSelf = useDeviceSelf(managed && managedStatus?.state === 'active')
  const organizationKey = organization ? (organization.uuid ?? String(organization.id)) : null
  const userModels = useOrgModels(organization !== null && !managed)
  const orgModels = managed ? deviceSelf?.models ?? null : userModels
  const enabledModel = orgModels?.find((m) => m.enabled) ?? null
  const orgHasModels = orgModels === null ? null : enabledModel !== null
  const [snapshot, setSnapshot] = useState<StatusSnapshot | null>(null)
  const [backend, setBackend] = useState<string>()
  const [confirmingPause, setConfirmingPause] = useState(false)
  // Bumped by the tray's Sharing item when a pool member asks to pause.
  const [pauseRequests, setPauseRequests] = useState(0)
  const [now, setNow] = useState(() => Date.now())
  const [sharing, setSharingState] = useState(() => {
    // The policy's default: the host connected, or not, by it at start.
    if (managed) return initialSharing(managedStatus, null)
    if (demo) {
      // ?phase=paused|serving (see mockTauri.ts) pins sharing before the
      // mock lifecycle even starts - reading localStorage here would be too
      // late, since the mock only updates it from an effect after mount.
      const forcedPhase = new URLSearchParams(demoSearch()).get('phase')
      if (forcedPhase === 'paused') return false
      if (forcedPhase === 'serving') return true
    }
    return localStorage.getItem(SHARING_KEY) !== 'false'
  })

  useEffect(() => {
    if (demo) initMockTauri()
    const inv = demo ? mockInvoke : invoke
    const lis = demo ? mockListen : listen
    let cancelled = false

    inv<StatusSnapshot>('get_all_status')
      .then((s) => {
        if (cancelled) return
        setSnapshot(s)
      })
      .catch(console.error)

    inv<string>('get_inference_backend')
      .then((b) => {
        if (!cancelled) setBackend(b)
      })
      .catch(console.error)

    const unlisten = [
      lis<ConnectionStatus>('connection-status-changed', (e) =>
        setSnapshot((p) => (p ? { ...p, connection: e.payload } : p))
      ),
      lis<ModelStatus>('model-status-changed', (e) =>
        setSnapshot((p) => (p ? { ...p, model: e.payload } : p))
      ),
      lis<PoolPlacement | null>('pool-placement-changed', (e) =>
        setSnapshot((p) => (p ? { ...p, pool_placement: e.payload } : p))
      ),
      lis<LoadedModel[]>('loaded-models-changed', (e) =>
        setSnapshot((p) => (p ? { ...p, loaded_models: e.payload } : p))
      ),
      // The tray's "Pause/Resume sharing" item (src-tauri/src/main.rs) calls
      // connect_grpc/disconnect_grpc directly and emits this so the app's own
      // Sharing toggle - a local preference this hook doesn't otherwise
      // re-derive from connection state - doesn't go stale.
      lis<boolean>('sharing-changed', (e) => {
        setSharingState(e.payload)
        localStorage.setItem(SHARING_KEY, String(e.payload))
      }),
      // The tray's Sharing item on a pool member: it leaves the pause to the
      // app's confirmation (US-066) instead of disconnecting.
      lis<null>('pause-requested', () => {
        if (!passive) setPauseRequests((n) => n + 1)
      }),
    ]

    return () => {
      cancelled = true
      unlisten.forEach((p) => p.then((off) => off()))
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [demo])

  // Connect once the status is known, and reconnect when the organization
  // changes under an open connection (see sessionOrganization).
  const statusKnown = snapshot !== null
  useEffect(() => {
    if (managed || passive || !statusKnown || !power.known || !organizationKey || !sharing || accountInactive) return
    const inv = demo ? mockInvoke : invoke
    const disconnected = snapshot?.connection.type === 'Disconnected'
    if (!disconnected && sessionOrganization === organizationKey) return
    // Starting on battery with Settings › Only while plugged in: stay paused;
    // the node resumes when the laptop is plugged in (src-tauri/src/power.rs).
    const battery = power.view
    if (disconnected && battery?.plugged_in_only && battery.on_battery) {
      if (!battery.paused_for_battery) inv('hold_sharing_for_battery').catch(console.error)
      return
    }

    const previous = sessionOrganization
    sessionOrganization = organizationKey
    const reconnect = disconnected
      ? inv('connect_grpc')
      : inv('disconnect_grpc').then(() => inv('connect_grpc'))
    reconnect.catch((err) => {
      sessionOrganization = previous
      console.error(err)
    })
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [statusKnown, power.known, organizationKey, accountInactive])

  const pool = poolInfo(snapshot?.pool_placement, orgModels)

  // Pausing a pool member drains first: the pool takes no new requests, the
  // ones in progress finish, then the device leaves (spec §12.8). The UI asks
  // for confirmation before calling this (US-066).
  const setSharing = (on: boolean) => {
    setSharingState(on)
    if (on && organizationKey) sessionOrganization = organizationKey
    localStorage.setItem(SHARING_KEY, String(on))
    const inv = demo ? mockInvoke : invoke
    // Resuming by hand ends a battery pause: plugging in has nothing left to do.
    if (on && power.view?.paused_for_battery) inv('clear_battery_pause').catch(console.error)
    inv(on ? 'connect_grpc' : pool ? 'drain_and_disconnect_grpc' : 'disconnect_grpc').catch(console.error)
    // The other window (main or tray popover) keeps its own copy of the switch.
    if (!demo) emit('sharing-changed', on).catch(console.error)
  }

  const requestPause = () => (pool ? setConfirmingPause(true) : setSharing(false))

  const resolvePause = (confirmed: boolean) => {
    setConfirmingPause(false)
    if (confirmed) setSharing(false)
  }

  // A tray request is handled here, where the pool is known.
  useEffect(() => {
    if (pauseRequests > 0) requestPause()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [pauseRequests])

  const retry = () => {
    if (organizationKey) sessionOrganization = organizationKey
    const inv = demo ? mockInvoke : invoke
    inv('connect_grpc').catch(console.error)
  }

  const connection = snapshot?.connection
  const model = snapshot?.model

  const phase = derivePhase(connection, model, sharing, accountInactive, orgHasModels, pool)

  // Tick once a second while loading, for the elapsed counter.
  const loadStartedAt = model?.type === 'Loading' ? model.started_at_ms : undefined
  useEffect(() => {
    if (loadStartedAt === undefined) return
    setNow(Date.now())
    const id = setInterval(() => setNow(Date.now()), 1000)
    return () => clearInterval(id)
  }, [loadStartedAt])

  return {
    phase,
    modelName: model?.model_name,
    downloadProgress: Math.round(model?.progress ?? 0),
    downloadedBytes: model?.downloaded_bytes ?? 0,
    totalBytes: model?.total_bytes ?? 0,
    bytesPerSec: model?.bytes_per_sec ?? 0,
    loadElapsedS:
      loadStartedAt === undefined ? undefined : Math.max(0, Math.floor((now - loadStartedAt) / 1000)),
    loadMs: model?.load_ms ?? undefined,
    backend,
    // The message that explains the phase: the model's for a model failure,
    // the connection's for an offline or refused node.
    message: phase === 'stalled' ? model?.message : connection?.message ?? model?.message,
    sharing,
    setSharing,
    requestPause,
    confirmingPause,
    resolvePause,
    retry,
    orgHasModels,
    orgModelRef: enabledModel?.ref ?? null,
    pool,
    loadedModels: snapshot?.loaded_models ?? [],
    pausedForBattery: phase === 'paused' && Boolean(power.view?.paused_for_battery),
  }
}

const ORG_MODELS_POLL_MS = 15000

/* The organization's models, re-read every 15s, when the
 * window regains focus, and when the app itself adds one - so a member
 * waiting on an admin moves on by itself. */
function useOrgModels(inOrganization: boolean): OrgModel[] | null {
  const [models, setModels] = useState<OrgModel[] | null>(null)

  useEffect(() => {
    if (!inOrganization) {
      setModels(null)
      return
    }
    let stopped = false
    const check = () => {
      apiClient.getOrgModels()
        .then((list) => {
          if (!stopped) setModels(list)
        })
        .catch(() => {
          // Unknown rather than "none": a failed read must not claim the
          // organization is empty.
          if (!stopped) setModels(null)
        })
    }
    check()
    const interval = setInterval(check, ORG_MODELS_POLL_MS)
    window.addEventListener('focus', check)
    window.addEventListener(MODELS_CHANGED, check)
    return () => {
      stopped = true
      clearInterval(interval)
      window.removeEventListener('focus', check)
      window.removeEventListener(MODELS_CHANGED, check)
    }
  }, [inOrganization])

  return models
}

const MODELS_CHANGED = 'nodea:models-changed'

/* Call after adding, enabling, disabling or removing a model, so the node
 * state doesn't wait for the next poll. */
export function announceModelsChanged() {
  window.dispatchEvent(new Event(MODELS_CHANGED))
}
