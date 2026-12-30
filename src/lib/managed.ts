import { invoke } from '@tauri-apps/api/core'
import { listen } from '@tauri-apps/api/event'
import { isDemoMode } from './demoMode'
import { demoSearch } from './demoSearch'
import { isTauriApp } from './platform'

/* Managed mode: a device its organization set up with a managed
 * configuration. It connects as itself (a device access token from the
 * backend), never as a signed-in user. The Rust host decides and reports it
 * through the `managed_status` command and the `managed-status-changed`
 * event (src-tauri/src/managed_mode.rs). */

export type ManagedState =
  | 'enrolling'
  | 'pending'
  | 'active'
  | 'waiting_for_capacity'
  | 'config_error'
  | 'revoked'

export interface ManagedPolicy {
  sharing_default: boolean
  allow_pause: boolean
  disable_self_update: boolean
}

export interface ManagedStatus {
  mode: 'managed' | 'user'
  /** Null in user mode. */
  state: ManagedState | null
  org_name: string | null
  /** The member's email, as the managed configuration names it. */
  member: string | null
  policy: ManagedPolicy | null
}

export const MANAGED_STATUS_EVENT = 'managed-status-changed'

export const USER_STATUS: ManagedStatus = { mode: 'user', state: null, org_name: null, member: null, policy: null }

export const isManaged = (s: ManagedStatus | null | undefined): boolean => s?.mode === 'managed'

/** Pausing is allowed unless a managed policy says otherwise. */
export const canPause = (s: ManagedStatus | null | undefined): boolean =>
  !isManaged(s) || s?.policy?.allow_pause !== false

/** The app updates itself unless a managed policy says otherwise. */
export const canSelfUpdate = (s: ManagedStatus | null | undefined): boolean =>
  !isManaged(s) || s?.policy?.disable_self_update !== true

/** The Sharing switch at start: the policy's default on a managed device
 * (the host connects, or not, by it); the stored preference otherwise. */
export const initialSharing = (s: ManagedStatus | null | undefined, stored: string | null): boolean =>
  isManaged(s) ? s?.policy?.sharing_default !== false : stored !== 'false'

/** Whether to show the pause control: always while paused (so sharing can
 * resume), and while sharing only when pausing is allowed. */
export const showPauseControl = (s: ManagedStatus | null | undefined, sharing: boolean): boolean =>
  !sharing || canPause(s)

const MANAGED_STATES: ManagedState[] = ['enrolling', 'pending', 'active', 'waiting_for_capacity', 'config_error', 'revoked']

/**
 * Demo mode: a managed device via ?managed=<state> (with ?demo=true), with
 * the policy from ?sharingDefault=false, ?allowPause=false and
 * ?selfUpdate=false. User mode otherwise.
 */
export function demoManagedStatus(search: string = demoSearch()): ManagedStatus {
  const params = new URLSearchParams(search)
  const state = params.get('managed') as ManagedState | null
  if (!state || !MANAGED_STATES.includes(state)) return USER_STATUS
  return {
    mode: 'managed',
    state,
    // Known once enrolled.
    org_name: state === 'enrolling' || state === 'config_error' ? null : 'Acme Corp',
    member: 'ana@acme.example',
    policy: {
      sharing_default: params.get('sharingDefault') !== 'false',
      allow_pause: params.get('allowPause') !== 'false',
      disable_self_update: params.get('selfUpdate') === 'false',
    },
  }
}

/** The status when it can be known without asking the host: demo mode and
 * the browser are never managed by a configuration. Null in the app, where
 * `loadManagedStatus` asks. */
export function knownManagedStatus(): ManagedStatus | null {
  if (import.meta.env.DEV && isDemoMode()) return demoManagedStatus()
  return isTauriApp() ? null : USER_STATUS
}

export async function loadManagedStatus(): Promise<ManagedStatus> {
  const known = knownManagedStatus()
  if (known) return known
  try {
    return (await invoke<ManagedStatus | null>('managed_status')) ?? USER_STATUS
  } catch (e) {
    // An app without the command predates managed mode.
    console.error('[Managed] managed_status failed:', e)
    return USER_STATUS
  }
}

/** Every change the host reports; nothing changes outside the app. */
export function onManagedStatusChanged(callback: (s: ManagedStatus) => void): () => void {
  if (!isTauriApp() || (import.meta.env.DEV && isDemoMode())) return () => {}
  const off = listen<ManagedStatus>(MANAGED_STATUS_EVENT, (e) => callback(e.payload)).catch((e) => {
    console.error('[Managed] cannot listen for status changes:', e)
    return () => {}
  })
  return () => { off.then((stop) => stop()).catch(console.error) }
}

/** The device access token for the device API; never logged. */
export async function deviceAccessToken(): Promise<string | null> {
  if (import.meta.env.DEV && isDemoMode()) return 'demo-device-token'
  return invoke<string | null>('device_access_token')
}

export interface ManagedCopy {
  /** Short, for the tray's status line. */
  label: string
  headline: string
  detail: string
  tone: 'busy' | 'warn' | 'bad'
}

/** What a managed device that is not active says about itself; null when
 * it is active (the normal pages show) or not managed. */
export function managedCopy(s: ManagedStatus | null | undefined): ManagedCopy | null {
  if (!s || !isManaged(s) || s.state === 'active' || s.state === null) return null
  const org = s.org_name ?? 'your organization'
  switch (s.state) {
    case 'enrolling':
      return {
        label: 'Setting up',
        headline: 'Setting up this device',
        detail: `This device is enrolling with ${org}. It starts by itself; there is nothing to do.`,
        tone: 'busy',
      }
    case 'pending':
      return {
        label: 'Waiting for approval',
        headline: 'Waiting for approval',
        detail: `An administrator of ${org} needs to approve this device. It can share compute once approved.`,
        tone: 'busy',
      }
    case 'waiting_for_capacity':
      return {
        label: 'Waiting for capacity',
        headline: 'Waiting for capacity',
        detail: `${org} has reached its plan's device limit. This device tries again every 15 minutes.`,
        tone: 'warn',
      }
    case 'config_error':
      return {
        label: 'Configuration error',
        headline: "This device can't be set up",
        detail: 'Its managed configuration has a problem only an administrator can fix. Contact your IT administrator.',
        tone: 'bad',
      }
    case 'revoked':
      return {
        label: 'Removed',
        headline: 'This device was removed from its organization',
        detail: `An administrator removed it from ${org}, so it no longer shares compute. Contact your administrator to set it up again.`,
        tone: 'bad',
      }
  }
}
