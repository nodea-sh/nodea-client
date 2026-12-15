import type { NodeState } from '@/hooks/useNodePhase'
import type { P2pStatus } from '@/hooks/useP2pStatus'
import type { LocalApiView } from '@/hooks/useLocalApi'
import { formatDuration, joinNames } from '@/lib/utils'

/* One place that turns the node's raw state into what every surface shows
 * (Status, Activity, the tray popover): a tone, a short label, a headline,
 * and the four hops of the connection path. */

/** ok: sharing and healthy · busy: getting ready · idle: paused or waiting ·
 *  warn: degraded or retrying on its own · bad: blocked, needs the user */
export type Tone = 'ok' | 'busy' | 'idle' | 'warn' | 'bad'

export const TONE_COLOR: Record<Tone, string> = {
  ok: 'var(--n-ok)',
  busy: 'var(--n-accent)',
  idle: 'var(--n-mute)',
  warn: 'var(--n-warn)',
  bad: 'var(--n-bad)',
}

export const TONE_SOFT: Record<Tone, string> = {
  ok: 'var(--n-ok-soft)',
  busy: 'var(--n-tint-active)',
  idle: 'rgba(147, 151, 171, 0.12)',
  warn: 'var(--n-warn-soft)',
  bad: 'var(--n-bad-soft)',
}

export interface Health {
  tone: Tone
  label: string
  headline: string
  detail: string
}

/** `issues`: connection hops that need the user (see connectionPath). */
export function nodeHealth(node: NodeState, accountInactive: boolean, issues = 0): Health {
  const model = node.pool ? `${node.pool.modelName} (part ${node.pool.part} of ${node.pool.of})` : node.modelName ?? 'the model'
  const loaded = node.loadMs !== undefined ? ` · loaded in ${formatDuration(node.loadMs)}` : ''
  const on = node.backend ? ` · on ${node.backend}` : ''
  switch (node.phase) {
    case 'serving':
      return {
        tone: 'ok', label: 'Sharing', headline: `Serving ${model}`,
        detail: `${issues ? `${issues === 1 ? 'One thing' : `${issues} things`} to check below` : 'Healthy'}${on}${loaded}`,
      }
    case 'paused':
      return node.pausedForBattery
        ? { tone: 'idle', label: 'Paused', headline: 'Paused on battery', detail: 'Sharing resumes when you plug in.' }
        : { tone: 'idle', label: 'Paused', headline: 'Paused', detail: `${model} stays in memory, so resuming is instant.` }
    case 'connecting':
      return { tone: 'busy', label: 'Connecting', headline: 'Connecting to Nodea', detail: 'Opening a connection for this device.' }
    case 'downloading':
      return { tone: 'busy', label: 'Getting ready', headline: `Downloading ${model}`, detail: 'Once, then it stays cached on this device.' }
    case 'loading':
      return { tone: 'busy', label: 'Getting ready', headline: `Loading ${model}`, detail: `Into memory${on}. Once per launch.` }
    case 'stalled':
      return { tone: 'bad', label: 'Needs you', headline: 'The model stopped', detail: node.message ?? 'Retry to start again.' }
    case 'offline':
      return { tone: 'warn', label: 'Offline', headline: "Can't reach Nodea", detail: 'Retrying on its own. The model stays loaded, so sharing resumes as soon as the connection does.' }
    case 'refused':
      return accountInactive
        ? { tone: 'bad', label: 'Blocked', headline: 'Your account was deactivated', detail: 'Ask an admin of your organization to reactivate you.' }
        : { tone: 'bad', label: 'Blocked', headline: 'Nodea refused this account', detail: node.message ?? 'This device stopped sharing.' }
    case 'no-models':
      return { tone: 'idle', label: 'Waiting', headline: 'Nothing to serve yet', detail: 'Your organization has no models. This device starts on its own once one is added.' }
    case 'pool-waiting':
      return {
        tone: 'busy', label: 'Waiting for pool', headline: `Holding part ${node.pool?.part} of ${node.pool?.of}`,
        detail: node.pool?.waitingFor.length ? `Waiting for ${joinNames(node.pool.waitingFor)} to be ready.` : 'Waiting for the other devices in the pool.',
      }
    case 'pool-degraded':
      return {
        tone: 'warn', label: 'Pool degraded', headline: `${node.pool?.waitingFor[0] ?? 'A device'} left the pool`,
        detail: `${node.pool?.modelName ?? 'The model'} is stopped until the pool is repaired. This device keeps its part loaded.`,
      }
  }
}

export interface Hop {
  key: 'device' | 'network' | 'links' | 'api'
  label: string
  value: string
  sub: string
  tone: Tone
  /** `value` short enough for the tray popover, when it differs */
  short?: string
  /** Something the user can do about it */
  fix?: string
}

export function connectionPath(
  node: NodeState, p2p: P2pStatus | null, api: LocalApiView | null, noun: string,
): Hop[] {
  const ph = node.phase
  const gettingReady = ph === 'downloading' || ph === 'loading'
  const device: Hop = {
    key: 'device', label: `This ${noun}`,
    value: ph === 'stalled' ? 'Model failed' : gettingReady ? (ph === 'downloading' ? `${node.downloadProgress}%` : 'Loading') : ph === 'no-models' || ph === 'connecting' ? 'Idle' : 'Ready',
    sub: node.backend ? `${node.backend}${node.modelName ? ' · model loaded' : ''}` : 'Detecting hardware',
    tone: ph === 'stalled' ? 'bad' : gettingReady ? 'busy' : ph === 'no-models' || ph === 'connecting' ? 'idle' : 'ok',
  }
  const network: Hop = {
    key: 'network', label: 'Nodea network',
    value: ph === 'offline' ? 'Unreachable' : ph === 'refused' ? 'Refused' : ph === 'connecting' ? 'Connecting' : 'Connected',
    short: ph === 'offline' ? 'Offline' : ph === 'refused' ? 'Refused' : ph === 'connecting' ? '…' : 'Online',
    sub: ph === 'offline' ? 'Retrying on its own' : ph === 'refused' ? 'Account not allowed' : ph === 'paused' ? 'Not taking work' : ph === 'connecting' ? 'Opening a session' : 'Taking work',
    tone: ph === 'offline' ? 'warn' : ph === 'refused' ? 'bad' : ph === 'connecting' ? 'busy' : ph === 'paused' ? 'idle' : 'ok',
  }
  const links: Hop = !p2p || !p2p.active
    ? { key: 'links', label: 'Direct links', value: 'Off', sub: 'Everything goes through Nodea', tone: 'idle' }
    : p2p.os_denied
      ? { key: 'links', label: 'Direct links', value: 'Blocked', sub: 'macOS denied local network', tone: 'warn', fix: 'Allow Nodea in System Settings › Privacy & Security › Local Network.' }
      : {
          key: 'links', label: 'Direct links',
          value: p2p.connected_peers === 0 ? 'No peers' : `${p2p.connected_peers} ${p2p.connected_peers === 1 ? 'peer' : 'peers'}`,
          sub: p2p.connected_peers === 0 ? 'None on this network' : 'On this network', tone: p2p.connected_peers === 0 ? 'idle' : 'ok',
        }
  const apiHop: Hop = !api || !api.enabled
    ? { key: 'api', label: 'Local API', value: 'Off', sub: 'Turn on in Settings', tone: 'idle' }
    : api.error
      ? { key: 'api', label: 'Local API', value: 'Error', sub: api.error, tone: 'bad' }
      : api.private_mode && api.private_refusals_last_hour > 0
        ? { key: 'api', label: 'Local API', value: `:${api.port}`, sub: `${api.private_refusals_last_hour} refused · last hour`, tone: 'warn', fix: 'Direct only: no device on this network could take them. Check a device serving the model is on.' }
        : { key: 'api', label: 'Local API', value: `:${api.port}`, sub: `${api.served_last_hour} ${api.served_last_hour === 1 ? 'request' : 'requests'} · last hour`, tone: 'ok' }
  return [device, network, links, apiHop]
}
