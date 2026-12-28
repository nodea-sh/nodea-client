/* The prototype's node states: each is a set of the demo mocks' URL params
 * (src/lib/mockTauri.ts, src/lib/mockApi.ts). `id` names it in the artifact
 * build's #hash (tray-<id> shows the menu-bar popover). */
export interface DemoScenario { id: string; label: string; params: string; group: string }

export const SCENARIOS: DemoScenario[] = [
  { id: 'sharing', group: 'Healthy', label: 'Sharing', params: 'phase=serving&p2p=on&peers=2&localApi=on' },
  { id: 'paused', group: 'Healthy', label: 'Paused', params: 'phase=paused&p2p=on&peers=2&localApi=on' },
  { id: 'pool', group: 'Healthy', label: 'Pool · serving part 1 of 2', params: 'phase=pool-serving&p2p=on&peers=1&localApi=on' },
  { id: 'connecting', group: 'Getting ready', label: 'Connecting', params: 'phase=connecting' },
  { id: 'downloading', group: 'Getting ready', label: 'Downloading', params: 'phase=downloading&p2p=on&peers=0' },
  { id: 'loading', group: 'Getting ready', label: 'Loading', params: 'phase=loading&p2p=on&peers=0' },
  { id: 'startup', group: 'Getting ready', label: 'Full start-up (simulated)', params: 'p2p=on&peers=2' },
  { id: 'offline', group: 'Degraded', label: 'Offline, retrying', params: 'phase=offline&p2p=on&peers=0&localApi=on' },
  { id: 'lan-blocked', group: 'Degraded', label: 'LAN blocked by macOS', params: 'phase=serving&p2p=os_denied&peers=0&localApi=on' },
  { id: 'direct-only', group: 'Degraded', label: 'Direct only, requests refused', params: 'phase=serving&p2p=on&peers=0&localApi=private' },
  { id: 'pool-degraded', group: 'Degraded', label: 'Pool · device left', params: 'phase=pool-degraded&p2p=on&peers=0' },
  { id: 'model-failed', group: 'Needs you', label: 'Model failed', params: 'phase=stalled&p2p=on' },
  { id: 'deactivated', group: 'Needs you', label: 'Account deactivated', params: 'phase=refused' },
  { id: 'no-models', group: 'Needs you', label: 'No models yet', params: 'phase=connecting&models=none' },
  { id: 'managed', group: 'Managed device', label: 'Active', params: 'managed=active&phase=serving&p2p=on&peers=2&localApi=on' },
  { id: 'managed-locked', group: 'Managed device', label: 'Active · no pause, no self-update', params: 'managed=active&phase=serving&allowPause=false&selfUpdate=false&p2p=on&peers=2' },
  { id: 'managed-enrolling', group: 'Managed device', label: 'Enrolling', params: 'managed=enrolling' },
  { id: 'managed-pending', group: 'Managed device', label: 'Waiting for approval', params: 'managed=pending' },
  { id: 'managed-capacity', group: 'Managed device', label: 'Waiting for capacity', params: 'managed=waiting_for_capacity' },
  { id: 'managed-config-error', group: 'Managed device', label: 'Configuration error', params: 'managed=config_error' },
  { id: 'managed-revoked', group: 'Managed device', label: 'Removed', params: 'managed=revoked' },
]

export const IS_ARTIFACT = import.meta.env.VITE_ARTIFACT === '1'

/** Artifact build: the scenario and screen the #hash names. */
export function artifactRoute(): { scenario: DemoScenario; tray: boolean } {
  const hash = window.location.hash.slice(1)
  const tray = hash.startsWith('tray-')
  const id = tray ? hash.slice(5) : hash
  return { scenario: SCENARIOS.find((s) => s.id === id) ?? SCENARIOS[0], tray }
}
