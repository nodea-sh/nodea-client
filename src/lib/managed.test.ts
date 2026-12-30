import { describe, expect, it } from 'vitest'
import {
  canPause,
  canSelfUpdate,
  demoManagedStatus,
  initialSharing,
  isManaged,
  managedCopy,
  showPauseControl,
  USER_STATUS,
  type ManagedState,
  type ManagedStatus,
} from './managed'

const managed = (state: ManagedState, policy: Partial<ManagedStatus['policy'] & object> = {}): ManagedStatus => ({
  mode: 'managed',
  state,
  org_name: 'Acme',
  member: 'ana@acme.example',
  policy: { sharing_default: true, allow_pause: true, disable_self_update: false, ...policy },
})

describe('managed policy', () => {
  it('leaves user mode as it is', () => {
    expect(isManaged(USER_STATUS)).toBe(false)
    expect(canPause(USER_STATUS)).toBe(true)
    expect(canSelfUpdate(USER_STATUS)).toBe(true)
    expect(initialSharing(USER_STATUS, null)).toBe(true)
    expect(initialSharing(USER_STATUS, 'false')).toBe(false)
    expect(managedCopy(USER_STATUS)).toBeNull()
  })

  it('treats an unknown status as user mode', () => {
    expect(canPause(null)).toBe(true)
    expect(canSelfUpdate(undefined)).toBe(true)
    expect(initialSharing(null, 'true')).toBe(true)
  })

  it('starts sharing by the policy, whatever was stored', () => {
    expect(initialSharing(managed('active', { sharing_default: true }), 'false')).toBe(true)
    expect(initialSharing(managed('active', { sharing_default: false }), 'true')).toBe(false)
  })

  it('applies allow_pause and disable_self_update', () => {
    expect(canPause(managed('active', { allow_pause: false }))).toBe(false)
    expect(canSelfUpdate(managed('active', { disable_self_update: true }))).toBe(false)
    expect(canPause(managed('active'))).toBe(true)
    expect(canSelfUpdate(managed('active'))).toBe(true)
  })

  it('shows the pause control while paused, so sharing can resume', () => {
    const locked = managed('active', { allow_pause: false })
    expect(showPauseControl(locked, true)).toBe(false)
    expect(showPauseControl(locked, false)).toBe(true)
    expect(showPauseControl(USER_STATUS, true)).toBe(true)
  })
})

describe('managedCopy', () => {
  it('has nothing to say for an active device', () => {
    expect(managedCopy(managed('active'))).toBeNull()
  })

  it.each([
    ['enrolling', 'Setting up this device'],
    ['pending', 'Waiting for approval'],
    ['waiting_for_capacity', 'Waiting for capacity'],
    ['config_error', "This device can't be set up"],
    ['revoked', 'This device was removed from its organization'],
  ] as const)('%s reads "%s"', (state, headline) => {
    expect(managedCopy(managed(state))?.headline).toBe(headline)
  })

  it('names the organization when known', () => {
    expect(managedCopy(managed('pending'))?.detail).toContain('Acme')
    expect(managedCopy({ ...managed('pending'), org_name: null })?.detail).toContain('your organization')
  })

  it('says capacity is retried every 15 minutes', () => {
    expect(managedCopy(managed('waiting_for_capacity'))?.detail).toMatch(/every 15 minutes/)
  })
})

describe('demoManagedStatus', () => {
  it('is user mode without ?managed=, or with an unknown state', () => {
    expect(demoManagedStatus('')).toEqual(USER_STATUS)
    expect(demoManagedStatus('?managed=bogus')).toEqual(USER_STATUS)
  })

  it('reads the state and the policy', () => {
    const s = demoManagedStatus('?managed=active&allowPause=false&selfUpdate=false&sharingDefault=false')
    expect(s.mode).toBe('managed')
    expect(s.state).toBe('active')
    expect(s.policy).toEqual({ sharing_default: false, allow_pause: false, disable_self_update: true })
  })

  it('defaults to a permissive policy', () => {
    expect(demoManagedStatus('?managed=pending').policy).toEqual({
      sharing_default: true, allow_pause: true, disable_self_update: false,
    })
  })
})
