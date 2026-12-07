import { describe, expect, it } from 'vitest'
import type { OrgModel, PoolView } from './api'
import { pooledDeviceCount, poolingCopy } from './pooling'

const pool = (status: string, members = 2): PoolView => ({
  id: `pool-${status}`,
  status,
  tokens_per_second: null,
  members: Array.from({ length: members }, (_, i) => ({
    device_id: `d${i}`, owner_id: 'u', name: null, position: i, role: 'middle',
    layers: { first: i * 10, last: i * 10 + 9 }, status: 'ready',
  })),
})

const model = (pooling: OrgModel['pooling'], device_count = 0): OrgModel => ({
  ref: 'owner/Big-GGUF:Q4_K_M', required_memory_mb: 48_000, enabled: true,
  device_count, tokens_total: 0, pending_device_count: 0, pooling,
})

const state = (s: string, extra: Partial<NonNullable<OrgModel['pooling']>> = {}) =>
  model({ state: s, min_devices: 2, max_pool_size: 4, missing_memory_mb: null, pools: [], ...extra })

// Copy from spec §16.1, as the web console's pooling.test.ts.
describe('poolingCopy', () => {
  it('shows nothing when pooling is off on the platform or the model fits one device', () => {
    expect(poolingCopy(model(null))).toBeNull()
    expect(poolingCopy(model(undefined))).toBeNull()
    expect(poolingCopy(state('single'))).toBeNull()
  })

  it.each([
    [state('pooled', { pools: [pool('ready')] }), 'Pooled across 2 devices', 'Slower per token than a single device'],
    [state('pooled', { pools: [pool('degraded')] }), 'Pooled across 2 devices', 'Degraded: a member is missing'],
    [state('needs_pool'), 'Needs 2 devices', 'Waiting for devices'],
    [state('needs_pool', { pools: [pool('forming')] }), 'Needs 2 devices', 'Forming…'],
    [state('over_cap', { min_devices: 6 }), 'Needs 6 devices', 'Pooling currently supports up to 4'],
    [state('insufficient_memory', { missing_memory_mb: 12_400 }), 'Not enough memory', 'Your fleet needs about 12.4 GB more'],
    [state('pooling_off'), 'Too large for one device', 'An admin can allow splitting models across devices in Settings'],
    [state('not_splittable'), 'Too large for one device', "This model can't be pooled"],
  ])('%#: badge and detail', (m, badge, detail) => {
    expect(poolingCopy(m)).toEqual({ badge, detail })
  })
})

describe('pooledDeviceCount', () => {
  it('counts a serving pool as one unit', () => {
    expect(pooledDeviceCount(model({ state: 'pooled', pools: [pool('ready')] }, 2))).toBe('1 pool (2 devices)')
    expect(pooledDeviceCount(model({ state: 'pooled', pools: [pool('ready')] }, 5))).toBe('3 + 1 pool (2 devices)')
  })

  it('leaves the plain count when no pool is serving', () => {
    expect(pooledDeviceCount(model({ state: 'needs_pool', pools: [pool('forming')] }, 0))).toBeNull()
    expect(pooledDeviceCount(model(null, 3))).toBeNull()
  })
})
