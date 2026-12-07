import type { OrgModel, PoolView } from './api'

// The Models page copy for a model's pooling state (spec §16.1, §17.3), the
// same as the web console's components/models/pooling.ts. `single`, and a
// platform with pooling off (no `pooling` object), show nothing extra.
export interface PoolingCopy {
  badge: string
  detail: string
}

const plural = (n: number, word: string) => `${n} ${word}${n === 1 ? '' : 's'}`

const isServingPool = (pool: PoolView) => pool.status !== 'forming'

export function poolingCopy(model: OrgModel): PoolingCopy | null {
  const pooling = model.pooling
  if (!pooling) return null
  const n = pooling.min_devices ?? 0
  switch (pooling.state) {
    case 'pooled':
      return {
        badge: `Pooled across ${n} devices`,
        detail: pooling.pools.some((p) => p.status === 'degraded')
          ? 'Degraded: a member is missing'
          : 'Slower per token than a single device',
      }
    case 'needs_pool':
      return {
        badge: `Needs ${n} devices`,
        detail: pooling.pools.some((p) => p.status === 'forming')
          ? 'Forming…'
          : 'Waiting for devices',
      }
    case 'over_cap':
      return {
        badge: `Needs ${n} devices`,
        detail: `Pooling currently supports up to ${pooling.max_pool_size}`,
      }
    case 'insufficient_memory':
      return {
        badge: 'Not enough memory',
        detail: `Your fleet needs about ${((pooling.missing_memory_mb ?? 0) / 1000).toFixed(1)} GB more`,
      }
    case 'pooling_off':
      return {
        badge: 'Too large for one device',
        detail: 'An admin can allow splitting models across devices in Settings',
      }
    case 'not_splittable':
      return {
        badge: 'Too large for one device',
        detail: "This model can't be pooled",
      }
    default:
      return null
  }
}

// "1 pool (2 devices)", or "3 + 1 pool (2 devices)" next to whole devices;
// null when no pool is serving (the page keeps its plain device count).
export function pooledDeviceCount(model: OrgModel): string | null {
  const serving = (model.pooling?.pools ?? []).filter(isServingPool)
  if (serving.length === 0) return null
  const members = serving.reduce((sum, p) => sum + p.members.length, 0)
  const whole = model.device_count - members
  const pools = `${plural(serving.length, 'pool')} (${plural(members, 'device')})`
  return whole > 0 ? `${whole} + ${pools}` : pools
}
