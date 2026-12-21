import { describe, expect, it } from 'vitest'
import type { NodeState } from '@/hooks/useNodePhase'
import { nodeHealth } from './nodeHealth'

const node = (overrides: Partial<NodeState>): NodeState => ({
  phase: 'paused',
  modelName: 'Llama 3.2 3B',
  downloadProgress: 0,
  downloadedBytes: 0,
  totalBytes: 0,
  bytesPerSec: 0,
  sharing: false,
  setSharing: () => {},
  requestPause: () => {},
  confirmingPause: false,
  resolvePause: () => {},
  retry: () => {},
  orgHasModels: true,
  orgModelRef: null,
  pausedForBattery: false,
  loadedModels: [],
  ...overrides,
})

describe('nodeHealth', () => {
  it('says a pause made for the battery ends when the laptop is plugged in', () => {
    const health = nodeHealth(node({ pausedForBattery: true }), false)
    expect(health.headline).toBe('Paused on battery')
    expect(health.detail).toBe('Sharing resumes when you plug in.')
  })

  it('keeps the plain pause for one the user made', () => {
    expect(nodeHealth(node({}), false).headline).toBe('Paused')
  })

  it('counts the connection problems on a serving node', () => {
    const health = nodeHealth(node({ phase: 'serving', sharing: true }), false, 1)
    expect(health.detail).toMatch(/^One thing to check below/)
  })
})
