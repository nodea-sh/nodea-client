import { useEffect, useState } from 'react'
import { useLocation, useNavigate, useOutletContext } from 'react-router-dom'
import { invoke } from '@tauri-apps/api/core'
import { isReadyPhase, useNodePhase, type NodeState } from '@/hooks/useNodePhase'
import { useP2pStatus, type P2pStatus } from '@/hooks/useP2pStatus'
import { useLocalApi } from '@/hooks/useLocalApi'
import { useNodeaUsage, type NodeaUsage } from '@/hooks/useNodeaUsage'
import { useRecordNodeEvents } from '@/hooks/useNodeEvents'
import { isDemoMode, mockInvoke } from '@/lib/mockTauri'

export interface SystemMemory {
  total_memory_mb: number
  available_memory_mb: number
  accelerator_memory_mb: number | null
}

/* Everything the node screens read, polled once at the shell and handed to
 * each screen through the outlet context. */
export interface Shell {
  node: NodeState
  p2p: P2pStatus | null
  localApi: ReturnType<typeof useLocalApi>
  usage: NodeaUsage | null
  /** The last USAGE_SAMPLES readings, oldest first (one every 2s) */
  usageHistory: number[]
  memory: SystemMemory | null
}

const USAGE_SAMPLES = 45

/** `passive`: the tray popover, a second window (see useNodePhase). */
export function useShellState({ passive = false }: { passive?: boolean } = {}): Shell {
  const node = useNodePhase({ passive })
  const p2p = useP2pStatus()
  const localApi = useLocalApi()
  const usage = useNodeaUsage(isReadyPhase(node.phase))
  // Demo mode starts with a minute of made-up readings so the line isn't empty.
  const [usageHistory, setUsageHistory] = useState<number[]>(() =>
    isDemoMode() ? Array.from({ length: 30 }, (_, i) => 38 + 16 * Math.sin(i / 3.2) + ((i * 37) % 11)) : [])
  const [memory, setMemory] = useState<SystemMemory | null>(null)

  useRecordNodeEvents(node, p2p, localApi.view, { mirror: passive })

  useEffect(() => {
    if (usage?.percent == null) return
    setUsageHistory((h) => [...h, usage.percent as number].slice(-USAGE_SAMPLES))
  }, [usage])

  useEffect(() => {
    ;(isDemoMode() ? mockInvoke : invoke)<SystemMemory>('get_system_memory').then(setMemory).catch(console.error)
  }, [])

  return { node, p2p, localApi, usage, usageHistory, memory }
}

export const useShell = () => useOutletContext<Shell>()

/** Navigate keeping the query string: demo mode reads its scenario from it. */
export function useGo() {
  const navigate = useNavigate()
  const { search } = useLocation()
  return (to: string) => {
    const [pathname, hash] = to.split('#')
    navigate({ pathname, search, hash: hash ? `#${hash}` : '' })
  }
}
