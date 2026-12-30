import { useEffect, useState } from 'react'
import { apiClient, deviceApiClient, type TokenStatsResponse } from '@/lib/api'
import { useAuth } from '@/contexts/AuthContext'
import { isReadyPhase } from '@/hooks/useNodePhase'
import { useShell } from '@/hooks/useShell'
import { useNodeEvents } from '@/hooks/useNodeEvents'
import { ThroughputChart, type ChartRange } from '@/components/ThroughputChart'
import { Card, EventList, Kicker, Sparkline } from '@/components/node/parts'

const fmt = new Intl.NumberFormat('en-US')
const RANGE_LABEL: Record<ChartRange, string> = { '1h': 'last hour', '1d': 'last 24h', '1w': 'last 7 days' }

export function ActivityPage() {
  const { node, localApi, usage, usageHistory } = useShell()
  const { events } = useNodeEvents()
  const [range, setRange] = useState<ChartRange>('1d')
  const [stats, setStats] = useState<TokenStatsResponse[]>([])
  // A managed device reads only its own figures, with its own token.
  const { isManaged } = useAuth()

  useEffect(() => {
    let cancelled = false
    const read = () => (isManaged ? deviceApiClient.getTokens(range) : apiClient.getGeneratedTokens(range))
    const refresh = () => read().then((s) => !cancelled && setStats(s)).catch(console.error)
    refresh()
    const t = setInterval(refresh, 15_000)
    return () => { cancelled = true; clearInterval(t) }
  }, [range, isManaged])

  const total = stats.reduce((s, x) => s + x.value, 0)
  const reconnects = events.filter((e) => e.text.startsWith('Reconnected')).length
  const api = localApi.view
  const ready = isReadyPhase(node.phase)

  return (
    <div className="mx-auto max-w-[860px] px-6 py-4">
      {/* Served by all your devices: the headline number sits on the chart it sums */}
      <Card className="px-4 py-3">
        <ThroughputChart stats={stats} range={range} onRangeChange={setRange} className=""
          title={
            <div>
              <Kicker>Served · {RANGE_LABEL[range]}</Kicker>
              <div className="mt-1.5 flex items-baseline gap-1.5">
                <span className="text-[22px] font-semibold leading-none tracking-[-0.02em] text-[var(--n-text)] tabular-nums">{fmt.format(total)}</span>
                <span className="text-[12px] font-medium text-[var(--n-text-4)]">tokens, {isManaged ? 'this device' : 'all your devices'}</span>
              </div>
            </div>
          } />
      </Card>

      <div className="mt-2.5 grid grid-cols-[1fr_1.25fr] gap-2.5">
        <Card className="flex flex-col px-4 py-3">
          <div className="flex items-baseline justify-between">
            <Kicker>Nodea {usage?.source === 'cpu' ? 'CPU' : 'GPU'} · 90s</Kicker>
            <span className="font-mono text-[13px] text-[var(--n-text-2)]">
              {ready && usage?.percent != null ? `${Math.round(usage.percent)}%` : '—'}
            </span>
          </div>
          <div className="mt-2.5"><Sparkline values={ready ? usageHistory : []} height={60} /></div>
          <div className="mt-auto grid grid-cols-2 gap-4 border-t border-[var(--n-line)] pt-3">
            <Mini label="Local API · 1h" value={api?.enabled ? fmt.format(api.served_last_hour) : 'Off'}
                  sub={api?.enabled
                    ? (api.private_refusals_last_hour ? `${api.private_refusals_last_hour} refused` : 'requests')
                    : 'in Settings'} />
            <Mini label="Reconnects" value={String(reconnects)} sub={reconnects ? 'recovered' : 'steady'} />
          </div>
        </Card>

        <Card className="flex h-[204px] flex-col px-4 pb-2 pt-3"
              title="Kept while the app runs. A history across restarts needs the node to keep its own log.">
          <Kicker>Event log</Kicker>
          <div className="-mx-1 mt-2 min-h-0 flex-1 overflow-y-auto px-1">
            <EventList events={events} empty="Nothing happened since the app opened." />
          </div>
        </Card>
      </div>
    </div>
  )
}

function Mini({ label, value, sub }: { label: string; value: string; sub: string }) {
  return (
    <div className="min-w-0">
      <Kicker>{label}</Kicker>
      <div className="mt-1.5 flex items-baseline gap-1.5">
        <span className="text-[20px] font-semibold leading-none tracking-[-0.02em] text-[var(--n-text)] tabular-nums">{value}</span>
        <span className="truncate text-[12px] text-[var(--n-text-4)]">{sub}</span>
      </div>
    </div>
  )
}
