import { useEffect, useState } from 'react'
import { ArrowSquareOut, WarningCircle } from '@phosphor-icons/react'
import { useAuth } from '@/contexts/AuthContext'
import { isReadyPhase } from '@/hooks/useNodePhase'
import { useGo, useShell } from '@/hooks/useShell'
import { useNodeEvents } from '@/hooks/useNodeEvents'
import { useServedTokens } from '@/hooks/useServedTokens'
import { connectionPath, nodeHealth, TONE_COLOR, TONE_SOFT } from '@/lib/nodeHealth'
import { thisDeviceNoun } from '@/lib/platform'
import { downloadSummary, joinNames } from '@/lib/utils'
import { showPauseControl } from '@/lib/managed'
import { WEB_CONSOLE_URL, openInBrowser } from '@/lib/webConsole'
import { Button, Card, Kicker, MiniBars, PathStrip, Sparkline, StatusPill, Toggle } from '@/components/node/parts'
import { LoadedModels } from '@/components/node/LoadedModels'

const compact = new Intl.NumberFormat('en-US', { notation: 'compact', maximumFractionDigits: 1 })

export function StatusPage() {
  const { node, p2p, localApi, usage, usageHistory, memory } = useShell()
  const { accountInactive, managedStatus } = useAuth()
  const { servingSince } = useNodeEvents()
  const navigate = useGo()
  const hops = connectionPath(node, p2p, localApi.view, thisDeviceNoun())
  const health = nodeHealth(node, accountInactive, hops.filter((h) => h.fix).length)
  const ready = isReadyPhase(node.phase)
  const served = useServedTokens()
  const fixes = hops.filter((h) => h.fix)

  return (
    <div className="mx-auto max-w-[860px] px-6 py-4">
      {/* Hero: what the node is doing, and the one control that matters */}
      <Card className="px-4 py-3">
        <div className="flex items-center justify-between gap-5">
          <div className="min-w-0">
            <div className="flex items-center gap-2.5">
              <StatusPill tone={health.tone}>{health.label}</StatusPill>
              <h1 className="truncate text-[17px] font-semibold leading-tight tracking-[-0.01em] text-[var(--n-text)]">
                {health.headline}
              </h1>
            </div>
            <p className="mt-1 truncate text-[12.5px] leading-[1.45] text-[var(--n-text-3)]">
              {health.detail}
              {node.phase === 'serving' && servingSince && <> · up <Uptime since={servingSince} /></>}
            </p>
          </div>
          {heroAction()}
        </div>

        {readyProgress()}

        {node.pool && (
          <div className="mt-3.5 flex flex-wrap items-center gap-2 border-t border-[var(--n-line)] pt-3 text-[12.5px] text-[var(--n-text-3)]">
            <span className="font-semibold text-[var(--n-text-2)]">Pool</span>
            <span>Part {node.pool.part} of {node.pool.of} · layers {node.pool.firstLayer}–{node.pool.lastLayer}</span>
            {node.pool.others.length > 0 && <span>· with {joinNames(node.pool.others)}</span>}
            {node.pool.link && <span>· {node.pool.link}</span>}
          </div>
        )}
      </Card>

      {node.loadedModels.length > 0 && (
        <Section title={node.loadedModels.length === 1 ? 'Model' : 'Models'}>
          <LoadedModels models={node.loadedModels} />
        </Section>
      )}

      <Section title="Connection">
        <PathStrip hops={hops} onHop={(h) => h.key === 'api' && navigate('/settings#local-api')} />
        {fixes.map((h) => (
          <div key={h.key} role="status"
               className="mt-2 flex items-start gap-2.5 rounded-[12px] border px-4 py-3 text-[13.5px] leading-[1.45] text-[var(--n-text-2)]"
               style={{ borderColor: TONE_COLOR[h.tone], background: TONE_SOFT[h.tone] }}>
            <WarningCircle size={17} className="mt-px flex-none" color={TONE_COLOR[h.tone]} />
            <span><span className="font-semibold">{h.label}:</span> {h.fix}</span>
          </div>
        ))}
      </Section>

      <Section title="Vitals">
        <div className="grid grid-cols-3 gap-2.5">
          <Card className="px-3.5 py-3" title="How much of this device's GPU Nodea is using right now. Other apps don't count.">
            <Kicker>Nodea {usage?.source === 'cpu' ? 'CPU' : 'GPU'}</Kicker>
            <Big value={ready && usage?.percent != null ? Math.round(usage.percent) : null} unit="%" />
            <div className="mt-2"><Sparkline values={ready ? usageHistory : []} height={26} /></div>
          </Card>
          <Card className="px-3.5 py-3" title={`Tokens this ${thisDeviceNoun()} generated for the network in the last 24 hours.`}>
            <Kicker>Served · 24h</Kicker>
            <Big value={served ? compact.format(served.reduce((a, b) => a + b, 0)) : null} unit="tokens" />
            <div className="mt-2"><MiniBars values={served ?? []} height={26} /></div>
          </Card>
          <MemoryCard total={memory?.total_memory_mb} budget={memory ? memory.accelerator_memory_mb ?? Math.round(memory.total_memory_mb * 0.6) : undefined}
                      backend={node.backend} />
        </div>
      </Section>

    </div>
  )

  function heroAction() {
    if (ready) {
      // A managed policy may keep the device sharing.
      if (!showPauseControl(managedStatus, node.sharing)) return null
      return (
        <label className="flex flex-none cursor-pointer items-center gap-2.5">
          <span className="text-[13px] font-medium text-[var(--n-text-3)]">Share compute</span>
          <Toggle label="Share compute" on={node.sharing} onChange={(on) => (on ? node.setSharing(true) : node.requestPause())} />
        </label>
      )
    }
    if (node.phase === 'stalled' || node.phase === 'offline') return <Button variant="primary" onClick={node.retry}>Retry now</Button>
    if (node.phase === 'no-models' || node.phase === 'refused') {
      return <Button onClick={() => openInBrowser(WEB_CONSOLE_URL)}>Open web console <ArrowSquareOut size={13} /></Button>
    }
    return null
  }

  function readyProgress() {
    if (node.phase !== 'downloading' && node.phase !== 'loading' && node.phase !== 'stalled') return null
    const dl = node.phase !== 'loading'
    return (
      <div className="mt-4">
        <div className="mb-2 flex justify-between text-[12.5px] text-[var(--n-text-3)]">
          <span className="font-semibold text-[var(--n-text-2)]">{dl ? 'Step 1 of 2 · Download' : 'Step 2 of 2 · Load'}</span>
          <span className="font-mono">
            {dl ? downloadSummary(node.downloadedBytes, node.totalBytes, node.bytesPerSec, ' · ') ?? `${node.downloadProgress}%`
                : node.loadElapsedS !== undefined ? `${node.loadElapsedS}s` : ''}
          </span>
        </div>
        <div className="flex gap-1.5">
          <span className="block h-1.5 flex-1 overflow-hidden rounded-full bg-[var(--n-border)]">
            <span className="block h-full rounded-full transition-[width] duration-500"
                  style={{ width: dl ? `${node.downloadProgress}%` : '100%', background: node.phase === 'stalled' ? 'var(--n-bad)' : dl ? 'var(--n-accent)' : 'var(--n-accent-700)' }} />
          </span>
          <span className="relative block h-1.5 flex-1 overflow-hidden rounded-full bg-[var(--n-border)]">
            {!dl && <span className="n-slide absolute left-0 top-0 h-full w-[30%] rounded-full bg-[var(--n-accent)]" />}
          </span>
        </div>
      </div>
    )
  }
}

function Section({ title, action, children }: { title: string; action?: React.ReactNode; children: React.ReactNode }) {
  return (
    <section className="mt-4">
      <div className="mb-2 flex items-center justify-between px-1">
        <h2 className="text-[12.5px] font-semibold text-[var(--n-text-3)]">{title}</h2>
        {action}
      </div>
      {children}
    </section>
  )
}

function Big({ value, unit }: { value: string | number | null; unit: string }) {
  return (
    <div className="mt-1.5 flex items-baseline gap-1.5">
      <span className="text-[22px] font-semibold leading-none tracking-[-0.02em] text-[var(--n-text)] tabular-nums">{value ?? '—'}</span>
      {value !== null && <span className="text-[12px] font-medium text-[var(--n-text-4)]">{unit}</span>}
    </div>
  )
}

function MemoryCard({ total, budget, backend }: { total?: number; budget?: number; backend?: string }) {
  const gb = (mb: number) => (mb / 1024).toFixed(1)
  return (
    <Card className="px-3.5 py-3" title="The memory a model can use on this device: the GPU's working set, or 60% of RAM without one.">
      <Kicker>Memory for models</Kicker>
      <Big value={budget ? gb(budget) : null} unit={total ? `of ${gb(total)} GB` : 'GB'} />
      <div className="mt-3.5 h-1.5 overflow-hidden rounded-full bg-[var(--n-border)]">
        <div className="h-full rounded-full bg-[var(--n-accent-600)]" style={{ width: total && budget ? `${(budget / total) * 100}%` : 0 }} />
      </div>
      <div className="mt-1.5 text-[11.5px] text-[var(--n-text-4)]">{backend ? `Runs on ${backend}` : 'Detecting…'}</div>
    </Card>
  )
}

function Uptime({ since }: { since: number }) {
  const [now, setNow] = useState(Date.now())
  useEffect(() => {
    const t = setInterval(() => setNow(Date.now()), 30_000)
    return () => clearInterval(t)
  }, [])
  const m = Math.max(0, Math.floor((now - since) / 60_000))
  return <>{m < 60 ? `${m}m` : `${Math.floor(m / 60)}h ${m % 60}m`}</>
}
