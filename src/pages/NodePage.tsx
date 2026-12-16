import { useEffect, useState } from 'react'
import { useOutletContext } from 'react-router-dom'
import { CircleNotch, DownloadSimple, CheckCircle, CircleDashed, Broadcast, WifiSlash, Prohibit, Cube, UsersThree, LinkBreak } from '@phosphor-icons/react'
import { useAuth } from '@/contexts/AuthContext'
import { apiClient, type TokenStatsResponse } from '@/lib/api'
import { ThroughputChart, type ChartRange } from '@/components/ThroughputChart'
import { announceModelsChanged, isReadyPhase, type NodeState, type PoolInfo } from '@/hooks/useNodePhase'
import { AddModelsDialog } from '@/components/AddModelsDialog'
import { SetupChecklist } from '@/components/SetupChecklist'
import { PrimaryButton } from '@/components/nocturne'
import { downloadSummary, formatBytes, formatDuration, joinNames } from '@/lib/utils'
import { thisDeviceNoun } from '@/lib/platform'
import { useNodeaUsage } from '@/hooks/useNodeaUsage'
import { useP2pStatus } from '@/hooks/useP2pStatus'
import { useLocalApi } from '@/hooks/useLocalApi'
import { usageRing, USAGE_TOOLTIP } from '@/lib/usageRing'

export function NodePage() {
  const node = useOutletContext<NodeState>()
  const { organization, accountInactive, isAdmin } = useAuth()
  const [addingModel, setAddingModel] = useState(false)
  // While setting up, the download/load progress lives in the sidebar
  // widget only; the checklist takes this space.
  const [settingUp, setSettingUp] = useState(false)
  const [range, setRange] = useState<ChartRange>('1d')
  const [chartStats, setChartStats] = useState<TokenStatsResponse[]>([])
  const [dayStats, setDayStats] = useState<TokenStatsResponse[]>([])
  const ready = isReadyPhase(node.phase)
  const usage = useNodeaUsage(ready)
  const p2p = useP2pStatus()
  const localApi = useLocalApi().view

  useEffect(() => {
    let cancelled = false
    // The stat strip always sums the last day; the chart shows the selected
    // range. One request covers both while the chart is on 1d.
    const refresh = async () => {
      try {
        const day = await apiClient.getConsumedTokens('1d')
        const chart = range === '1d' ? day : await apiClient.getConsumedTokens(range)
        if (cancelled) return
        setDayStats(day)
        setChartStats(chart)
      } catch (err) {
        console.error(err)
      }
    }
    refresh()
    // The stat strip and chart reflect real backend usage (Playground
    // requests, or actual served traffic) - poll instead of fetching once,
    // or the chart just freezes at whatever existed when the page mounted.
    const interval = setInterval(refresh, 15000)
    return () => {
      cancelled = true
      clearInterval(interval)
    }
  }, [range])

  const gettingReady =
    node.phase === 'downloading' || node.phase === 'loading' || node.phase === 'connecting' || node.phase === 'stalled' ||
    node.phase === 'pool-waiting' || node.phase === 'pool-degraded'

  const pool = node.pool
  const hero: {
    kicker: string | null
    KickerIcon: typeof Broadcast
    spin: boolean
    title: React.ReactNode
    body: string
    ringPct: number
    ringLabel: string
    ringCaption: string
    ringColor: string
  } = {
    downloading: {
      kicker: 'Stage 1 of 2 · Downloading',
      KickerIcon: DownloadSimple,
      spin: false,
      title: 'Fetching the model for this device.',
      body: `${node.modelName ?? 'The model'}, chosen for this hardware. It downloads once and stays cached.`,
      ringPct: node.downloadProgress,
      ringLabel: `${node.downloadProgress}%`,
      ringCaption: 'downloaded',
      ringColor: 'var(--n-accent)',
    },
    loading: {
      kicker: 'Stage 2 of 2 · Loading',
      KickerIcon: CircleNotch,
      spin: true,
      title: 'Loading the model into memory.',
      body: 'Weights are on disk. Nodea is loading them into memory, once per launch.',
      ringPct: 100,
      ringLabel: node.loadElapsedS === undefined ? '—' : `${node.loadElapsedS}s`,
      ringCaption: 'elapsed',
      ringColor: 'var(--n-accent-700)',
    },
    connecting: {
      kicker: 'Connecting',
      KickerIcon: CircleNotch,
      spin: true,
      title: 'Reaching the coordinator.',
      body: 'Nodea is opening a connection for this device.',
      ringPct: 0,
      ringLabel: '—',
      ringCaption: 'connecting',
      ringColor: 'var(--n-mute-2)',
    },
    stalled: {
      kicker: 'Interrupted',
      KickerIcon: DownloadSimple,
      spin: false,
      title: 'The download stopped.',
      body: node.message ?? 'Retry to start the download again.',
      ringPct: node.downloadProgress,
      ringLabel: `${node.downloadProgress}%`,
      ringCaption: 'downloaded',
      ringColor: 'var(--n-mute-2)',
    },
    offline: {
      kicker: 'Offline',
      KickerIcon: WifiSlash,
      spin: false,
      title: "Can't reach the coordinator.",
      body: 'Nodea keeps retrying on its own. The model stays on this device, so sharing resumes as soon as the connection does.',
      ringPct: 0,
      ringLabel: '—',
      ringCaption: 'offline',
      ringColor: 'var(--n-mute-2)',
    },
    refused: accountInactive
      ? {
          kicker: 'Account deactivated',
          KickerIcon: Prohibit,
          spin: false,
          title: `An admin deactivated your account${organization?.name ? ` in ${organization.name}` : ''}.`,
          body: 'This device stopped sharing compute. Ask an admin to reactivate you, or leave the organization in Settings.',
          ringPct: 0,
          ringLabel: '—',
          ringCaption: 'not sharing',
          ringColor: 'var(--n-mute-2)',
        }
      : {
          kicker: 'Not sharing',
          KickerIcon: Prohibit,
          spin: false,
          title: 'The server refused this account.',
          body: node.message ? `${node.message}. This device stopped sharing compute.` : 'This device stopped sharing compute.',
          ringPct: 0,
          ringLabel: '—',
          ringCaption: 'not sharing',
          ringColor: 'var(--n-mute-2)',
        },
    serving: {
      kicker: null,
      KickerIcon: Broadcast,
      spin: false,
      title: 'This device is serving the network.',
      body: node.modelName
        ? node.loadMs !== undefined
          ? `${node.modelName}, loaded in ${formatDuration(node.loadMs)}.`
          : `${node.modelName} is loaded.`
        : '',
      ...usageRing(usage),
      ringColor: 'var(--n-accent)',
    },
    'no-models': {
      kicker: 'Waiting for a model',
      KickerIcon: Cube,
      spin: false,
      title: isAdmin ? 'Add a model to start serving.' : 'Waiting for an admin to add a model.',
      body: isAdmin
        ? `${organization?.name ?? 'Your organization'} has no models yet, so this device has nothing to serve. Pick one and it starts downloading on its own.`
        : 'Your organization has no models yet. This device starts serving on its own once an admin adds one.',
      ringPct: 0,
      ringLabel: '—',
      ringCaption: 'no model',
      ringColor: 'var(--n-mute-2)',
    },
    paused: {
      kicker: null,
      KickerIcon: Broadcast,
      spin: false,
      title: 'Paused. This device is idle.',
      body: node.modelName
        ? `${node.modelName} is still in memory. Turn sharing back on and it picks up within seconds.`
        : '',
      ...usageRing(usage),
      ringColor: 'var(--n-mute-2)',
    },
    // Only reached by a pool member (derivePhase); poolHero() gives the copy.
    'pool-waiting': {
      kicker: 'Waiting for the pool',
      KickerIcon: UsersThree,
      spin: false,
      title: '',
      body: '',
      ...usageRing(usage),
      ringColor: 'var(--n-mute-2)',
    },
    'pool-degraded': {
      kicker: 'Pool degraded',
      KickerIcon: LinkBreak,
      spin: false,
      title: '',
      body: '',
      ...usageRing(usage),
      ringColor: 'var(--n-mute-2)',
    },
  }[node.phase]
  if (pool) Object.assign(hero, poolHero(node, pool))

  return (
    <div className="px-[30px] pt-[30px]">
      <div className="flex items-start justify-between gap-6">
        <div>
          {hero.kicker && (
            <div className="flex items-center gap-2 text-[13px] font-semibold uppercase leading-none tracking-[0.09em] text-[var(--n-accent-400)]">
              <hero.KickerIcon size={14} className={hero.spin ? 'n-spin' : undefined} />
              {node.phase === 'serving' ? `Serving · ${organization?.name}` : hero.kicker}
            </div>
          )}
          <h1 className="mt-3.5 max-w-[440px] text-[32px] font-semibold leading-[1.15] tracking-[-0.02em] text-[var(--n-text)] [text-wrap:pretty]">
            {hero.title}
          </h1>
          {hero.body && (
            <p className="mt-2.5 max-w-[400px] text-[15px] leading-[1.6] text-[var(--n-text-4)]">{hero.body}</p>
          )}
          {node.phase === 'no-models' && isAdmin && (
            <div className="mt-5">
              <PrimaryButton onClick={() => setAddingModel(true)}>Add a model</PrimaryButton>
            </div>
          )}
        </div>
        <CapacityRing pct={hero.ringPct} label={hero.ringLabel} caption={hero.ringCaption} color={hero.ringColor}
                      tooltip={ready ? USAGE_TOOLTIP : undefined} />
      </div>

      {p2p?.os_denied && <LocalNetworkNotice />}
      {localApi?.enabled && localApi.port !== null && (
        <p data-testid="local-api-status" className="mt-4 text-[14px] leading-[1.5] text-[var(--n-text-4)]">
          Local API on port {localApi.port} · {localApi.served_last_hour}{' '}
          {localApi.served_last_hour === 1 ? 'request' : 'requests'} in the last hour
        </p>
      )}
      {localApi?.enabled && localApi.private_mode && localApi.private_refusals_last_hour > 0 && (
        /* P2P project 2 §10.5: Direct only refused what no device could take. */
        <div role="status" data-testid="private-route-unavailable"
          className="mt-4 rounded-[10px] border border-[var(--n-border)] px-4 py-3 text-[14px] leading-[1.5]">
          <p className="font-medium text-[var(--n-text-2)]">
            {localApi.private_refusals_last_hour}{' '}
            {localApi.private_refusals_last_hour === 1 ? 'request' : 'requests'} from apps on this computer
            failed in the last hour
          </p>
          <p className="text-[var(--n-text-4)]">
            Your organization uses Direct only, so requests never go through Nodea. No device of your
            organization on this network could take them: check that a device serving the model is on
            and connected to this network.
          </p>
        </div>
      )}

      <SetupChecklist node={node} onVisibleChange={setSettingUp} />

      {/* Connecting means nothing is assigned yet: no model, so no checklist for one. */}
      {node.phase === 'no-models' ? null : gettingReady ? (settingUp || node.phase === 'connecting' ? null : node.pool ? <PoolChecklist node={node} pool={node.pool} /> : <ReadyChecklist node={node} />) : (
        <>
          <StatStrip stats={dayStats} />
          <ThroughputChart stats={chartStats} range={range} onRangeChange={setRange} />
        </>
      )}

      <AddModelsDialog open={addingModel} onOpenChange={setAddingModel}
                       onAdded={() => {
                         setAddingModel(false)
                         announceModelsChanged()
                       }} />
    </div>
  )
}

/* The hero for a pool member (spec §17.1): which part of which model, its
 * layers and share size, and who it waits for. Phases without pool copy keep
 * the whole-model hero. */
function poolHero(node: NodeState, pool: PoolInfo): { title: React.ReactNode; body: string } | null {
  const partOf = `part ${pool.part} of ${pool.of}`
  const layers = `layers ${pool.firstLayer}–${pool.lastLayer}`
  const noun = thisDeviceNoun()
  switch (node.phase) {
    case 'downloading':
      return {
        title: `Downloading ${partOf} of ${pool.modelName} — ${layers}${node.totalBytes > 0 ? ` · ${formatBytes(node.totalBytes)}` : ''}`,
        body: "Only this device's share of the model downloads. It stays cached.",
      }
    case 'loading':
      return {
        title: `Loading ${layers} into memory`,
        body: `This ${noun}'s ${partOf} of ${pool.modelName} is on disk. It loads once per launch.`,
      }
    case 'pool-waiting':
      return {
        title: pool.waitingFor.length > 0
          ? `Waiting for ${joinNames(pool.waitingFor)} to be ready`
          : 'Waiting for the other devices in the pool',
        body: `This ${noun} holds ${partOf} of ${pool.modelName} (${layers}). Requests start once every part is loaded.`,
      }
    case 'pool-degraded':
      return {
        title: `${pool.waitingFor[0] ?? 'A device in the pool'} disconnected — waiting for the pool to be repaired`,
        body: `${pool.modelName} is stopped until the pool is repaired. This ${noun} keeps its part loaded.`,
      }
    case 'serving':
      return {
        title: (
          <>
            This {noun} is serving <strong>{partOf}</strong> of {pool.modelName}
            {pool.others.length > 0 && `, with ${joinNames(pool.others)}`}
          </>
        ),
        body: (node.loadMs !== undefined
          ? `Layers ${pool.firstLayer}–${pool.lastLayer}, loaded in ${formatDuration(node.loadMs)}.`
          : `Layers ${pool.firstLayer}–${pool.lastLayer} are loaded.`) + (pool.link ? ` ${pool.link}.` : ''),
      }
    default:
      return null
  }
}

/* The checklist for a pool member: this part's download and load, then the
 * other members, then requests (US-065). */
function PoolChecklist({ node, pool }: { node: NodeState; pool: PoolInfo }) {
  const dl = node.phase === 'downloading' || node.phase === 'stalled'
  const ld = node.phase === 'loading'
  const waiting = node.phase === 'pool-waiting' || node.phase === 'pool-degraded'
  const layers = `Layers ${pool.firstLayer}–${pool.lastLayer}`
  const others = pool.others.length > 0 ? joinNames(pool.others) : 'The other devices'

  const rows: ChecklistRow[] = [
    {
      title: 'Fetching this part',
      sub: dl
        ? `${layers} · ${downloadSummary(node.downloadedBytes, node.totalBytes, node.bytesPerSec, ' at ') ?? 'Starting download…'}`
        : `${layers} on disk`,
      value: dl ? 'In progress' : 'Done',
      state: dl ? 'busy' : 'done',
    },
    {
      title: 'Loading this part',
      sub: dl ? 'Waiting for the download' : node.backend ? `On ${node.backend}` : 'Into memory',
      value: ld && node.loadElapsedS !== undefined ? `${node.loadElapsedS}s` : '—',
      state: ld ? 'busy' : dl ? 'idle' : 'done',
    },
    {
      title: 'Waiting for the other devices in the pool',
      sub: waiting
        ? pool.waitingFor.length > 0 ? `Waiting for ${joinNames(pool.waitingFor)}` : 'Waiting for the pool to be ready'
        : dl || ld ? `${others} load their parts too` : `${others} ready`,
      value: '—',
      state: waiting ? 'busy' : dl || ld ? 'idle' : 'done',
    },
    {
      title: 'Accepting requests',
      sub: 'Starts on its own once every part is loaded',
      value: '—',
      state: 'idle',
    },
  ]
  return <Checklist rows={rows} label="Pool checklist" />
}

function CapacityRing({ pct, label, caption, color, tooltip }: {
  pct: number; label: string; caption: string; color: string; tooltip?: string
}) {
  const CIRC = 440
  return (
    <div className="relative h-[168px] w-[168px] flex-none" title={tooltip} data-testid="usage-ring">
      <svg width="168" height="168" viewBox="0 0 168 168">
        <circle cx="84" cy="84" r="70" fill="none" stroke="var(--n-line-strong)" strokeWidth="10" />
        <circle cx="84" cy="84" r="70" fill="none" stroke={color} strokeWidth="10" strokeLinecap="round"
                strokeDasharray={CIRC} strokeDashoffset={CIRC - (CIRC * pct) / 100}
                transform="rotate(-90 84 84)"
                style={{ transition: 'stroke-dashoffset .4s ease, stroke .3s ease' }} />
      </svg>
      <div className="absolute inset-0 flex flex-col items-center justify-center gap-[3px]">
        <span className="text-[28px] font-semibold leading-none tracking-[-0.02em] text-[var(--n-text)]">{label}</span>
        <span className="text-[12.5px] font-medium uppercase leading-none tracking-[0.06em] text-[var(--n-text-3)]">{caption}</span>
      </div>
    </div>
  )
}

/**
 * Only "Tokens · 24h" is real (the 1d apiClient.getConsumedTokens() series). The design's
 * Requests / Median latency / Uptime cells have no backend field yet, so
 * they're dropped rather than shown as invented numbers.
 */
function StatStrip({ stats }: { stats: TokenStatsResponse[] }) {
  const lastDay = stats.reduce((s, x) => s + x.value, 0)
  return (
    <div className="mt-[26px] w-fit overflow-hidden rounded-[12px] border border-[var(--n-line)] bg-[var(--n-sidebar)]">
      <div className="px-4 py-3.5">
        <div className="text-[12.5px] font-medium uppercase leading-none tracking-[0.06em] text-[var(--n-text-3)]">Tokens · 24h</div>
        <div className="mt-[7px] text-[23px] font-semibold leading-none text-[var(--n-text)]">
          {new Intl.NumberFormat('en-US').format(lastDay)}
        </div>
      </div>
    </div>
  )
}

function ReadyChecklist({ node }: { node: NodeState }) {
  const dl = node.phase === 'downloading' || node.phase === 'stalled'
  const ld = node.phase === 'loading'
  const onBackend = node.backend ? `On ${node.backend}` : 'Into memory'

  const rows = [
    {
      title: 'Fetching weights',
      sub: dl
        ? downloadSummary(node.downloadedBytes, node.totalBytes, node.bytesPerSec, ' at ') ?? 'Starting download…'
        : 'On disk',
      value: dl ? 'In progress' : 'Done',
      state: dl ? 'busy' : 'done',
    },
    {
      title: 'Loading into memory',
      sub: dl ? 'Waiting for the download' : onBackend,
      value: ld && node.loadElapsedS !== undefined ? `${node.loadElapsedS}s` : '—',
      state: ld ? 'busy' : dl ? 'idle' : 'done',
    },
    {
      title: 'Accepting requests',
      sub: dl || ld ? 'Starts on its own when the model is ready' : 'First request answered moments ago',
      value: dl || ld ? '—' : 'Live',
      state: dl || ld ? 'idle' : 'live',
    },
  ] as const

  return <Checklist rows={rows} />
}

type ChecklistRow = { title: string; sub: string; value: string; state: 'done' | 'busy' | 'idle' | 'live' }

function Checklist({ rows, label }: { rows: readonly ChecklistRow[]; label?: string }) {
  return (
    <div aria-label={label} className="mt-[30px] overflow-hidden rounded-[12px] border border-[var(--n-line)]">
      {rows.map((r, i) => (
        <div key={r.title}
             className={`flex items-center gap-3 bg-[var(--n-sidebar)] px-[18px] py-3.5 ${i ? 'border-t border-[var(--n-line)]' : ''}`}>
          {r.state === 'done' && <CheckCircle size={17} color="var(--n-accent-400)" />}
          {r.state === 'busy' && <CircleNotch size={17} color="var(--n-accent-400)" className="n-spin" />}
          {r.state === 'idle' && <CircleDashed size={17} color="var(--n-mute)" />}
          {r.state === 'live' && <Broadcast size={17} color="var(--n-accent-400)" />}
          <span className="min-w-0 flex-1">
            <span className="block text-[15px] font-semibold leading-[1.3]"
                  style={{ color: r.state === 'idle' ? 'var(--n-text-4)' : r.state === 'done' ? 'var(--n-text-2)' : 'var(--n-text)' }}>
              {r.title}
            </span>
            <span className="mt-[3px] block text-[13.5px] leading-[1.3] text-[var(--n-text-3)]">{r.sub}</span>
          </span>
          <span className="font-mono text-[13.5px] font-medium leading-none text-[var(--n-text-2)]">{r.value}</span>
        </div>
      ))}
    </div>
  )
}

/* macOS refused local-network access, so direct links to the
 * organization's other devices on this network fail (p2p shared base §11). */
function LocalNetworkNotice() {
  return (
    <div role="status" data-testid="local-network-notice"
         className="mt-6 flex items-start gap-3 rounded-[10px] border border-[var(--n-border)] px-4 py-3 text-[14px] leading-[1.45] text-[var(--n-text-2)]">
      <WifiSlash size={18} className="mt-0.5 flex-none text-[var(--n-accent-400)]" />
      <span>
        Nodea can't reach your organization's devices on this network. Allow Nodea in System Settings ›
        Privacy &amp; Security › Local Network to link to them directly.
      </span>
    </div>
  )
}
