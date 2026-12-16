import { Fragment } from 'react'
import { Desktop, Globe, ShareNetwork, Plugs } from '@phosphor-icons/react'
import { TONE_COLOR, TONE_SOFT, type Hop, type Tone } from '@/lib/nodeHealth'
import type { NodeEvent } from '@/hooks/useNodeEvents'

/* Building blocks shared by Status, Activity, Settings and the tray popover. */

export function StatusDot({ tone, size = 9 }: { tone: Tone; size?: number }) {
  const live = tone === 'ok' || tone === 'busy'
  return (
    <span className="relative inline-flex flex-none" style={{ width: size, height: size }}>
      {live && <span className="n-ping absolute inset-0 rounded-full" style={{ background: TONE_COLOR[tone] }} />}
      <span className="relative rounded-full" style={{ width: size, height: size, background: TONE_COLOR[tone] }} />
    </span>
  )
}

export function StatusPill({ tone, children }: { tone: Tone; children: React.ReactNode }) {
  return (
    <span className="inline-flex items-center gap-2 rounded-full px-2.5 py-1 text-[12px] font-semibold uppercase leading-none tracking-[0.07em]"
          style={{ background: TONE_SOFT[tone], color: TONE_COLOR[tone] }}>
      <StatusDot tone={tone} size={7} />
      {children}
    </span>
  )
}

export function Toggle({ on, onChange, label, size = 'md', disabled }: {
  on: boolean; onChange: (on: boolean) => void; label: string; size?: 'md' | 'lg'; disabled?: boolean
}) {
  const [w, h, k] = size === 'lg' ? [48, 28, 22] : [36, 20, 16]
  return (
    <button role="switch" aria-label={label} aria-checked={on} disabled={disabled} onClick={() => onChange(!on)}
            className="relative inline-block flex-none rounded-full transition-colors duration-200"
            style={{ width: w, height: h, background: on ? 'var(--n-accent-600)' : 'var(--n-border)' }}>
      <span className="absolute rounded-full shadow-[0_1px_3px_rgba(0,0,0,.4)] transition-[left,background] duration-200"
            style={{ width: k, height: k, top: (h - k) / 2, left: on ? w - k - (h - k) / 2 : (h - k) / 2, background: on ? 'var(--n-accent-100)' : 'var(--n-text-4)' }} />
    </button>
  )
}

export function Card({ children, className = '', ...rest }: React.HTMLAttributes<HTMLDivElement>) {
  return (
    <div {...rest} className={`rounded-[14px] border border-[var(--n-line)] bg-[var(--n-sidebar)] ${className}`}>
      {children}
    </div>
  )
}

export function Kicker({ children }: { children: React.ReactNode }) {
  return <div className="text-[11.5px] font-semibold uppercase leading-none tracking-[0.07em] text-[var(--n-text-4)]">{children}</div>
}

/** A line of the last readings, scaled 0-100. */
export function Sparkline({ values, height = 36, color = 'var(--n-accent)' }: { values: number[]; height?: number; color?: string }) {
  const W = 200
  if (values.length < 2) {
    return <div style={{ height }} className="flex items-end"><div className="h-px w-full bg-[var(--n-line-strong)]" /></div>
  }
  const step = W / (values.length - 1)
  const y = (v: number) => height - 2 - (Math.max(0, Math.min(100, v)) / 100) * (height - 4)
  const pts = values.map((v, i) => `${(i * step).toFixed(1)},${y(v).toFixed(1)}`).join(' ')
  return (
    <svg width="100%" height={height} viewBox={`0 0 ${W} ${height}`} preserveAspectRatio="none" aria-hidden>
      <defs>
        <linearGradient id="spark-fill" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0%" stopColor={color} stopOpacity="0.28" />
          <stop offset="100%" stopColor={color} stopOpacity="0" />
        </linearGradient>
      </defs>
      <polygon points={`0,${height} ${pts} ${W},${height}`} fill="url(#spark-fill)" />
      <polyline points={pts} fill="none" stroke={color} strokeWidth="1.75" strokeLinejoin="round" vectorEffect="non-scaling-stroke" />
    </svg>
  )
}

/** Small bars for a token series; the last (current) bucket is highlighted. */
export function MiniBars({ values, height = 36 }: { values: number[]; height?: number }) {
  const top = Math.max(...values, 1)
  return (
    <div className="flex items-end gap-[2px]" style={{ height }} aria-hidden>
      {values.map((v, i) => (
        <span key={i} className="flex-1 rounded-t-[2px]"
              style={{ height: `${Math.max((v / top) * 100, 4)}%`, background: i === values.length - 1 ? 'var(--n-accent)' : 'var(--n-accent-700)' }} />
      ))}
    </div>
  )
}

const HOP_ICON = { device: Desktop, network: Globe, links: ShareNetwork, api: Plugs }

/** The node's connection path: this device → Nodea → direct links → local API. */
export function PathStrip({ hops, compact = false, onHop }: { hops: Hop[]; compact?: boolean; onHop?: (hop: Hop) => void }) {
  return (
    <Card className={compact ? 'p-3' : 'px-3 py-2.5'}>
      <div className="flex items-stretch">
        {hops.map((hop, i) => {
          const Icon = HOP_ICON[hop.key]
          const next = hops[i + 1]
          // A wire takes the worse tone of its two ends.
          const wire = next && (rank(next.tone) > rank(hop.tone) ? next.tone : hop.tone)
          return (
            <Fragment key={hop.key}>
              <button type="button" onClick={() => onHop?.(hop)} disabled={!onHop}
                      className="min-w-0 flex-1 rounded-[10px] p-1.5 text-left transition-colors enabled:hover:bg-[var(--n-tint-hover)]"
                      style={{ pointerEvents: onHop ? undefined : 'none', opacity: 1 }}>
                <div className="flex items-center gap-2">
                  <span className="flex h-7 w-7 flex-none items-center justify-center rounded-[8px]"
                        style={{ background: TONE_SOFT[hop.tone], color: TONE_COLOR[hop.tone] }}>
                    <Icon size={15} weight="bold" />
                  </span>
                  {!compact && <span className="truncate text-[11px] font-semibold uppercase tracking-[0.07em] text-[var(--n-text-4)]">{hop.label}</span>}
                </div>
                <div className={`mt-1.5 truncate font-semibold leading-tight text-[var(--n-text)] ${compact ? 'text-[12.5px]' : 'text-[14px]'}`}>{compact ? hop.short ?? hop.value : hop.value}</div>
                {!compact && <div className="mt-0.5 truncate text-[12px] leading-tight text-[var(--n-text-3)]">{hop.sub}</div>}
              </button>
              {wire && <Wire tone={wire} compact={compact} />}
            </Fragment>
          )
        })}
      </div>
    </Card>
  )
}

const rank = (t: Tone) => ({ ok: 0, busy: 1, idle: 2, warn: 3, bad: 4 })[t]

function Wire({ tone, compact }: { tone: Tone; compact: boolean }) {
  const c = TONE_COLOR[tone]
  const flowing = tone === 'ok'
  return (
    <div className={`flex flex-none items-start ${compact ? 'w-3 pt-[18px]' : 'w-6 pt-[20px]'}`}>
      <div className={`h-[2px] w-full rounded-full ${flowing ? 'n-flow' : ''}`}
           style={{
             backgroundImage: tone === 'idle'
               ? 'linear-gradient(var(--n-line-strong), var(--n-line-strong))'
               : flowing
                 ? `repeating-linear-gradient(90deg, ${c} 0 8px, transparent 8px 12px)`
                 : `repeating-linear-gradient(90deg, ${c} 0 3px, transparent 3px 7px)`,
             backgroundSize: flowing ? '24px 2px' : undefined,
             opacity: flowing ? 0.8 : 1,
           }} />
    </div>
  )
}

const timeFmt = (t: number) => new Date(t).toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', hour12: false })

export function EventList({ events, limit, empty = 'Nothing happened yet.' }: { events: NodeEvent[]; limit?: number; empty?: string }) {
  const shown = limit ? events.slice(0, limit) : events
  if (shown.length === 0) return <p className="py-2 text-[13px] text-[var(--n-text-4)]">{empty}</p>
  return (
    <ol className="flex flex-col">
      {shown.map((e, i) => (
        <li key={`${e.at}-${i}`} className="flex items-center gap-3 py-[7px] text-[13px] leading-[1.35]">
          <span className="w-[38px] flex-none font-mono text-[12px] text-[var(--n-text-4)]">{timeFmt(e.at)}</span>
          <span className="h-1.5 w-1.5 flex-none rounded-full" style={{ background: TONE_COLOR[e.tone] }} />
          <span className="min-w-0 flex-1 text-[var(--n-text-2)]">{e.text}</span>
        </li>
      ))}
    </ol>
  )
}

export function Button({ children, onClick, variant = 'ghost', disabled, type = 'button', className = '' }: {
  children: React.ReactNode; onClick?: () => void; variant?: 'ghost' | 'primary' | 'quiet'; disabled?: boolean; type?: 'button' | 'submit'; className?: string
}) {
  const styles = {
    primary: 'bg-[var(--n-accent-700)] text-[var(--n-accent-100)] hover:bg-[var(--n-accent-600)]',
    ghost: 'border border-[var(--n-mute-4)] text-[var(--n-text-3)] hover:border-[var(--n-mute-2)] hover:text-[var(--n-text)]',
    quiet: 'text-[var(--n-accent-300)] hover:bg-[var(--n-tint-hover)]',
  }[variant]
  return (
    <button type={type} onClick={onClick} disabled={disabled}
            className={`inline-flex flex-none items-center justify-center gap-1.5 rounded-[8px] px-3 py-[7px] text-[13.5px] font-semibold leading-none transition-colors ${styles} ${className}`}>
      {children}
    </button>
  )
}
