import { useEffect, useRef, useState } from 'react'
import { invoke } from '@tauri-apps/api/core'
import { emit } from '@tauri-apps/api/event'
import { getCurrentWindow, LogicalSize } from '@tauri-apps/api/window'
import { useNavigate } from 'react-router-dom'
import { useAuth } from '@/contexts/AuthContext'
import { isReadyPhase } from '@/hooks/useNodePhase'
import { useShellState } from '@/hooks/useShell'
import { useServedTokens } from '@/hooks/useServedTokens'
import { useUpdater } from '@/hooks/useUpdater'
import { isDemoMode } from '@/lib/mockTauri'
import { canSelfUpdate, managedCopy, showPauseControl } from '@/lib/managed'
import { nodeHealth, type Tone } from '@/lib/nodeHealth'
import { DemoSwitcher } from '@/components/DemoSwitcher'
import { PausePoolDialog } from '@/components/NodeStatusWidget'
import { StatusDot } from '@/components/node/parts'
import './TrayPage.css'

const compact = new Intl.NumberFormat('en-US', { notation: 'compact', maximumFractionDigits: 1 })

const WIDTH = 280 // WIDTH in src-tauri/src/popover.rs

/* macOS system colours for the status dot. */
const DOT: Record<Tone, string> = { ok: '#34c759', busy: '#ff9f0a', warn: '#ff9f0a', bad: '#ff453a', idle: '#8e8e93' }

const isMac = /Macintosh|Mac OS X/.test(navigator.userAgent)
/* Shortcut hints, as a macOS menu shows them; Windows tray menus show none. */
const KEYS = isMac ? { open: '⌘O', settings: '⌘,', quit: '⌘Q' } : null

/* The menu-bar popover, laid out like a native menu (the Wi-Fi or Bluetooth
 * menu): the app with its sharing switch, one status line, then plain items.
 * Everything else lives in the main window. In the app it is the content of
 * a small borderless window anchored to the tray icon (src-tauri/src/popover.rs),
 * which leaves the connection to the main window; in demo mode it is drawn
 * on a fake desktop so it can be judged in context. */
export function TrayPage() {
  const demo = isDemoMode()
  const { node } = useShellState({ passive: !demo })
  const { accountInactive, managedStatus } = useAuth()
  // A managed device that is not active says why instead of a node status.
  const managedState = managedCopy(managedStatus)
  const { update, restart } = useUpdater()
  const navigate = useNavigate()
  const health = nodeHealth(node, accountInactive)
  const ready = isReadyPhase(node.phase)
  const hourly = useServedTokens()
  const served = hourly ? hourly.reduce((a, b) => a + b, 0) : null
  const menu = useRef<HTMLDivElement>(null)

  // On macOS the window draws the menu material; the page only needs to let it show.
  useEffect(() => {
    if (demo || !isMac) return
    document.documentElement.classList.add('tray-vibrant')
    return () => document.documentElement.classList.remove('tray-vibrant')
  }, [demo])

  // The window takes the height of what it shows, which changes with the phase.
  useEffect(() => {
    if (demo || !menu.current) return
    const observer = new ResizeObserver(([entry]) => {
      const height = Math.ceil(entry.target.getBoundingClientRect().height)
      getCurrentWindow().setSize(new LogicalSize(WIDTH, height)).catch(console.error)
    })
    observer.observe(menu.current)
    return () => observer.disconnect()
  }, [demo])

  const openApp = (pathname = '/status') => demo
    ? navigate({ pathname, search: window.location.search })
    : invoke('open_main_window').then(() => { if (pathname !== '/status') return emit('navigate', pathname) }).catch(console.error)
  const quit = () => !demo && invoke('quit_app').catch(console.error)
  // A pool member's pause needs the confirmation that lives in the main
  // window (US-066), as with the tray menu's Sharing item.
  const pause = () => {
    if (demo || !node.pool) return node.requestPause()
    invoke('open_main_window').then(() => emit('pause-requested')).catch(console.error)
  }

  // Escape closes it and the shortcuts it shows work, like a menu.
  const keys = useRef({ openApp, quit })
  keys.current = { openApp, quit }
  useEffect(() => {
    if (demo) return
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') invoke('hide_tray_popover').catch(console.error)
      if (!isMac || !e.metaKey) return
      if (e.key === 'o') keys.current.openApp()
      else if (e.key === ',') keys.current.openApp('/settings')
      else if (e.key === 'q') keys.current.quit()
      else return
      e.preventDefault()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [demo])

  const status = managedState
    ? managedState.label
    : node.phase === 'downloading' ? `${health.headline} · ${Math.round(node.downloadProgress)}%` : health.headline
  const dot = managedState ? DOT[managedState.tone] : DOT[health.tone]

  const popover = (
    <div ref={menu} className={`tray-menu ${demo ? 'floating' : ''}`}>
      <div className="tray-head">
        <span className="tray-title">Nodea</span>
        {!managedState && showPauseControl(managedStatus, node.sharing) && (
          <button role="switch" aria-label="Share compute" aria-checked={node.sharing} disabled={!ready}
                  className="tray-switch" onClick={() => (node.sharing ? pause() : node.setSharing(true))} />
        )}
      </div>
      <div className="tray-block">
        <div className="tray-line">
          <span className="tray-dot" style={{ background: dot }} />
          <span>{status}</span>
        </div>
        {!managedState && node.phase === 'serving' && node.sharing && served !== null && (
          <div className="tray-line quiet"><span>{compact.format(served)} tokens served in 24h</span></div>
        )}
        {!managedState && (node.phase === 'downloading' || node.phase === 'loading') && (
          <div className="tray-progress">
            {node.phase === 'downloading'
              ? <div style={{ width: `${node.downloadProgress}%` }} />
              : <div className="indeterminate" />}
          </div>
        )}
        {!managedState && (node.phase === 'offline' || node.phase === 'stalled') && (
          <button className="tray-retry" onClick={node.retry}>Retry</button>
        )}
      </div>

      <div className="tray-sep" />
      <MenuItem onClick={() => openApp()} hint={KEYS?.open}>Open Nodea</MenuItem>
      <MenuItem onClick={() => openApp('/settings')} hint={KEYS?.settings}>Settings…</MenuItem>
      {canSelfUpdate(managedStatus) && (update.state === 'ready' || update.state === 'installing') && (
        <MenuItem onClick={restart} disabled={update.state === 'installing'}>
          {update.state === 'ready' ? 'Restart to Update' : 'Installing Update…'}
        </MenuItem>
      )}
      <div className="tray-sep" />
      <MenuItem onClick={quit} hint={KEYS?.quit}>Quit Nodea</MenuItem>

      {demo && node.pool && (
        <PausePoolDialog open={node.confirmingPause} modelName={node.pool.modelName}
                         onCancel={() => node.resolvePause(false)} onConfirm={() => node.resolvePause(true)} />
      )}
    </div>
  )

  if (!demo) return popover

  return (
    <div className="relative h-screen overflow-hidden"
         style={{ background: 'radial-gradient(1200px 700px at 70% 20%, #3b3566 0%, #1d1c33 45%, #0f1020 100%)' }}>
      <FakeMenuBar tone={health.tone} />
      <div className="absolute right-[150px] top-[30px]">{popover}</div>
      <DemoSwitcher />
    </div>
  )
}

function MenuItem({ children, hint, onClick, disabled }: {
  children: React.ReactNode; hint?: string; onClick: () => void; disabled?: boolean
}) {
  return (
    <button className="tray-item" onClick={onClick} disabled={disabled}>
      <span>{children}</span>
      {hint && <span className="tray-key" aria-hidden>{hint}</span>}
    </button>
  )
}

function FakeMenuBar({ tone }: { tone: Parameters<typeof StatusDot>[0]['tone'] }) {
  const [now, setNow] = useState(new Date())
  useEffect(() => {
    const t = setInterval(() => setNow(new Date()), 30_000)
    return () => clearInterval(t)
  }, [])
  return (
    <div className="flex h-[26px] items-center justify-end gap-4 bg-black/30 px-4 text-[12.5px] font-medium text-white/85 backdrop-blur">
      <span className="flex h-[20px] items-center gap-1.5 rounded-[5px] bg-white/20 px-2">
        <span className="text-[13px] font-bold leading-none">n</span>
        <StatusDot tone={tone} size={6} />
      </span>
      <span>{now.toLocaleDateString([], { weekday: 'short', day: 'numeric', month: 'short' })}</span>
      <span>{now.toLocaleTimeString([], { hour: '2-digit', minute: '2-digit', hour12: false })}</span>
    </div>
  )
}
