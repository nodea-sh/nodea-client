import { useEffect, useRef, useState } from 'react'
import { NavLink, Outlet, useLocation, useNavigate } from 'react-router-dom'
import { listen } from '@tauri-apps/api/event'
import { ArrowClockwise, ArrowSquareOut, BookOpen, SignOut, X } from '@phosphor-icons/react'
import { useAuth } from '@/contexts/AuthContext'
import { useShellState } from '@/hooks/useShell'
import { useUpdater, type Updater } from '@/hooks/useUpdater'
import { DeviceLimitBlockedScreen } from '@/components/DeviceLimitBlockedScreen'
import { PausePoolDialog } from '@/components/NodeStatusWidget'
import { DemoSwitcher } from '@/components/DemoSwitcher'
import { StatusDot } from '@/components/node/parts'
import { nodeHealth } from '@/lib/nodeHealth'
import { WEB_CONSOLE_URL, DOCS_URL, openInBrowser } from '@/lib/webConsole'
import { initialsOf, resolveDisplayName } from '@/lib/displayName'
import { isDemoMode } from '@/lib/mockTauri'
import { canSelfUpdate } from '@/lib/managed'

const TABS = [
  { to: '/status', label: 'Status' },
  { to: '/activity', label: 'Activity' },
  { to: '/settings', label: 'Settings' },
]

/* The node app's one frame: a titlebar with three tabs and the account menu.
 * No sidebar - everything about the organization lives in the web console. */
export function AppLayout() {
  const shell = useShellState()
  const { node } = shell
  const { accountInactive, isManaged, managedStatus } = useAuth()
  const health = nodeHealth(node, accountInactive)
  // A managed policy may leave updates to the organization.
  const selfUpdate = canSelfUpdate(managedStatus)
  const { search } = useLocation()
  const updater = useUpdater()
  const navigate = useNavigate()

  // The tray popover's Settings item opens this window on a page.
  useEffect(() => {
    if (isDemoMode()) return
    const unlisten = listen<string>('navigate', (event) => navigate(event.payload))
    return () => { unlisten.then((stop) => stop()) }
  }, [navigate])

  // A managed device waits for capacity on its own screen instead (see ProtectedRoute).
  if (!isManaged && node.phase === 'stalled' && node.message && /device limit/i.test(node.message)) {
    return <DeviceLimitBlockedScreen message={node.message} />
  }

  return (
    <div className="flex h-screen flex-col overflow-hidden bg-[var(--n-bg)]">
      <header className="n-drag relative flex h-[52px] flex-none items-center border-b border-[var(--n-line)] pl-[84px] pr-3"
              data-tauri-drag-region>
        <div className="flex items-center gap-2 text-[13px] font-semibold text-[var(--n-text-3)]" data-tauri-drag-region>
          <StatusDot tone={health.tone} size={7} />
          {health.label}
        </div>

        <nav className="absolute left-1/2 flex -translate-x-1/2 gap-0.5 rounded-[9px] bg-[var(--n-sidebar)] p-[3px]">
          {TABS.map(({ to, label }) => (
            <NavLink key={to} to={{ pathname: to, search }}
              className={({ isActive }) =>
                `rounded-[7px] px-3.5 py-[6px] text-[13px] font-semibold leading-none transition-colors ${
                  isActive ? 'bg-[var(--n-tint-selected)] text-[var(--n-accent-200)]' : 'text-[var(--n-text-4)] hover:text-[var(--n-text-2)]'
                }`}>
              {label}
            </NavLink>
          ))}
        </nav>

        <div className="ml-auto flex items-center gap-2">
          {selfUpdate && <UpdateChip updater={updater} />}
          <AccountMenu updater={updater} selfUpdate={selfUpdate} />
        </div>
      </header>

      <main className="min-h-0 flex-1 overflow-y-auto">
        <Outlet context={shell} />
      </main>

      {node.pool && (
        <PausePoolDialog open={node.confirmingPause} modelName={node.pool.modelName}
                         onCancel={() => node.resolvePause(false)} onConfirm={() => node.resolvePause(true)} />
      )}
      {isDemoMode() && <DemoSwitcher />}
    </div>
  )
}

/* Shown only once there is something to act on: a downloaded update. */
function UpdateChip({ updater }: { updater: Updater }) {
  const { update, dismissed, dismiss, restart } = updater
  if (update.state === 'installing') {
    return (
      <span role="status" className="flex items-center gap-1.5 text-[12.5px] text-[var(--n-text-3)]">
        <ArrowClockwise size={13} className="n-spin" />
        {update.finishing_requests ? 'Finishing current request…' : 'Restarting…'}
      </span>
    )
  }
  if (update.state !== 'ready' || dismissed) return null
  return (
    <span className="flex items-center rounded-full bg-[var(--n-tint-active)] pl-3 pr-1 text-[12.5px] font-semibold text-[var(--n-accent-200)]">
      <button onClick={restart} className="py-1.5">Update ready · Restart</button>
      <button onClick={dismiss} aria-label="Dismiss update" className="ml-1 rounded-full p-1 hover:bg-[var(--n-tint-hover)]"><X size={11} /></button>
    </span>
  )
}

function AccountMenu({ updater, selfUpdate }: { updater: Updater; selfUpdate: boolean }) {
  const { user, logout, isManaged, managedStatus } = useAuth()
  const [open, setOpen] = useState(false)
  const ref = useRef<HTMLDivElement>(null)
  // A managed device has no signed-in user: it shows its organization.
  const name = isManaged
    ? managedStatus?.org_name ?? 'Managed device'
    : resolveDisplayName(user?.name, undefined, user?.email)
  const detail = isManaged ? managedStatus?.member ?? 'Managed by your organization' : user?.email

  useEffect(() => {
    if (!open) return
    const close = (e: MouseEvent) => ref.current && !ref.current.contains(e.target as Node) && setOpen(false)
    window.addEventListener('mousedown', close)
    return () => window.removeEventListener('mousedown', close)
  }, [open])

  const item = 'flex w-full items-center gap-2.5 rounded-[7px] px-2.5 py-[7px] text-left text-[13.5px] font-medium text-[var(--n-text-2)] transition-colors hover:bg-[var(--n-tint-selected)] hover:text-[var(--n-accent-200)]'
  return (
    <div ref={ref} className="relative">
      <button onClick={() => setOpen((o) => !o)} aria-label="Account" aria-expanded={open}
              className="flex h-7 w-7 items-center justify-center rounded-full bg-[var(--n-accent-800)] text-[11.5px] font-semibold text-[var(--n-accent-300)] ring-[var(--n-accent-600)] transition hover:ring-2">
        {initialsOf(name)}
      </button>
      {open && (
        <div className="absolute right-0 top-[calc(100%+8px)] z-20 w-[248px] rounded-[12px] bg-[var(--n-raised)] p-1.5 shadow-[var(--n-shadow-md)]">
          <div className="px-2.5 pb-2.5 pt-2">
            <div className="truncate text-[14px] font-semibold text-[var(--n-text)]">{name}</div>
            <div className="truncate text-[12.5px] text-[var(--n-text-4)]">{detail}</div>
          </div>
          <div className="mx-1 mb-1 h-px bg-[var(--n-border)]" />
          <button className={item} onClick={() => { setOpen(false); openInBrowser(WEB_CONSOLE_URL) }}><ArrowSquareOut size={15} />Open web console</button>
          <button className={item} onClick={() => { setOpen(false); openInBrowser(DOCS_URL) }}><BookOpen size={15} />Docs</button>
          {selfUpdate && (
            <button className={item} onClick={() => { setOpen(false); updater.check() }}><ArrowClockwise size={15} />Check for updates</button>
          )}
          {!isManaged && (
            <>
              <div className="mx-1 my-1 h-px bg-[var(--n-border)]" />
              <button className={item} onClick={logout}><SignOut size={15} />Sign out</button>
            </>
          )}
        </div>
      )}
    </div>
  )
}
