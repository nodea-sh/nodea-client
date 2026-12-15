import { useState } from 'react'
import { useLocation } from 'react-router-dom'
import { Flask, X } from '@phosphor-icons/react'
import { artifactRoute, IS_ARTIFACT, SCENARIOS } from '@/lib/demoScenarios'

/* Dev/demo only: jump between node states. Each scenario is a set of the
 * mock's URL params (src/lib/mockTauri.ts, src/lib/mockApi.ts); picking one
 * reloads, because the mock pins its state at start. */
export function DemoSwitcher() {
  const [open, setOpen] = useState(false)
  const { pathname, search } = useLocation()
  const current = new URLSearchParams(search)
  current.delete('demo')
  const currentKey = current.toString()

  const tray = pathname === '/tray'
  const active = IS_ARTIFACT ? artifactRoute().scenario.params : currentKey
  // The artifact build has no query string: the scenario lives in the #hash
  // (prototypeBoot.ts reloads on a change).
  const go = (path: string, params: string) => {
    if (IS_ARTIFACT) {
      const id = SCENARIOS.find((s) => s.params === params)?.id ?? 'sharing'
      window.location.hash = path === '/tray' ? `tray-${id}` : id
      return
    }
    window.location.href = `${path}?demo=true${params ? `&${params}` : ''}`
  }
  const groups = [...new Set(SCENARIOS.map((s) => s.group))]

  return (
    <div className="fixed bottom-4 left-4 z-50">
      {open ? (
        <div className="w-[270px] rounded-[14px] bg-[var(--n-raised)] p-2 shadow-[var(--n-shadow-lg)]">
          <div className="flex items-center justify-between px-2 pb-1 pt-1">
            <span className="text-[12px] font-semibold uppercase tracking-[0.07em] text-[var(--n-text-4)]">Prototype states</span>
            <button onClick={() => setOpen(false)} aria-label="Close" className="rounded p-1 text-[var(--n-text-4)] hover:text-[var(--n-text)]"><X size={13} /></button>
          </div>
          <div className="max-h-[60vh] overflow-y-auto">
            {groups.map((g) => (
              <div key={g} className="mt-1">
                <div className="px-2 pb-0.5 pt-1.5 text-[11px] font-semibold text-[var(--n-text-4)]">{g}</div>
                {SCENARIOS.filter((s) => s.group === g).map((s) => (
                  <button key={s.label} onClick={() => go(tray ? '/tray' : pathname, s.params)}
                          className={`block w-full rounded-[7px] px-2 py-[6px] text-left text-[13px] transition-colors hover:bg-[var(--n-tint-selected)] ${
                            active === s.params ? 'bg-[var(--n-tint-active)] font-semibold text-[var(--n-accent-200)]' : 'text-[var(--n-text-2)]'}`}>
                    {s.label}
                  </button>
                ))}
              </div>
            ))}
          </div>
          <div className="mt-1.5 border-t border-[var(--n-border)] px-1 pt-1.5">
            <button onClick={() => go(tray ? '/status' : '/tray', active)}
                    className="block w-full rounded-[7px] px-2 py-[7px] text-left text-[13px] font-semibold text-[var(--n-accent-300)] hover:bg-[var(--n-tint-selected)]">
              {tray ? '← Back to the app window' : 'Menu-bar popover →'}
            </button>
          </div>
        </div>
      ) : (
        <button onClick={() => setOpen(true)}
                className="flex items-center gap-2 rounded-full bg-[var(--n-raised)] px-3.5 py-2 text-[12.5px] font-semibold text-[var(--n-text-2)] shadow-[var(--n-shadow-md)] hover:text-[var(--n-text)]">
          <Flask size={14} /> States
        </button>
      )}
    </div>
  )
}
