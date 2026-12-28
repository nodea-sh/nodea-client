import { managedCopy, type ManagedStatus } from '@/lib/managed'
import { StatusPill } from '@/components/node/parts'
import { DemoSwitcher } from '@/components/DemoSwitcher'
import { isDemoMode } from '@/lib/mockTauri'

/* A managed device that is not active yet, or any more: enrolling, waiting
 * for approval or for capacity, a configuration error, removed. Nothing to
 * sign in to and nothing to change here; the organization decides. */
export function ManagedStateScreen({ status }: { status: ManagedStatus }) {
  const copy = managedCopy(status)
  if (!copy) return null
  return (
    <div data-testid="managed-screen" data-state={status.state ?? undefined}
         className="flex h-screen items-center justify-center bg-[var(--n-bg)] px-6">
      <div className="max-w-[420px] text-center">
        <StatusPill tone={copy.tone}>{copy.label}</StatusPill>
        <h1 className="mt-4 text-[19px] font-semibold leading-tight tracking-[-0.01em] text-[var(--n-text)]">{copy.headline}</h1>
        <p className="mt-2 text-[13.5px] leading-[1.5] text-[var(--n-text-3)]">{copy.detail}</p>
        {status.org_name && (
          <p className="mt-5 text-[12.5px] text-[var(--n-text-4)]">
            Managed by {status.org_name}{status.member ? ` · ${status.member}` : ''}
          </p>
        )}
      </div>
      {isDemoMode() && <DemoSwitcher />}
    </div>
  )
}
