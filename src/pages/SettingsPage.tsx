import { useEffect, useState } from 'react'
import { useLocation } from 'react-router-dom'
import { invoke } from '@tauri-apps/api/core'
import { ArrowsClockwise, Check, Code, Copy, Eye, EyeSlash } from '@phosphor-icons/react'
import { useAuth } from '@/contexts/AuthContext'
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogFooter,
  DialogHeader,
  DialogTitle,
} from '@/components/ui/dialog'
import { maskToken, snippet, SNIPPET_LABELS, type SnippetKind, useLocalApi } from '@/hooks/useLocalApi'
import { apiClient } from '@/lib/api'
import { canPause, canSelfUpdate, showPauseControl } from '@/lib/managed'
import { useDeviceSelf } from '@/hooks/useDeviceSelf'
import { isDemoMode, mockInvoke } from '@/lib/mockTauri'
import { isTauriApp } from '@/lib/platform'
import { useShell } from '@/hooks/useShell'
import { usePower } from '@/hooks/usePower'
import { isOpenAtLogin, setOpenAtLogin } from '@/lib/autostart'
import { WEB_CONSOLE_URL, openInBrowser } from '@/lib/webConsole'
import { version as appVersion } from '../../package.json'

interface ModelCacheInfo {
  path: string
  size_bytes: number
}

function formatGB(bytes: number): string {
  return `${(bytes / 1024 ** 3).toFixed(1)} GB`
}

export function SettingsPage() {
  const { node } = useShell()
  const { user, logout, managedStatus, isManaged } = useAuth()
  const [cache, setCache] = useState<ModelCacheInfo | null>(null)
  const power = usePower()
  const [atLogin, setAtLogin] = useOpenAtLogin()
  const { hash } = useLocation()

  useEffect(() => {
    const demo = isDemoMode()
    ;(demo ? mockInvoke : invoke)<ModelCacheInfo>('get_model_cache_info')
      .then(setCache)
      .catch(console.error)
  }, [])

  useEffect(() => {
    if (hash) document.getElementById(hash.slice(1))?.scrollIntoView({ behavior: 'smooth', block: 'start' })
  }, [hash])

  const revealCache = () => {
    if (!cache) return
    if (isDemoMode()) {
      mockInvoke('reveal_model_cache').catch(console.error)
    } else if (isTauriApp()) {
      invoke('reveal_model_cache').catch(console.error)
    }
  }

  return (
    <div className="mx-auto grid max-w-[860px] grid-cols-2 items-start gap-x-3 px-6 py-4">
      <div className="flex flex-col gap-4">
        <Group title="Sharing">
          {showPauseControl(managedStatus, node.sharing)
            ? <Row title="Share compute" description="Offer spare capacity to your organization."
                   control={<Switch label="Share compute" on={node.sharing}
                                    onChange={(on) => (on ? node.setSharing(true) : node.requestPause())} />} />
            : <Row title="Share compute" description="Always on: your organization manages this device." control={null} />}
          {/* Pausing on battery is a pause too. */}
          {canPause(managedStatus) && (
            <Row title="Only while plugged in"
                 description={power.view && !power.view.has_battery ? 'No battery on this device.' : 'Pause on battery, resume on power.'}
                 control={<Switch label="Only while plugged in" on={power.view?.plugged_in_only ?? false}
                                  disabled={!power.view?.has_battery} onChange={power.setPluggedInOnly} />} />
          )}
          {!isManaged && (
            <Row title="Open at login" description="Start in the menu bar so sharing resumes."
                 control={<Switch label="Open at login" on={atLogin ?? false} disabled={atLogin === null}
                                  onChange={setAtLogin} />} />
          )}
        </Group>

        <Group title="This device">
          {isManaged ? <ManagedNodeNameRow /> : <NodeNameRow />}
          <Row title="Model cache"
               description={cache ? <span title={cache.path}>{formatGB(cache.size_bytes)} · {cache.path}</span> : 'Calculating…'}
               control={<GhostButton onClick={revealCache} disabled={!cache}>Reveal</GhostButton>} />
        </Group>
      </div>

      <div className="flex flex-col gap-4">
        <LocalApiSection model={node.orgModelRef} />

        {isManaged ? (
          <Group title="Organization">
            <Row title={`Managed by ${managedStatus?.org_name ?? 'your organization'}`}
                 description={managedStatus?.member ?? 'This device connects as itself.'} control={null} />
            <Row title={`Nodea ${appVersion}`}
                 description={canSelfUpdate(managedStatus) ? 'Updates install when you restart.' : 'Updates are managed by your organization.'}
                 control={null} />
          </Group>
        ) : (
          <Group title="Account">
            <Row title={user?.email ?? 'Signed in'} description="Team, models and keys live on the web."
                 control={<GhostButton onClick={() => openInBrowser(WEB_CONSOLE_URL)}>Web console</GhostButton>} />
            <Row title={`Nodea ${appVersion}`} description="Updates install when you restart."
                 control={<GhostButton onClick={logout}>Sign out</GhostButton>} />
          </Group>
        )}
      </div>
    </div>
  )
}

/* Settings › Open at login; null until read. */
function useOpenAtLogin(): [boolean | null, (on: boolean) => void] {
  const [on, setOn] = useState<boolean | null>(null)
  useEffect(() => {
    isOpenAtLogin().then(setOn).catch((err) => {
      console.error(err)
      setOn(false)
    })
  }, [])
  const set = (next: boolean) => {
    const previous = on
    setOn(next)
    setOpenAtLogin(next).catch((err) => {
      console.error(err)
      setOn(previous)
    })
  }
  return [on, set]
}

function Group({ title, children, id }: { title: string; children: React.ReactNode; id?: string }) {
  return (
    <section id={id} aria-label={title} className="scroll-mt-6">
      <h2 className="mb-2 px-1 text-[12.5px] font-semibold text-[var(--n-text-3)]">{title}</h2>
      <div className="divide-y divide-[var(--n-line)] rounded-[14px] border border-[var(--n-line)] bg-[var(--n-sidebar)]">
        {children}
      </div>
    </section>
  )
}

/* Settings › Local API (P2P project 2 §4.7, US-071): an OpenAI-compatible
 * API on 127.0.0.1 for apps on this computer, with the local token. */
function LocalApiSection({ model }: { model: string | null }) {
  const { view, error, setEnabled, regenerate } = useLocalApi()
  const [shown, setShown] = useState(false)
  const [kind, setKind] = useState<SnippetKind>('python')
  const [confirming, setConfirming] = useState(false)
  const [copied, setCopied] = useState<string | null>(null)
  const [served, setServed] = useState<string | null>(null)
  const [codeOpen, setCodeOpen] = useState(false)
  const { isManaged } = useAuth()
  // A managed device reads them with its own token (GET /device/v1/self).
  const deviceSelf = useDeviceSelf(isManaged)

  // The snippet names a model by its registry ref, as the API expects; one a
  // device serves right now answers it, an enabled one not yet loaded may not.
  useEffect(() => {
    if (isManaged) {
      setServed(deviceSelf?.available_models[0] ?? null)
      return
    }
    apiClient.getAvailableModels()
      .then((models) => setServed(models[0] ?? null))
      .catch(() => setServed(null))
  }, [model, isManaged, deviceSelf])

  if (!view) return null
  const modelRef = served ?? model ?? 'your-model'

  const copy = (what: string, text: string) => {
    navigator.clipboard.writeText(text).then(() => setCopied(what)).catch(console.error)
  }
  const serving = view.enabled && view.url && view.token
  const problem = error ?? view.error

  return (
    <Group id="local-api" title="Local API">
      <Row title="Local API"
           description={problem
             ? <span role="alert" className="text-[var(--n-text-2)]">{problem}</span>
             : 'For apps on this computer only.'}
           control={<Switch label="Local API" on={view.enabled} onChange={(on) => { setShown(false); setEnabled(on) }} />} />
      {serving && (
        <>
          <Row title="Base URL" description={<code data-testid="local-api-url">{view.url}</code>}
               control={
                 <IconButton label={copied === 'url' ? 'Copied' : 'Copy URL'} onClick={() => copy('url', view.url!)}>
                   {copied === 'url' ? <Check size={15} /> : <Copy size={15} />}
                 </IconButton>
               } />
          <Row title="Token"
               description={<code data-testid="local-api-token">{shown ? view.token : maskToken(view.token!)}</code>}
               control={
                 <span className="flex flex-none gap-0.5">
                   <IconButton label={shown ? 'Hide token' : 'Show token'} onClick={() => setShown(!shown)}>
                     {shown ? <EyeSlash size={15} /> : <Eye size={15} />}
                   </IconButton>
                   <IconButton label={copied === 'token' ? 'Copied' : 'Copy token'} onClick={() => copy('token', view.token!)}>
                     {copied === 'token' ? <Check size={15} /> : <Copy size={15} />}
                   </IconButton>
                   <IconButton label="Regenerate token" onClick={() => setConfirming(true)}>
                     <ArrowsClockwise size={15} />
                   </IconButton>
                 </span>
               } />
          <button type="button" onClick={() => setCodeOpen(true)}
                  className="flex w-full items-center gap-2 px-4 py-3 text-left text-[13px] font-semibold text-[var(--n-accent-300)] transition-colors hover:bg-[var(--n-tint-hover)]"
                  style={{ borderRadius: '0 0 14px 14px' }}>
            <Code size={15} /> Connect an app
            <span className="ml-auto text-[12px] font-normal text-[var(--n-text-4)]">Python · JS · env · curl</span>
          </button>
        </>
      )}

      <Dialog open={codeOpen} onOpenChange={setCodeOpen}>
        <DialogContent className="max-w-[600px]">
          <DialogHeader>
            <DialogTitle>Connect an app</DialogTitle>
            <DialogDescription>Any OpenAI-compatible client works. Point it at this computer.</DialogDescription>
          </DialogHeader>
          <div role="tablist" aria-label="Snippets" className="flex gap-1.5">
            {(Object.keys(SNIPPET_LABELS) as SnippetKind[]).map((k) => (
              <button key={k} role="tab" aria-selected={kind === k} onClick={() => setKind(k)}
                      className="rounded-[6px] px-2.5 py-1 text-[13px] font-semibold"
                      style={{
                        color: kind === k ? 'var(--n-text)' : 'var(--n-text-4)',
                        background: kind === k ? 'var(--n-mute-4)' : 'transparent',
                      }}>
                {SNIPPET_LABELS[k]}
              </button>
            ))}
          </div>
          {serving && (
            <pre data-testid="local-api-snippet"
                 className="max-h-[300px] overflow-auto whitespace-pre rounded-[8px] bg-[var(--n-sidebar)] p-3 text-[12.5px] leading-[1.5] text-[var(--n-text-2)]">
              {snippet(kind, view.url!, shown ? view.token! : maskToken(view.token!), modelRef)}
            </pre>
          )}
          <DialogFooter>
            <GhostButton onClick={() => serving && copy('snippet', snippet(kind, view.url!, view.token!, modelRef))}>
              {copied === 'snippet' ? 'Copied' : 'Copy snippet'}
            </GhostButton>
          </DialogFooter>
        </DialogContent>
      </Dialog>

      <Dialog open={confirming} onOpenChange={setConfirming}>
        <DialogContent>
          <DialogHeader>
            <DialogTitle>Regenerate the local token?</DialogTitle>
            <DialogDescription>
              Apps using the old token will stop working until you give them the new one.
            </DialogDescription>
          </DialogHeader>
          <DialogFooter>
            <GhostButton onClick={() => setConfirming(false)}>Cancel</GhostButton>
            <button type="button"
                    onClick={() => { setConfirming(false); setCopied(null); regenerate() }}
                    className="rounded-[8px] bg-[var(--n-danger,#b42318)] px-[13px] py-[7px] text-[14px] font-semibold leading-none text-white">
              Regenerate token
            </button>
          </DialogFooter>
        </DialogContent>
      </Dialog>
    </Group>
  )
}

const MAX_NODE_NAME_LENGTH = 64

type NodeName =
  | { state: 'loading' }
  // The backend creates a device's record on its first connection, so a
  // device that never connected has no name to change yet.
  | { state: 'unknown' }
  | { state: 'failed' }
  | { state: 'ready'; deviceId: string; name: string }

const NODE_NAME_STATUS = {
  loading: 'Loading…',
  unknown: 'Connect once to name this node.',
  failed: "Couldn't load this node's name.",
} as const

function NodeNameRow() {
  const [node, setNode] = useState<NodeName>({ state: 'loading' })
  // null while not editing.
  const [draft, setDraft] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<string | null>(null)

  useEffect(() => {
    const demo = isDemoMode()
    ;(demo ? mockInvoke : invoke)<string>('get_device_id')
      .then(async (deviceId) => {
        const device = await apiClient.getDevice(deviceId)
        setNode({ state: 'ready', deviceId, name: device.name })
      })
      .catch((err) => {
        if ((err as { status?: number }).status === 404) {
          setNode({ state: 'unknown' })
        } else {
          console.error(err)
          setNode({ state: 'failed' })
        }
      })
  }, [])

  const startEditing = () => {
    if (node.state !== 'ready') return
    setDraft(node.name)
    setError(null)
  }

  const cancel = () => {
    setDraft(null)
    setError(null)
  }

  const save = async (e: React.FormEvent) => {
    e.preventDefault()
    if (node.state !== 'ready' || draft === null) return
    const name = draft.trim()
    if (!name) {
      setError('Enter a name.')
      return
    }
    if (name === node.name) {
      cancel()
      return
    }
    setBusy(true)
    setError(null)
    try {
      const device = await apiClient.updateDevice(node.deviceId, { name })
      setNode({ ...node, name: device.name })
      setDraft(null)
    } catch (err) {
      setError(err instanceof Error ? err.message : "Couldn't rename this node.")
    } finally {
      setBusy(false)
    }
  }

  if (node.state !== 'ready') {
    return <Row title="Node name" description={NODE_NAME_STATUS[node.state]} control={null} />
  }

  if (draft === null) {
    return <Row title="Node name" description={node.name}
                control={<GhostButton onClick={startEditing}>Rename</GhostButton>} />
  }

  return (
    <form onSubmit={save} onKeyDown={(e) => e.key === 'Escape' && cancel()}>
      <Row title="Node name"
           description={
             <>
               <input value={draft} autoFocus aria-label="Node name" maxLength={MAX_NODE_NAME_LENGTH}
                      disabled={busy} onChange={(e) => setDraft(e.target.value)}
                      className="w-full min-w-0 rounded-[7px] border border-[var(--n-mute-4)] bg-transparent px-2 py-1 text-[13.5px] text-[var(--n-text)] outline-none focus:border-[var(--n-mute-2)]" />
               {error && <span role="alert" className="mt-1 block text-[12.5px] text-[var(--n-text-2)]">{error}</span>}
             </>
           }
           control={
             <span className="flex flex-none gap-2">
               <GhostButton onClick={cancel} disabled={busy}>Cancel</GhostButton>
               <GhostButton type="submit" disabled={busy}>Save</GhostButton>
             </span>
           } />
    </form>
  )
}

/* A managed device's name is its organization's to change. */
function ManagedNodeNameRow() {
  const deviceSelf = useDeviceSelf(true)
  return <Row title="Node name" description={deviceSelf?.device.name ?? 'Loading…'} control={null} />
}

function Row({ title, description, control }: {
  title: React.ReactNode; description: React.ReactNode; control: React.ReactNode
}) {
  return (
    <div className="flex min-h-[52px] items-center justify-between gap-4 px-4 py-2">
      <span className="min-w-0">
        <span className="block truncate text-[13.5px] font-semibold leading-[1.3] text-[var(--n-text)]">{title}</span>
        <span className="mt-0.5 block truncate text-[12.5px] leading-[1.45] text-[var(--n-text-4)]">{description}</span>
      </span>
      {control}
    </div>
  )
}

function IconButton({ label, onClick, children }: { label: string; onClick: () => void; children: React.ReactNode }) {
  return (
    <button type="button" aria-label={label} title={label} onClick={onClick}
            className="grid h-7 w-7 flex-none place-items-center rounded-[7px] text-[var(--n-text-4)] transition-colors hover:bg-[var(--n-tint-hover)] hover:text-[var(--n-text-2)]">
      {children}
    </button>
  )
}

function Switch({ label, on, onChange, disabled }: {
  label: string; on: boolean; onChange: (v: boolean) => void; disabled?: boolean
}) {
  return (
    <button role="switch" aria-label={label} aria-checked={on} disabled={disabled} onClick={() => onChange(!on)}
            className="relative inline-block h-5 w-9 flex-none rounded-[10px] transition-colors duration-[180ms] disabled:opacity-40"
            style={{ background: on ? 'var(--n-accent-700)' : 'var(--n-border)' }}>
      <span className="absolute top-0.5 h-4 w-4 rounded-full transition-[left,background] duration-[180ms]"
            style={{ left: on ? 18 : 2, background: on ? 'var(--n-accent-200)' : 'var(--n-text-4)' }} />
    </button>
  )
}

function GhostButton({ children, onClick, disabled, type = 'button' }: {
  children: React.ReactNode; onClick?: () => void; disabled?: boolean; type?: 'button' | 'submit'
}) {
  return (
    <button type={type} onClick={onClick} disabled={disabled}
      className="flex-none rounded-[7px] border border-[var(--n-mute-4)] px-[11px] py-[6px] text-[13px] font-semibold leading-none text-[var(--n-text-4)] transition-colors hover:border-[var(--n-mute-2)] hover:text-[var(--n-text-2)]">
      {children}
    </button>
  )
}
