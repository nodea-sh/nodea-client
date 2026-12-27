import { Cube } from '@phosphor-icons/react'
import type { LoadedModel } from '@/hooks/useNodePhase'
import { formatMemory, modelDisplayName } from '@/lib/recommendedModels'
import { Card } from '@/components/node/parts'

const tokens = new Intl.NumberFormat('en-US')

/* Every model this device holds (R2.8): one row each, with the context it
 * runs with and the memory it takes. */
export function LoadedModels({ models }: { models: LoadedModel[] }) {
  return (
    <Card className="divide-y divide-[var(--n-line)]">
      {models.map((m) => (
        <div key={m.model_key} data-testid="loaded-model"
             className="flex items-center justify-between gap-4 px-4 py-2.5 text-[13px]">
          <div className="flex min-w-0 items-center gap-2">
            <Cube size={14} color="var(--n-text-4)" className="flex-none" />
            <span className="truncate font-medium text-[var(--n-text-2)]" title={m.model_name}>
              {modelDisplayName(m.model_key)}
            </span>
          </div>
          <span className="flex-none font-mono text-[12px] text-[var(--n-text-4)]">
            {[m.n_ctx ? `${tokens.format(m.n_ctx)} tokens` : null, m.memory_mb ? formatMemory(m.memory_mb) : null]
              .filter(Boolean)
              .join(' · ')}
          </span>
        </div>
      ))}
    </Card>
  )
}
