import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'
import { LoadedModels } from './LoadedModels'

describe('LoadedModels', () => {
  afterEach(cleanup)

  it('shows one row per loaded model, with its context and memory', () => {
    render(
      <LoadedModels
        models={[
          { model_key: 'bartowski/SmolLM2-135M-Instruct-GGUF:Q4_K_M', model_name: 'SmolLM2-135M-Instruct-Q4_K_M.gguf', n_ctx: 8192, memory_mb: 310 },
          { model_key: 'unsloth/Qwen3-0.6B-GGUF:Q4_K_M', model_name: 'Qwen3-0.6B-Q4_K_M.gguf', n_ctx: 40960, memory_mb: 4608 },
        ]}
      />
    )

    const rows = screen.getAllByTestId('loaded-model')
    expect(rows).toHaveLength(2)
    expect(rows[0].textContent).toContain('SmolLM2 135M Instruct')
    expect(rows[0].textContent).toContain('8,192 tokens')
    expect(rows[1].textContent).toContain('Qwen3 0.6B')
    expect(rows[1].textContent).toContain('40,960 tokens')
    expect(rows[1].textContent).toContain('4.5 GB')
  })

  it('leaves out what it does not know', () => {
    render(<LoadedModels models={[{ model_key: 'local.gguf', model_name: 'local.gguf' }]} />)

    const row = screen.getByTestId('loaded-model')
    expect(row.textContent).toContain('local.gguf')
    expect(row.textContent).not.toContain('tokens')
  })
})
