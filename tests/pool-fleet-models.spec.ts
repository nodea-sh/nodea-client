import { test, expect, type Page } from '@playwright/test'

/**
 * Pool information on the desktop Fleet and Models pages (spec §17.3,
 * US-065), the same as the web console's, in demo mode. `?phase=pool-*`
 * makes "MacBook Pro" (this device) part 1 of 2 of Llama 3.3 70B Instruct and
 * "iPhone 15" part 2 (src/lib/mockTauri.ts demoPool, mockApi.ts fleetDevices).
 * `?pooling=<state>|off` adds a 72B model in that pooling state; `off` is the
 * platform kill switch (no `pooling` object).
 */
const POOL_MODEL = 'Llama 3.3 70B Instruct'
const BIG_MODEL = 'Qwen2.5 72B Instruct'

async function goto(page: Page, path: string, query: string) {
  await page.goto(`${path}?demo=true&${query}`)
  await page.waitForLoadState('domcontentloaded')
}

const fleetRow = (page: Page, name: string) =>
  page.locator('div.grid').filter({ has: page.getByRole('link', { name: `Open ${name} in the web console` }) })

const modelRow = (page: Page, name: string) =>
  page.getByTestId('model-row').filter({ hasText: name })

test.describe('Fleet: pool members (US-065)', () => {
  test('marks each pool member with its part, layer range and the pool status', async ({ page }) => {
    await goto(page, '/fleet', 'phase=pool-serving')

    const head = fleetRow(page, 'MacBook Pro')
    await expect(head.getByText(`${POOL_MODEL} · Part 1 of 2`)).toBeVisible()
    await expect(head.getByText('Layers 0–39')).toBeVisible()
    await expect(head.getByRole('img', { name: 'Pool ready' })).toBeVisible()

    const tail = fleetRow(page, 'iPhone 15')
    await expect(tail.getByText(`${POOL_MODEL} · Part 2 of 2`)).toBeVisible()
    await expect(tail.getByText('Layers 40–79')).toBeVisible()

    // A device outside the pool keeps its plain model column.
    const other = fleetRow(page, 'iPad Air')
    await expect(other.getByText('iPad Air 5th Gen')).toBeVisible()
    await expect(other.getByTestId('pool-part')).toHaveCount(0)
  })

  test('the status dot follows the pool', async ({ page }) => {
    await goto(page, '/fleet', 'phase=pool-degraded')
    await expect(fleetRow(page, 'MacBook Pro').getByRole('img', { name: 'Pool degraded' })).toBeVisible()
  })

  test('no pool, no part', async ({ page }) => {
    await goto(page, '/fleet', 'phase=serving')
    await expect(page.getByText('MacBook Pro M3')).toBeVisible()
    await expect(page.getByTestId('pool-part')).toHaveCount(0)
  })
})

test.describe('Models: pooling badges (§16.1, §17.3)', () => {
  test('a pooled model says so and counts its pool as one unit', async ({ page }) => {
    await goto(page, '/models', 'phase=pool-serving')

    const row = modelRow(page, POOL_MODEL)
    await expect(row.getByTestId('pooling-badge')).toContainText('Pooled across 2 devices')
    await expect(row.getByText('Slower per token than a single device')).toBeVisible()
    await expect(row.getByText('1 pool (2 devices)')).toBeVisible()
  })

  test('a degraded pool says a member is missing', async ({ page }) => {
    await goto(page, '/models', 'phase=pool-degraded')
    await expect(modelRow(page, POOL_MODEL).getByText('Degraded: a member is missing')).toBeVisible()
  })

  const states: [string, string, string][] = [
    ['needs_pool', 'Needs 2 devices', 'Waiting for devices'],
    ['over_cap', 'Needs 6 devices', 'Pooling currently supports up to 4'],
    ['insufficient_memory', 'Not enough memory', 'Your fleet needs about 12.4 GB more'],
    ['pooling_off', 'Too large for one device', 'An admin can allow splitting models across devices in Settings'],
    ['not_splittable', 'Too large for one device', "This model can't be pooled"],
  ]
  for (const [state, badge, detail] of states) {
    test(`${state}: "${badge}"`, async ({ page }) => {
      await goto(page, '/models', `phase=serving&pooling=${state}`)

      const row = modelRow(page, BIG_MODEL)
      await expect(row.getByTestId('pooling-badge')).toContainText(badge)
      await expect(row.getByText(detail)).toBeVisible()
    })
  }

  test('hidden when the platform kill switch is off', async ({ page }) => {
    await goto(page, '/models', 'phase=serving&pooling=off')

    const row = modelRow(page, BIG_MODEL)
    await expect(row).toBeVisible()
    await expect(row.getByText('0 devices')).toBeVisible()
    await expect(page.getByTestId('pooling-badge')).toHaveCount(0)
  })

  test('models that fit one device carry no badge', async ({ page }) => {
    await goto(page, '/models', 'phase=serving')
    await expect(page.getByTestId('model-row')).toHaveCount(2)
    await expect(page.getByTestId('pooling-badge')).toHaveCount(0)
  })
})
