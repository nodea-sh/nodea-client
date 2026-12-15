import { test, expect, type Page } from '@playwright/test'

/**
 * Activity page, in demo mode: the tokens served by all the user's devices
 * (mockApi getGeneratedTokens) on a throughput chart, Nodea's GPU over the
 * last 90s, the Local API and reconnect counts, and the event log (seeded in
 * demo mode by src/hooks/useNodeEvents.ts).
 */
async function gotoActivity(page: Page, query = '') {
  await page.goto(`/activity?demo=true&phase=serving${query}`)
  await page.waitForLoadState('domcontentloaded')
}

const main = (page: Page) => page.getByRole('main')

test.describe('Activity (demo mode)', () => {
  test('shows the served total, GPU, Local API, reconnects and the event log', async ({ page }) => {
    await gotoActivity(page, '&usage=42&localApi=on')

    await expect(main(page).getByText('Served · last 24h')).toBeVisible()
    await expect(main(page).getByText('tokens, all your devices')).toBeVisible()
    await expect(main(page).getByText('Nodea GPU · 90s')).toBeVisible()
    await expect(main(page).getByText('42%', { exact: true })).toBeVisible()
    await expect(main(page).getByText('Local API · 1h')).toBeVisible()
    await expect(main(page).getByText('12', { exact: true })).toBeVisible()
    await expect(main(page).getByText('Reconnects')).toBeVisible()
    // One "Reconnected…" event in the seeded log.
    await expect(main(page).getByText('recovered')).toBeVisible()

    await expect(main(page).getByText('Event log')).toBeVisible()
    await expect(main(page).getByText('Reconnected to Nodea after 8s')).toBeVisible()
    await expect(main(page).getByText('Model loaded in 12.4s')).toBeVisible()
  })

  test('the Local API figure points to Settings while it is off', async ({ page }) => {
    await gotoActivity(page)

    await expect(main(page).getByText('Off', { exact: true })).toBeVisible()
    await expect(main(page).getByText('in Settings')).toBeVisible()
  })

  test('a CPU-only device shows Nodea CPU', async ({ page }) => {
    await gotoActivity(page, '&usage=33&usageSource=cpu')

    await expect(main(page).getByText('Nodea CPU · 90s')).toBeVisible()
    await expect(main(page).getByText('33%', { exact: true })).toBeVisible()
  })

  test('the range buttons switch the chart and the total it sums', async ({ page }) => {
    await gotoActivity(page)
    const bars = page.getByTestId('throughput-bar')

    await expect(bars).toHaveCount(25) // 1d: hourly

    await page.getByRole('button', { name: '1h', exact: true }).click()
    await expect(main(page).getByText('Served · last hour')).toBeVisible()
    await expect(bars).toHaveCount(31) // 2-minute buckets
    await expect(page.getByText('−60m', { exact: true })).toBeVisible()
    await expect(page.getByText('−30m', { exact: true })).toBeVisible()

    await page.getByRole('button', { name: '1w', exact: true }).click()
    await expect(main(page).getByText('Served · last 7 days')).toBeVisible()
    await expect(bars).toHaveCount(29) // 6-hour buckets

    await page.getByRole('button', { name: '1d', exact: true }).click()
    await expect(main(page).getByText('Served · last 24h')).toBeVisible()
    await expect(bars).toHaveCount(25)
  })

  test('labels the value axis and shows each bar\'s rate on hover', async ({ page }) => {
    await gotoActivity(page)

    await expect(page.getByTestId('throughput-axis')).toContainText('0')
    const tooltip = page.getByRole('tooltip').filter({ hasText: 'tok/min' })
    await expect(tooltip.first()).toBeHidden()

    await page.getByTestId('throughput-bar').nth(10).hover()
    await expect(tooltip.filter({ visible: true })).toHaveCount(1)
    await expect(tooltip.filter({ visible: true })).toContainText(/[\d,.]+ tok\/min/)
  })
})
