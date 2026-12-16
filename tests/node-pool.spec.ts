import { test, expect, type Page } from '@playwright/test'

/**
 * A pool member's Status page and pause (spec §17, US-065, US-066), in demo
 * mode. `?phase=part-*|pool-*` pins this device as part 1 of 2 (layers 0–39, a
 * 19.8 GB share) of Llama 3.3 70B Instruct, pooled with "Office PC": the
 * placement comes from the mock Tauri status, the pool's members and status
 * from the mock /v1/models (src/lib/mockTauri.ts demoPool).
 */
const MODEL = 'Llama 3.3 70B Instruct'

async function gotoPhase(page: Page, phase: string) {
  await page.goto(`/status?demo=true&phase=${phase}`)
  await page.waitForLoadState('domcontentloaded')
}

const headline = (page: Page) => page.getByRole('main').locator('h1')
const poolLine = (page: Page) => page.getByRole('main').getByText('Pool', { exact: true }).locator('..')
const shareCompute = (page: Page) => page.getByRole('main').getByRole('switch', { name: 'Share compute' })

async function invoked(page: Page): Promise<string[]> {
  return page.evaluate(() => [...(window as unknown as { __mockTauriInvoked: string[] }).__mockTauriInvoked])
}

/* The commands invoked since `before` - mounting already reconnects once
 * (useNodePhase's session reconnect), so only what the pause sends counts. */
async function invokedSince(page: Page, before: string[]): Promise<string[]> {
  return (await invoked(page)).slice(before.length)
}

test.describe('Pool member phases (US-065)', () => {
  test('downloading a part shows the part, layer range and share size', async ({ page }) => {
    await gotoPhase(page, 'part-downloading')

    await expect(headline(page)).toHaveText(`Downloading ${MODEL} (part 1 of 2)`)
    // Progress is in this device's share, not the whole model.
    await expect(page.getByText('5.0 GB of 19.8 GB · 32 MB/s')).toBeVisible()
    await expect(poolLine(page)).toContainText('Part 1 of 2 · layers 0–39')
    await expect(poolLine(page)).toContainText('with Office PC')
  })

  test('loading a part names it', async ({ page }) => {
    await gotoPhase(page, 'part-loading')

    await expect(headline(page)).toHaveText(`Loading ${MODEL} (part 1 of 2)`)
    await expect(page.getByText('Step 2 of 2 · Load')).toBeVisible()
  })

  test('a loaded part waits for the other members by name', async ({ page }) => {
    await gotoPhase(page, 'pool-waiting')

    await expect(headline(page)).toHaveText('Holding part 1 of 2')
    await expect(page.getByText('Waiting for Office PC to be ready.')).toBeVisible()
    await expect(page.getByRole('banner')).toContainText('Waiting for pool')
  })

  test('serving a part says which part of which model, with which devices', async ({ page }) => {
    await gotoPhase(page, 'pool-serving')

    await expect(headline(page)).toHaveText(`Serving ${MODEL} (part 1 of 2)`)
    await expect(poolLine(page)).toContainText('with Office PC')
    await expect(page.getByRole('banner')).toContainText('Sharing')
  })

  test('serving a part says how its output reaches the next device (US-069)', async ({ page }) => {
    await gotoPhase(page, 'pool-serving')
    await expect(poolLine(page)).toContainText('Direct link to Office PC (Ethernet, 0.3 ms)')

    await page.goto('/status?demo=true&phase=pool-serving&link=relay')
    await expect(poolLine(page)).toContainText("Through Nodea (the devices can't reach each other)")
    await expect(page.getByText(/Direct link to/)).toHaveCount(0)
  })

  test('a degraded pool names the device that left', async ({ page }) => {
    await gotoPhase(page, 'pool-degraded')

    await expect(headline(page)).toHaveText('Office PC left the pool')
    await expect(page.getByText(`${MODEL} is stopped until the pool is repaired.`, { exact: false })).toBeVisible()
    await expect(page.getByRole('banner')).toContainText('Pool degraded')
  })
})

test.describe('Pausing a pool member (US-066)', () => {
  test('asks for confirmation naming the model; cancel changes nothing', async ({ page }) => {
    await gotoPhase(page, 'pool-serving')
    await expect(headline(page)).toHaveText(`Serving ${MODEL} (part 1 of 2)`)
    const before = await invoked(page)

    await shareCompute(page).click()

    const dialog = page.getByRole('dialog')
    await expect(dialog).toBeVisible()
    await expect(dialog).toContainText(`Pausing stops ${MODEL}`)

    await dialog.getByRole('button', { name: 'Keep sharing' }).click()

    await expect(dialog).toHaveCount(0)
    await expect(shareCompute(page)).toHaveAttribute('aria-checked', 'true')
    await expect(headline(page)).toHaveText(`Serving ${MODEL} (part 1 of 2)`)
    const calls = await invokedSince(page, before)
    expect(calls).not.toContain('drain_and_disconnect_grpc')
    expect(calls).not.toContain('disconnect_grpc')
  })

  test('confirming drains and then leaves the pool', async ({ page }) => {
    await gotoPhase(page, 'pool-serving')
    await expect(headline(page)).toHaveText(`Serving ${MODEL} (part 1 of 2)`)
    const before = await invoked(page)

    await shareCompute(page).click()
    await page.getByRole('dialog').getByRole('button', { name: `Pause and stop ${MODEL}` }).click()

    await expect(page.getByRole('dialog')).toHaveCount(0)
    await expect(headline(page)).toHaveText('Paused')
    await expect(page.getByRole('banner')).toContainText('Paused')
    const calls = await invokedSince(page, before)
    // The drain command, never the plain disconnect that would cut requests off.
    expect(calls).toContain('drain_and_disconnect_grpc')
    expect(calls).not.toContain('disconnect_grpc')
  })

  test('pausing a whole-model device asks nothing', async ({ page }) => {
    await gotoPhase(page, 'serving')
    await expect(headline(page)).toHaveText(/^Serving /)
    const before = await invoked(page)

    await shareCompute(page).click()

    await expect(headline(page)).toHaveText('Paused')
    await expect(page.getByRole('dialog')).toHaveCount(0)
    expect(await invokedSince(page, before)).toEqual(['disconnect_grpc'])
  })
})
