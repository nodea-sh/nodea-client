import { test, expect, type Page } from '@playwright/test'

/**
 * A pool member's Node page and pause (spec §17, US-065, US-066), in demo mode.
 * `?phase=part-*|pool-*` pins this device as part 1 of 2 (layers 0–39, a
 * 19.8 GB share) of Llama 3.3 70B Instruct, pooled with "Office PC": the
 * placement comes from the mock Tauri status, the pool's members and status
 * from the mock /v1/models (src/lib/mockTauri.ts demoPool).
 */
const MODEL = 'Llama 3.3 70B Instruct'

async function gotoPhase(page: Page, phase: string) {
  await page.goto(`/node?demo=true&phase=${phase}`)
  await page.waitForLoadState('domcontentloaded')
}

const checklist = (page: Page) => page.getByLabel('Pool checklist')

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

    await expect(page.locator('h1')).toHaveText(`Downloading part 1 of 2 of ${MODEL} — layers 0–39 · 19.8 GB`)
    // Progress is in this device's share, not the whole model.
    await expect(checklist(page).getByText('Layers 0–39 · 5.0 GB of 19.8 GB at 32 MB/s')).toBeVisible()
    await expect(page.getByText(`${MODEL} · Part 1 of 2`)).toBeVisible()
  })

  test('the checklist steps through fetching, loading, waiting for members, accepting requests', async ({ page }) => {
    await gotoPhase(page, 'part-downloading')

    const rows = checklist(page)
    await expect(rows.getByText('Fetching this part')).toBeVisible()
    await expect(rows.getByText('Loading this part')).toBeVisible()
    await expect(rows.getByText('Waiting for the other devices in the pool')).toBeVisible()
    await expect(rows.getByText('Accepting requests')).toBeVisible()
    await expect(rows.getByText('Office PC load their parts too')).toBeVisible()
  })

  test('loading a part names its layers', async ({ page }) => {
    await gotoPhase(page, 'part-loading')

    await expect(page.locator('h1')).toHaveText('Loading layers 0–39 into memory')
    await expect(checklist(page).getByText('Layers 0–39 on disk')).toBeVisible()
  })

  test('a loaded part waits for the other members by name', async ({ page }) => {
    await gotoPhase(page, 'pool-waiting')

    await expect(page.locator('h1')).toHaveText('Waiting for Office PC to be ready')
    await expect(checklist(page).getByText('Waiting for Office PC')).toBeVisible()
    await expect(page.getByText('Waiting for the pool', { exact: true }).first()).toBeVisible()
  })

  test('serving a part says which part of which model, with which devices', async ({ page }) => {
    await gotoPhase(page, 'pool-serving')

    await expect(page.locator('h1')).toHaveText(
      new RegExp(`^This (Mac|PC|device) is serving part 1 of 2 of ${MODEL}, with Office PC$`)
    )
    await expect(page.locator('h1 strong')).toHaveText('part 1 of 2')
    await expect(page.getByText('Sharing', { exact: true }).first()).toBeVisible()
  })

  test('serving a part says how its output reaches the next device (US-069)', async ({ page }) => {
    await gotoPhase(page, 'pool-serving')
    await expect(page.getByText(/Layers 0–39.*Direct link to Office PC \(Ethernet, 0\.3 ms\)\.$/)).toBeVisible()

    await page.goto('/node?demo=true&phase=pool-serving&link=relay')
    await expect(page.getByText(/Layers 0–39.*Through Nodea \(the devices can't reach each other\)\.$/)).toBeVisible()
    await expect(page.getByText(/Direct link/)).toHaveCount(0)
  })

  test('a degraded pool names the device that left', async ({ page }) => {
    await gotoPhase(page, 'pool-degraded')

    await expect(page.locator('h1')).toHaveText('Office PC disconnected — waiting for the pool to be repaired')
    await expect(page.getByText('Pool degraded', { exact: true }).first()).toBeVisible()
  })
})

test.describe('Pausing a pool member (US-066)', () => {
  test('asks for confirmation naming the model; cancel changes nothing', async ({ page }) => {
    await gotoPhase(page, 'pool-serving')
    await expect(page.locator('h1')).toHaveText(/is serving part 1 of 2/)
    const before = await invoked(page)

    await page.locator('button[aria-pressed]').click()

    const dialog = page.getByRole('dialog')
    await expect(dialog).toBeVisible()
    await expect(dialog).toContainText(`Pausing stops ${MODEL}`)

    await dialog.getByRole('button', { name: 'Keep sharing' }).click()

    await expect(dialog).toHaveCount(0)
    await expect(page.locator('button[aria-pressed]')).toHaveAttribute('aria-pressed', 'true')
    await expect(page.locator('h1')).toHaveText(/is serving part 1 of 2/)
    const calls = await invokedSince(page, before)
    expect(calls).not.toContain('drain_and_disconnect_grpc')
    expect(calls).not.toContain('disconnect_grpc')
  })

  test('confirming drains and then leaves the pool', async ({ page }) => {
    await gotoPhase(page, 'pool-serving')
    await expect(page.locator('h1')).toHaveText(/is serving part 1 of 2/)
    const before = await invoked(page)

    await page.locator('button[aria-pressed]').click()
    await page.getByRole('dialog').getByRole('button', { name: `Pause and stop ${MODEL}` }).click()

    await expect(page.getByRole('dialog')).toHaveCount(0)
    await expect(page.getByText('Paused', { exact: true })).toBeVisible()
    await expect(page.locator('h1')).toHaveText('Paused. This device is idle.')
    const calls = await invokedSince(page, before)
    // The drain command, never the plain disconnect that would cut requests off.
    expect(calls).toContain('drain_and_disconnect_grpc')
    expect(calls).not.toContain('disconnect_grpc')
  })

  test('pausing a whole-model device asks nothing', async ({ page }) => {
    await gotoPhase(page, 'serving')
    await expect(page.locator('h1')).toHaveText('This device is serving the network.')
    const before = await invoked(page)

    await page.locator('button[aria-pressed]').click()

    await expect(page.locator('h1')).toHaveText('Paused. This device is idle.')
    await expect(page.getByRole('dialog')).toHaveCount(0)
    expect(await invokedSince(page, before)).toEqual(['disconnect_grpc'])
  })
})
