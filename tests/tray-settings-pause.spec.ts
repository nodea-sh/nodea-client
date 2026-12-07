import { test, expect, type Page } from '@playwright/test'

/**
 * The tray's Sharing item and the Settings "Share compute" switch pause a pool
 * member through the same confirmation and drain as the Node page (US-066), in
 * demo mode. `?phase=pool-serving` pins this device as part 1 of 2 of Llama 3.3
 * 70B Instruct (see tests/node-pool.spec.ts); `?phase=serving` is a whole-model
 * device. The tray click is the mock's __mockTrayPause, which mirrors main.rs's
 * tray_toggle_action.
 */
const MODEL = 'Llama 3.3 70B Instruct'

async function gotoPhase(page: Page, path: string, phase: string) {
  await page.goto(`${path}?demo=true&phase=${phase}`)
  await page.waitForLoadState('domcontentloaded')
}

async function invoked(page: Page): Promise<string[]> {
  return page.evaluate(() => [...(window as unknown as { __mockTauriInvoked: string[] }).__mockTauriInvoked])
}

async function invokedSince(page: Page, before: string[]): Promise<string[]> {
  return (await invoked(page)).slice(before.length)
}

const clickTrayPause = (page: Page) =>
  page.evaluate(() => (window as unknown as { __mockTrayPause: () => void }).__mockTrayPause())

const shareCompute = (page: Page) => page.getByRole('switch').first()

/* Each entry point: how to reach it with sharing on, and how to pause from it. */
const ENTRY_POINTS = [
  {
    name: 'tray',
    path: '/node',
    ready: async (page: Page) => {
      await expect(page.locator('button[aria-pressed]')).toHaveAttribute('aria-pressed', 'true')
    },
    pause: clickTrayPause,
    isSharing: async (page: Page) => {
      await expect(page.locator('button[aria-pressed]')).toHaveAttribute('aria-pressed', 'true')
    },
    isPaused: async (page: Page) => {
      await expect(page.locator('button[aria-pressed]')).toHaveAttribute('aria-pressed', 'false')
    },
  },
  {
    name: 'Settings switch',
    path: '/settings',
    ready: async (page: Page) => {
      await expect(page.getByText('Share compute')).toBeVisible()
      await expect(shareCompute(page)).toHaveAttribute('aria-checked', 'true')
    },
    pause: (page: Page) => shareCompute(page).click(),
    isSharing: async (page: Page) => {
      await expect(shareCompute(page)).toHaveAttribute('aria-checked', 'true')
    },
    isPaused: async (page: Page) => {
      await expect(shareCompute(page)).toHaveAttribute('aria-checked', 'false')
    },
  },
]

for (const entry of ENTRY_POINTS) {
  test.describe(`Pausing from the ${entry.name} (US-066)`, () => {
    test('a pool member is asked to confirm, naming the model; cancel changes nothing', async ({ page }) => {
      await gotoPhase(page, entry.path, 'pool-serving')
      await entry.ready(page)
      // Wait for the pool to be known: the widget names the part.
      await expect(page.getByText(`${MODEL} · Part 1 of 2`)).toBeVisible()
      const before = await invoked(page)

      await entry.pause(page)

      const dialog = page.getByRole('dialog')
      await expect(dialog).toBeVisible()
      await expect(dialog).toContainText(`Pausing stops ${MODEL}`)

      await dialog.getByRole('button', { name: 'Keep sharing' }).click()

      await expect(dialog).toHaveCount(0)
      await entry.isSharing(page)
      const calls = await invokedSince(page, before)
      expect(calls).not.toContain('drain_and_disconnect_grpc')
      expect(calls).not.toContain('disconnect_grpc')
    })

    test('a pool member confirming drains, then leaves the pool', async ({ page }) => {
      await gotoPhase(page, entry.path, 'pool-serving')
      await entry.ready(page)
      await expect(page.getByText(`${MODEL} · Part 1 of 2`)).toBeVisible()
      const before = await invoked(page)

      await entry.pause(page)
      await page.getByRole('dialog').getByRole('button', { name: `Pause and stop ${MODEL}` }).click()

      await expect(page.getByRole('dialog')).toHaveCount(0)
      await entry.isPaused(page)
      // The drain command, never the plain disconnect that would cut requests off.
      const calls = await invokedSince(page, before)
      expect(calls).toContain('drain_and_disconnect_grpc')
      expect(calls).not.toContain('disconnect_grpc')
      // Left the pool: the widget no longer shows a part.
      await expect(page.getByText(`${MODEL} · Part 1 of 2`)).toHaveCount(0)
    })

    test('a whole-model device pauses right away, with no dialog', async ({ page }) => {
      await gotoPhase(page, entry.path, 'serving')
      await entry.ready(page)
      const before = await invoked(page)

      await entry.pause(page)

      await entry.isPaused(page)
      await expect(page.getByRole('dialog')).toHaveCount(0)
      expect(await invokedSince(page, before)).toEqual(['disconnect_grpc'])
    })
  })
}
