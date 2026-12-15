import { test, expect, type Page } from '@playwright/test'

/**
 * The tray menu's Sharing item, the menu-bar popover's switch and the Settings
 * "Share compute" switch pause a pool member through the same confirmation and
 * drain as the Status page (US-066), in demo mode. `?phase=pool-serving` pins
 * this device as part 1 of 2 of Llama 3.3 70B Instruct (see
 * tests/node-pool.spec.ts); `?phase=serving` is a whole-model device. The tray
 * menu click is the mock's __mockTrayPause, which mirrors main.rs's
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

const shareCompute = (page: Page) => page.getByRole('switch', { name: 'Share compute' })

/* Each entry point: where it lives, and how to pause from it. The status
 * reads "Sharing" (in the popover, "Serving …") only once the pool is
 * known (before that it is "Waiting for pool"), so waiting for it means the
 * pause knows this is a pool member. */
const ENTRY_POINTS = [
  { name: 'tray menu', path: '/status', sharing: 'Sharing', pause: clickTrayPause },
  { name: 'tray popover', path: '/tray', sharing: /^Serving /, pause: (page: Page) => shareCompute(page).click() },
  { name: 'Settings switch', path: '/settings', sharing: 'Sharing', pause: (page: Page) => shareCompute(page).click() },
]

for (const entry of ENTRY_POINTS) {
  test.describe(`Pausing from the ${entry.name} (US-066)`, () => {
    const ready = async (page: Page) => {
      await expect(page.getByText(entry.sharing, { exact: true }).first()).toBeVisible()
      await expect(shareCompute(page)).toHaveAttribute('aria-checked', 'true')
    }

    test('a pool member is asked to confirm, naming the model; cancel changes nothing', async ({ page }) => {
      await gotoPhase(page, entry.path, 'pool-serving')
      await ready(page)
      const before = await invoked(page)

      await entry.pause(page)

      const dialog = page.getByRole('dialog')
      await expect(dialog).toBeVisible()
      await expect(dialog).toContainText(`Pausing stops ${MODEL}`)

      await dialog.getByRole('button', { name: 'Keep sharing' }).click()

      await expect(dialog).toHaveCount(0)
      await expect(shareCompute(page)).toHaveAttribute('aria-checked', 'true')
      const calls = await invokedSince(page, before)
      expect(calls).not.toContain('drain_and_disconnect_grpc')
      expect(calls).not.toContain('disconnect_grpc')
    })

    test('a pool member confirming drains, then leaves the pool', async ({ page }) => {
      await gotoPhase(page, entry.path, 'pool-serving')
      await ready(page)
      const before = await invoked(page)

      await entry.pause(page)
      await page.getByRole('dialog').getByRole('button', { name: `Pause and stop ${MODEL}` }).click()

      await expect(page.getByRole('dialog')).toHaveCount(0)
      await expect(shareCompute(page)).toHaveAttribute('aria-checked', 'false')
      // The drain command, never the plain disconnect that would cut requests off.
      const calls = await invokedSince(page, before)
      expect(calls).toContain('drain_and_disconnect_grpc')
      expect(calls).not.toContain('disconnect_grpc')
      // Left the pool: nothing names a part any more.
      await expect(page.getByText(/part 1 of 2/i)).toHaveCount(0)
    })

    test('a whole-model device pauses right away, with no dialog', async ({ page }) => {
      await gotoPhase(page, entry.path, 'serving')
      await ready(page)
      const before = await invoked(page)

      await entry.pause(page)

      await expect(shareCompute(page)).toHaveAttribute('aria-checked', 'false')
      await expect(page.getByRole('dialog')).toHaveCount(0)
      expect(await invokedSince(page, before)).toEqual(['disconnect_grpc'])
    })
  })
}
