import { test, expect, type Page } from '@playwright/test'

/**
 * The menu-bar popover (`/tray`), in demo mode, where it is drawn on a fake
 * desktop: the node's status, the Share compute switch and the menu items
 * (Open Nodea, Settings, Restart to Update, Quit). Pausing a pool member from it is
 * covered in tests/tray-settings-pause.spec.ts.
 */
const MODEL = 'Llama 3.1 8B Instruct' // FORCED_MODEL_NAME in src/lib/mockTauri.ts

async function gotoTray(page: Page, query: string) {
  await page.goto(`/tray?demo=true&${query}`)
  await page.waitForLoadState('domcontentloaded')
}

const shareCompute = (page: Page) => page.getByRole('switch', { name: 'Share compute' })

test.describe('Tray popover (demo mode)', () => {
  test('shows the status, the share switch and the menu items', async ({ page }) => {
    await gotoTray(page, 'phase=serving')

    await expect(page.getByText(`Serving ${MODEL}`)).toBeVisible()
    await expect(page.getByText(/tokens served in 24h$/)).toBeVisible()
    await expect(shareCompute(page)).toHaveAttribute('aria-checked', 'true')
    for (const name of ['Open Nodea', 'Settings…', 'Quit Nodea']) {
      await expect(page.getByRole('button', { name, exact: true })).toBeVisible()
    }
    // Only while an update waits.
    await expect(page.getByRole('button', { name: 'Restart to Update' })).toHaveCount(0)
    // The popover is its own window: no app titlebar.
    await expect(page.getByRole('button', { name: 'Account' })).toHaveCount(0)
  })

  test('the share switch pauses and resumes', async ({ page }) => {
    await gotoTray(page, 'phase=serving')
    await expect(shareCompute(page)).toHaveAttribute('aria-checked', 'true')

    await shareCompute(page).click()
    await expect(shareCompute(page)).toHaveAttribute('aria-checked', 'false')
    await expect(page.getByText('Paused', { exact: true })).toBeVisible()
    await expect(page.getByText(/tokens served in 24h$/)).toHaveCount(0)

    await shareCompute(page).click()
    await expect(shareCompute(page)).toHaveAttribute('aria-checked', 'true')
    await expect(page.getByText(`Serving ${MODEL}`)).toBeVisible()
  })

  test('a phase that is not ready greys the switch out, and offline offers retry', async ({ page }) => {
    await gotoTray(page, 'phase=offline')

    await expect(page.getByText("Can't reach Nodea")).toBeVisible()
    await expect(shareCompute(page)).toBeDisabled()
    await expect(page.getByRole('button', { name: 'Retry', exact: true })).toBeVisible()
  })

  test('downloading shows its progress', async ({ page }) => {
    await gotoTray(page, 'phase=downloading')

    await expect(page.getByText(new RegExp(`^Downloading ${MODEL} · \\d+%$`))).toBeVisible()
    await expect(shareCompute(page)).toBeDisabled()
  })

  test('a downloaded update offers Restart to Update', async ({ page }) => {
    await gotoTray(page, 'phase=serving&update=ready')

    await page.getByRole('button', { name: 'Restart to Update' }).click()
    // Demo mode only logs the restart; the menu stays.
    await expect(page.getByRole('button', { name: 'Quit Nodea' })).toBeVisible()
  })

  test('Open Nodea opens the Status page, keeping the scenario', async ({ page }) => {
    await gotoTray(page, 'phase=paused')

    await page.getByRole('button', { name: 'Open Nodea' }).click()
    await expect(page).toHaveURL(/\/status\?demo=true&phase=paused$/)
    await expect(page.getByRole('main').locator('h1')).toHaveText('Paused')
  })

  test('Settings opens the Settings page', async ({ page }) => {
    await gotoTray(page, 'phase=serving')

    await page.getByRole('button', { name: 'Settings…' }).click()
    await expect(page).toHaveURL(/\/settings\?demo=true&phase=serving$/)
  })

  test('Quit does nothing in demo mode', async ({ page }) => {
    await gotoTray(page, 'phase=serving')

    await page.getByRole('button', { name: 'Quit Nodea' }).click()
    await expect(page).toHaveURL(/\/tray/)
    await expect(page.getByRole('button', { name: 'Open Nodea' })).toBeVisible()
  })
})
