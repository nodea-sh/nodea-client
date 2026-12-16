import { test, expect, type Page } from '@playwright/test'

/**
 * Settings page in demo mode (`?demo=true`): AuthContext auto-authenticates a
 * demo user and the native commands (get_model_cache_info, get_power_state,
 * set_plugged_in_only, ...) are served by src/lib/mockTauri.ts, so the page
 * renders exactly as it does signed in - with no Supabase project, no backend
 * and no Tauri host. `?battery=none` makes the demo device a desktop.
 */
const group = (page: Page, name: string) => page.getByRole('region', { name })

async function invoked(page: Page): Promise<string[]> {
  return page.evaluate(() => [...(window as unknown as { __mockTauriInvoked: string[] }).__mockTauriInvoked])
}

/* Records the URLs the page asks the browser to open (openInBrowser). */
async function captureOpenedUrls(page: Page) {
  await page.addInitScript(() => {
    ;(window as unknown as { __openedUrls: string[] }).__openedUrls = []
    window.open = ((url?: string | URL) => {
      ;(window as unknown as { __openedUrls: string[] }).__openedUrls.push(String(url))
      return null
    }) as typeof window.open
  })
  return () => page.evaluate(() => (window as unknown as { __openedUrls: string[] }).__openedUrls)
}

test.describe('Settings Page', () => {
  test.beforeEach(async ({ page }) => {
    page.on('pageerror', (err) => console.log('[PAGE ERROR]', err.message))

    await page.goto('/settings?demo=true')
    await page.waitForLoadState('domcontentloaded')
  })

  test('shows the Sharing, This device, Local API and Account groups', async ({ page }) => {
    for (const name of ['Sharing', 'This device', 'Local API', 'Account']) {
      await expect(page.getByRole('heading', { name, exact: true })).toBeVisible()
    }
    const sharing = group(page, 'Sharing')
    await expect(sharing.getByRole('switch', { name: 'Share compute' })).toBeVisible()
    await expect(sharing.getByRole('switch', { name: 'Only while plugged in' })).toBeVisible()
    await expect(sharing.getByRole('switch', { name: 'Open at login' })).toBeVisible()

    await expect(group(page, 'This device').getByText('Model cache')).toBeVisible()
    await expect(page.getByRole('button', { name: 'Reveal' })).toBeVisible()
  })

  test('the model cache shows its size and path', async ({ page }) => {
    await expect(group(page, 'This device').getByText('4.9 GB · ~/Library/Application Support/Nodea/models')).toBeVisible()
  })

  test('Reveal asks the app to open its own cache folder', async ({ page }) => {
    // The webview never hands a path to shell.open (its scope allows only the
    // web console); the Rust command opens the cache dir it already knows.
    const revealed = page.waitForEvent('console', (msg) =>
      msg.text().includes('[Mock Tauri] reveal_model_cache'),
    )
    await page.getByRole('button', { name: 'Reveal' }).click()
    await revealed
  })

  test('Only while plugged in toggles through the node', async ({ page }) => {
    const sharing = group(page, 'Sharing')
    const toggle = sharing.getByRole('switch', { name: 'Only while plugged in' })
    await expect(sharing.getByText('Pause on battery, resume on power.')).toBeVisible()
    // On by default (src/lib/mockTauri.ts power).
    await expect(toggle).toHaveAttribute('aria-checked', 'true')
    await expect(toggle).toBeEnabled()

    await toggle.click()
    await expect(toggle).toHaveAttribute('aria-checked', 'false')
    expect(await invoked(page)).toContain('set_plugged_in_only')

    await toggle.click()
    await expect(toggle).toHaveAttribute('aria-checked', 'true')
    expect((await invoked(page)).filter((c) => c === 'set_plugged_in_only')).toHaveLength(2)
  })

  test('Only while plugged in is disabled on a device with no battery', async ({ page }) => {
    await page.goto('/settings?demo=true&battery=none')

    const sharing = group(page, 'Sharing')
    await expect(sharing.getByText('No battery on this device.')).toBeVisible()
    await expect(sharing.getByRole('switch', { name: 'Only while plugged in' })).toBeDisabled()
  })

  test('Open at login toggles', async ({ page }) => {
    const toggle = group(page, 'Sharing').getByRole('switch', { name: 'Open at login' })
    await expect(group(page, 'Sharing').getByText('Start in the menu bar so sharing resumes.')).toBeVisible()
    // Demo mode keeps the value in memory, on to begin with (src/lib/autostart.ts).
    await expect(toggle).toHaveAttribute('aria-checked', 'true')
    await expect(toggle).toBeEnabled()

    await toggle.click()
    await expect(toggle).toHaveAttribute('aria-checked', 'false')
    await toggle.click()
    await expect(toggle).toHaveAttribute('aria-checked', 'true')
  })

  test('shows this node\'s name and renames it', async ({ page }) => {
    // The demo device (get_device_id -> device-001) is called "MacBook Pro".
    await expect(page.getByText('Node name')).toBeVisible()
    await expect(page.getByText('MacBook Pro', { exact: true })).toBeVisible()

    await page.getByRole('button', { name: 'Rename' }).click()
    await page.getByLabel('Node name').fill('  Studio Mac  ')
    await page.getByRole('button', { name: 'Save' }).click()

    // Trimmed, and the edit field is gone.
    await expect(page.getByText('Studio Mac', { exact: true })).toBeVisible()
    await expect(page.getByLabel('Node name')).toHaveCount(0)
    await expect(page.getByRole('button', { name: 'Rename' })).toBeVisible()
  })

  test('Enter saves and Escape cancels a rename', async ({ page }) => {
    await page.getByRole('button', { name: 'Rename' }).click()
    await page.getByLabel('Node name').fill('Discarded')
    await page.getByLabel('Node name').press('Escape')
    await expect(page.getByText('MacBook Pro', { exact: true })).toBeVisible()

    await page.getByRole('button', { name: 'Rename' }).click()
    await page.getByLabel('Node name').fill('Desk Mac')
    await page.getByLabel('Node name').press('Enter')
    await expect(page.getByText('Desk Mac', { exact: true })).toBeVisible()
  })

  test('an empty name is rejected and the old one kept', async ({ page }) => {
    await page.getByRole('button', { name: 'Rename' }).click()
    await page.getByLabel('Node name').fill('   ')
    await page.getByRole('button', { name: 'Save' }).click()

    await expect(page.getByRole('alert')).toHaveText('Enter a name.')
    await page.getByRole('button', { name: 'Cancel' }).click()
    await expect(page.getByText('MacBook Pro', { exact: true })).toBeVisible()
  })

  test('a node that never connected cannot be renamed yet', async ({ page }) => {
    await page.goto('/settings?demo=true&device=new')

    await expect(page.getByText('Connect once to name this node.')).toBeVisible()
    await expect(page.getByRole('button', { name: 'Rename' })).toHaveCount(0)
  })

  test('shows the app version and a sign out control', async ({ page }) => {
    const account = group(page, 'Account')
    await expect(account.getByText(/^Nodea \d/)).toBeVisible()
    await expect(account.getByRole('button', { name: 'Sign out' })).toBeVisible()
  })
})

test.describe('Settings › Account', () => {
  test('shows who is signed in and opens the web console', async ({ page }) => {
    const opened = await captureOpenedUrls(page)
    await page.goto('/settings?demo=true')

    const account = group(page, 'Account')
    await expect(account.getByText('demo@getnodea.com')).toBeVisible()
    await expect(account.getByText('Team, models and keys live on the web.')).toBeVisible()

    await account.getByRole('button', { name: 'Web console' }).click()
    await expect(page).toHaveURL(/\/settings/)
    expect(await opened()).toEqual(['https://app.getnodea.com/console/'])
  })

  test('Sign out ends the session', async ({ page }) => {
    await page.goto('/settings?demo=true')

    await group(page, 'Account').getByRole('button', { name: 'Sign out' }).click()
    await expect(page).toHaveURL(/\/login/)
  })
})
