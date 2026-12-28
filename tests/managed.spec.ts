import { test, expect, type Page } from '@playwright/test'

/**
 * Managed mode in demo mode: ?managed=<state> stands in for the host's
 * managed_status (src/lib/managed.ts), with the policy from
 * ?sharingDefault=false, ?allowPause=false and ?selfUpdate=false. An active
 * managed device reads the device API (mockDeviceApiClient in
 * src/lib/mockApi.ts), whose device is "Ana’s MacBook Pro" in "Acme Corp".
 */
const ACTIVE = 'managed=active&phase=serving&p2p=on&peers=2'

const goto = async (page: Page, path: string, params: string) => {
  await page.goto(`${path}?demo=true&${params}`)
  await page.waitForLoadState('domcontentloaded')
}

const group = (page: Page, name: string) => page.getByRole('region', { name })

test.describe('Managed device: state screens', () => {
  const STATES = [
    { state: 'enrolling', headline: 'Setting up this device', detail: /enrolling with your organization/ },
    { state: 'pending', headline: 'Waiting for approval', detail: /An administrator of Acme Corp needs to approve this device/ },
    { state: 'config_error', headline: "This device can't be set up", detail: /Contact your IT administrator/ },
    { state: 'revoked', headline: 'This device was removed from its organization', detail: /removed it from Acme Corp/ },
    { state: 'waiting_for_capacity', headline: 'Waiting for capacity', detail: /device limit\. This device tries again every 15 minutes/ },
  ]

  for (const { state, headline, detail } of STATES) {
    test(`${state} shows its own screen, with no sign-in and no pages`, async ({ page }) => {
      await goto(page, '/status', `managed=${state}`)

      const screen = page.getByTestId('managed-screen')
      await expect(screen).toHaveAttribute('data-state', state)
      await expect(screen.getByRole('heading', { name: headline })).toBeVisible()
      await expect(screen).toContainText(detail)

      await expect(page).toHaveURL(/\/status\?/)
      await expect(page.getByRole('heading', { name: 'Sign in to Nodea' })).toHaveCount(0)
      await expect(page.getByRole('link', { name: 'Status' })).toHaveCount(0)
      await expect(page.getByRole('button', { name: 'Account' })).toHaveCount(0)
    })
  }

  test('waiting for capacity is not the device-limit screen', async ({ page }) => {
    await goto(page, '/status', 'managed=waiting_for_capacity&phase=stalled')
    await expect(page.getByTestId('managed-screen')).toBeVisible()
    await expect(page.getByText('Device Limit Reached')).toHaveCount(0)
  })

  test('the tray popover says the state, with no switch', async ({ page }) => {
    await goto(page, '/tray', 'managed=pending')
    await expect(page.getByText('Waiting for approval', { exact: true })).toBeVisible()
    await expect(page.getByRole('switch', { name: 'Share compute' })).toHaveCount(0)
  })
})

test.describe('Managed device: active', () => {
  test('opens on the normal pages without signing in', async ({ page }) => {
    await goto(page, '/', ACTIVE)
    await expect(page).toHaveURL(/\/status\?/)
    await expect(page.getByTestId('managed-screen')).toHaveCount(0)
    for (const tab of ['Status', 'Activity', 'Settings']) {
      await expect(page.getByRole('link', { name: tab })).toBeVisible()
    }
    await expect(page.getByText('Sharing', { exact: true }).first()).toBeVisible()
  })

  for (const path of ['/login', '/signup', '/forgot-password', '/reset-password/abc', '/invitation/abc',
                      '/confirm-email/abc', '/onboarding', '/onboarding/model']) {
    test(`${path} does not exist: it goes to Status`, async ({ page }) => {
      await goto(page, path, ACTIVE)
      await expect(page).toHaveURL(/\/status\?/)
      await expect(page.getByRole('link', { name: 'Status' })).toBeVisible()
    })
  }

  test('the account menu shows the organization and has no sign out', async ({ page }) => {
    await goto(page, '/status', ACTIVE)
    await page.getByRole('button', { name: 'Account' }).click()
    await expect(page.getByText('Acme Corp', { exact: true })).toBeVisible()
    await expect(page.getByText('ana@acme.example')).toBeVisible()
    await expect(page.getByRole('button', { name: 'Sign out' })).toHaveCount(0)
    await expect(page.getByRole('button', { name: 'Check for updates' })).toBeVisible()
  })

  test('Settings has no Open at login, rename or account controls', async ({ page }) => {
    await goto(page, '/settings', ACTIVE)

    const sharing = group(page, 'Sharing')
    await expect(sharing.getByRole('switch', { name: 'Share compute' })).toBeVisible()
    await expect(sharing.getByRole('switch', { name: 'Only while plugged in' })).toBeVisible()
    await expect(page.getByRole('switch', { name: 'Open at login' })).toHaveCount(0)

    // The name comes from the device API, and cannot be changed here.
    const device = group(page, 'This device')
    await expect(device).toContainText('Ana’s MacBook Pro')
    await expect(device.getByRole('button', { name: 'Rename' })).toHaveCount(0)

    await expect(group(page, 'Account')).toHaveCount(0)
    await expect(page.getByRole('button', { name: 'Sign out' })).toHaveCount(0)
    await expect(page.getByRole('button', { name: 'Leave' })).toHaveCount(0)
    await expect(page.getByRole('button', { name: 'Delete' })).toHaveCount(0)
    const org = group(page, 'Organization')
    await expect(org).toContainText('Managed by Acme Corp')
    await expect(org).toContainText('Updates install when you restart.')
  })

  test('Activity shows what this device served', async ({ page }) => {
    await goto(page, '/activity', ACTIVE)
    await expect(page.getByText('tokens, this device')).toBeVisible()
  })

  test('sharing starts as the policy says', async ({ page }) => {
    await goto(page, '/settings', `${ACTIVE}&sharingDefault=false`)
    await expect(page.getByRole('switch', { name: 'Share compute' })).toHaveAttribute('aria-checked', 'false')
  })
})

test.describe('Managed device: policy', () => {
  const LOCKED = `${ACTIVE}&allowPause=false&selfUpdate=false&update=ready`

  test('no pause anywhere when allow_pause is false', async ({ page }) => {
    await goto(page, '/status', LOCKED)
    await expect(page.getByText('Sharing', { exact: true }).first()).toBeVisible()
    await expect(page.getByRole('switch', { name: 'Share compute' })).toHaveCount(0)

    await goto(page, '/settings', LOCKED)
    await expect(group(page, 'Sharing')).toContainText('Always on')
    await expect(page.getByRole('switch', { name: 'Share compute' })).toHaveCount(0)
    // Pausing on battery would be a pause too.
    await expect(page.getByRole('switch', { name: 'Only while plugged in' })).toHaveCount(0)

    await goto(page, '/tray', LOCKED)
    await expect(page.getByText(/^Serving /)).toBeVisible()
    await expect(page.getByRole('switch', { name: 'Share compute' })).toHaveCount(0)
  })

  test('a paused device can still resume when allow_pause is false', async ({ page }) => {
    await goto(page, '/settings', `${LOCKED}&sharingDefault=false`)
    const share = page.getByRole('switch', { name: 'Share compute' })
    await expect(share).toHaveAttribute('aria-checked', 'false')
    await share.click()
    // Sharing now: the switch goes, nothing can pause it.
    await expect(share).toHaveCount(0)
  })

  test('no update controls when disable_self_update is true', async ({ page }) => {
    await goto(page, '/status', LOCKED)
    await expect(page.getByRole('button', { name: 'Account' })).toBeVisible()
    await expect(page.getByText('Update ready · Restart')).toHaveCount(0)
    await page.getByRole('button', { name: 'Account' }).click()
    await expect(page.getByRole('button', { name: 'Check for updates' })).toHaveCount(0)

    await goto(page, '/settings', LOCKED)
    await expect(group(page, 'Organization')).toContainText('Updates are managed by your organization.')

    await goto(page, '/tray', LOCKED)
    await expect(page.getByText(/^Serving /)).toBeVisible()
    await expect(page.getByRole('button', { name: 'Restart to Update' })).toHaveCount(0)
  })

  test('the host refuses to check for updates when disable_self_update is true', async ({ page }) => {
    await goto(page, '/status', LOCKED)
    await expect(page.getByRole('button', { name: 'Account' })).toBeVisible()
    await page.evaluate(() => (window as unknown as { __mockHostUpdateCheck: () => void }).__mockHostUpdateCheck())
    await expect(page.getByText('Updates are managed by your organization')).toBeVisible()
  })

  test('a managed device that may update itself checks as usual', async ({ page }) => {
    await goto(page, '/status', ACTIVE)
    await expect(page.getByRole('button', { name: 'Account' })).toBeVisible()
    await page.evaluate(() => (window as unknown as { __mockHostUpdateCheck: () => void }).__mockHostUpdateCheck())
    await expect(page.getByText("You're up to date")).toBeVisible()
  })
})
