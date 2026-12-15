import { test, expect } from '@playwright/test'

/**
 * First run, in demo mode: a new admin gets an organization named after them
 * and picks its first model, all without the web console, then lands on the
 * Status page. `?setup=fresh` is a brand-new organization (no models, no
 * keys); `?account=new` an account that never had an organization, and
 * `?account=orgless` one that has just left theirs.
 */
test.describe('In-app onboarding (demo mode)', () => {
  test('a new admin gets an organization without naming it, then picks a first model', async ({ page }) => {
    await page.goto('/status?demo=true&account=new&setup=fresh')

    await expect(page).toHaveURL(/\/onboarding\/model/)
    await expect(page.getByRole('heading', { name: 'Pick a model for your organization' })).toBeVisible()
    await expect(page.getByText("Demo User's Organization")).toBeVisible()

    // Suggestions fit this (mock 16 GB) Mac, and the first is preselected so
    // one click is enough.
    const options = page.getByRole('radio')
    await expect(options).toHaveCount(3)
    await expect(options.first()).toHaveAttribute('aria-checked', 'true')
    await expect(page.getByRole('radiogroup')).not.toContainText('70B')

    await page.getByRole('button', { name: 'Add and start' }).click()
    await expect(page).toHaveURL(/\/status/)
  })

  test('joining a new organization reconnects this device to it', async ({ page }) => {
    // The mock logs every native command (src/lib/mockTauri.ts).
    const commands: string[] = []
    page.on('console', (msg) => {
      const match = /\[Mock Tauri\] Invoking command: (\w+)/.exec(msg.text())
      if (match) commands.push(match[1])
    })

    await page.goto('/status?demo=true&account=orgless&setup=fresh&phase=serving')
    await expect(page).toHaveURL(/\/onboarding$/)
    // Having just left one, the user is asked before a new one is created.
    await expect(page.getByText("You're no longer in Demo Organization")).toBeVisible()
    await page.getByRole('button', { name: 'Create my organization' }).click()
    await expect(page).toHaveURL(/\/onboarding\/model/)
    commands.length = 0

    await page.getByRole('button', { name: 'Add and start' }).click()
    await expect(page).toHaveURL(/\/status/)

    // The old connection belongs to the organization the user left, even
    // though it still looks connected: it is replaced, without the user
    // having to toggle sharing.
    await expect.poll(() => commands.filter((c) => c.endsWith('_grpc'))).toEqual(['disconnect_grpc', 'connect_grpc'])
  })

  test('skipping the model lands on a Status page that says what is missing', async ({ page }) => {
    await page.goto('/onboarding/model?demo=true&setup=fresh&phase=connecting')
    await page.getByRole('button', { name: 'Skip for now' }).click()

    await expect(page).toHaveURL(/\/status/)
    await expect(page.getByRole('heading', { name: 'Nothing to serve yet' })).toBeVisible()
    await expect(page.getByRole('main').getByRole('button', { name: /Open web console/ })).toBeVisible()
  })

  test('the model step is skipped for an organization that already has one', async ({ page }) => {
    await page.goto('/onboarding/model?demo=true&phase=serving')
    await expect(page).toHaveURL(/\/status/)
  })
})
